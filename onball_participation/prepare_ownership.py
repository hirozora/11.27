"""Generate shared date-forward spatial inputs, then the fixed probabilities for one seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from build_team_position import build
from train import deterministic, lr_at, rotate_orders
from train_marked import MarkedActor
from train_residual_actions import Experiment, SCHEDULE, mix, split_rows
from train_team_position import Head, candidate_features


def build_folds(args):
    with np.load(args.data) as data:
        match = data["match"]
        days = pd.read_parquet(args.matches).set_index("match_id").loc[match, "date"].to_numpy()
        small, warm, inner, history, train, _ = split_rows(days, data["val"], data["slot"])
    for prefix, end in ((small, warm), (warm, history), (inner, history), (history, train)):
        before = np.unique(match[prefix])
        after = np.setdiff1d(np.unique(match[end]), before)
        print("spatial prefix", len(before), "following", len(after), flush=True)
        build(
            args.model_root,
            args.data,
            args.view,
            args.out / str(len(before)),
            prefix=before,
            following=after,
        )


def load_state(net, path, device):
    net.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    return net.eval()


def branch_logits(model, exp, ix, features, groups, profiles):
    roles = F.one_hot(groups.long(), 8).float()
    h = model.hidden(exp.d, ix, candidate_features(features, roles, "C"))
    return model.decode(h[:, :, None] + model.area.weight + model.profile(profiles))


class FixedInputs(Experiment):
    def __init__(self, args):
        super().__init__(args)
        base = args.runs / "team_match_position" / f"features_{args.view}"
        with np.load(base / "keys.npz") as k:
            for name in ("match", "event", "player"):
                np.testing.assert_array_equal(k[name], getattr(self, name))
        self.raw = self.tensor(np.load(base / "match.npy"))
        self.original_roles = self.d["role"].clone()
        self.folder = args.runs / "residual_actions" / f"{args.view}_{args.seed}"

    def features(self, n, rows):
        folder = self.a.folds / str(n)
        with np.load(folder / "keys.npz") as k:
            ix = np.searchsorted(k["rows"], rows)
            np.testing.assert_array_equal(k["rows"][ix], rows)
            np.testing.assert_array_equal(k["event"][ix], self.event[rows])
            np.testing.assert_array_equal(k["player"][ix], self.player[rows])
            group = self.tensor(k["group"][ix])
        raw = self.tensor(np.load(folder / "match.npy", mmap_mode="r")[ix])
        return raw, group

    def use_roles(self, rows, group):
        self.d["role"] = self.original_roles.clone()
        self.d["role"][self.tensor(rows)] = F.one_hot(group.long(), 8).float()

    def train_c(self, rows, epochs, validate=None):
        deterministic(self.a.seed)
        net = Head(True).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=SCHEDULE["lr"], weight_decay=0.0001)
        orders = rotate_orders(self.match[rows], self.a.seed, 120, 128)[:epochs]
        curve = []
        for epoch, order in enumerate(orders, 1):
            net.train()
            opt.param_groups[0]["lr"] = lr_at(SCHEDULE, epoch)
            for i in self.tensor(rows[order]).split(256):
                s = self.slot[i]
                x = candidate_features(self.raw[i, s], self.original_roles[i, s], "C")
                h = (
                    net.hidden(self.d, i, x)
                    + net.area(self.z[i])
                    + net.profile(self.profile["personal"][i])
                )
                loss = F.cross_entropy(net.decode(h), self.y[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
            if validate is not None and epoch % 4 == 0:
                curve.append((epoch, validate(net.eval())))
        return net.eval(), curve

    def blocks(self, net, prefix, rows, features, groups):
        table = self.lookup(prefix)[1]
        ids = self.tensor(self.pid[rows])
        indices = self.tensor(rows)
        for j in torch.arange(len(rows), device=self.device).split(256):
            i = indices[j]
            profiles = table[ids[j], groups[j].long()]
            yield j, branch_logits(net, self, i, features[j], groups[j], profiles)

    def prefix_predictions(self, inner, full, following):
        n, n_inner = len(np.unique(self.match[full])), len(np.unique(self.match[inner]))
        tune = np.setdiff1d(full, inner)
        tx, tg = self.features(n_inner, tune)
        self.use_roles(tune, tg)
        if n == 88:
            selected, curve = self.fit("111", inner, 120, tune)
            epoch = min(curve, key=lambda v: v[1])[0]
            self.record["88_actor"] = curve
        else:
            epoch = json.loads((self.folder / "run.json").read_text())["selection"]["history_111"][
                "epoch"
            ]
            selected, _ = self.fit("111", inner, epoch)
            actor = load_state(
                MarkedActor().to(self.device), self.folder / "history_111.pt", self.device
            )
        # The inner held-out role table must not be used in a full-prefix refit.
        if n == 88:
            self.d["role"] = self.original_roles
            actor, _ = self.fit("111", full, epoch)
            torch.save(actor.state_dict(), self.a.out / "warm_111.pt")
            self.use_roles(tune, tg)
        q = self.joint(selected, tune)

        @torch.no_grad()
        def validate(net):
            losses = []
            targets = self.y[self.tensor(tune)]
            for j, logits in self.blocks(net, inner, tune, tx, tg):
                losses.append(-mix(logits, q[j]).gather(1, targets[j, None]).double().log())
            score = torch.cat(losses).mean().item()
            assert np.isfinite(score)
            return score

        _, curve = self.train_c(inner, 120, validate)
        epoch_c = min(curve, key=lambda v: v[1])[0]
        self.record[f"{n}_C"] = curve
        net, _ = self.train_c(full, epoch_c)
        torch.save(net.state_dict(), self.a.out / f"{n}_C.pt")
        x, g = self.features(n, following)
        self.use_roles(following, g)
        self.save_block(str(n), net, full, following, x, g, self.joint(actor, following))
        self.d["role"] = self.original_roles

    @torch.no_grad()
    def save_block(self, name, net, prefix, rows, x, group, q):
        assert torch.isfinite(q).all() and not q[~self.d["mask"][self.tensor(rows)]].any()
        torch.testing.assert_close(q.sum((1, 2)), torch.ones_like(q[:, 0, 0]), atol=2e-6, rtol=0)
        target = self.a.out / name
        target.mkdir()
        logits = np.lib.format.open_memmap(
            target / "logits.npy", mode="w+", dtype="float32", shape=(len(rows), 11, 9, 13)
        )
        reference = None
        if name == "266":
            path = (
                self.a.runs / "team_match_position/study" / f"match_{self.a.view}_{self.a.seed}_C"
            )
            with np.load(path / "validation.npz") as f:
                np.testing.assert_array_equal(f["event"], self.event[rows])
                reference = f["action_event"]
        for j, l in self.blocks(net, prefix, rows, x, group):
            if reference is not None:
                np.testing.assert_allclose(
                    mix(l, q[j]).cpu().numpy(), reference[j.cpu().numpy()], atol=2e-6, rtol=0
                )
            logits[j.cpu().numpy()] = l.cpu().numpy()
        logits.flush()
        np.savez(
            target / "inputs.npz",
            rows=rows,
            group=group.cpu().numpy(),
            joint=q.cpu().numpy(),
            event=self.event[rows],
            player=self.player[rows],
        )
        print("prepared", name, len(rows), flush=True)

    def development(self):
        small, warm, inner, history, train, valid = self.splits
        path = self.a.runs / "team_match_position/study" / f"match_{self.a.view}_{self.a.seed}_C"
        net = load_state(Head(True).to(self.device), path / "action.pt", self.device)
        path = self.a.runs / "direction/player" / f"{self.a.view}_{self.a.seed}" / "111"
        with np.load(path / "validation.npz") as f:
            for k in ("event", "match", "player"):
                np.testing.assert_array_equal(f[k], getattr(self, k)[valid])
            q = self.tensor(f["joint"])
        self.save_block(
            "266",
            net,
            train,
            valid,
            self.raw[self.tensor(valid)],
            self.tensor(self.group[valid]),
            q,
        )

    def prefixes(self):
        small, warm, inner, history, train, valid = self.splits
        for fit, full, end in ((small, warm, history), (inner, history, train)):
            print("fit prefix", len(np.unique(self.match[full])), flush=True)
            self.prefix_predictions(fit, full, np.setdiff1d(end, full))
        (self.a.out / "prefix_selection.json").write_text(json.dumps(self.record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["spatial", "development", "prefixes"])
    for k in ("runs", "model-root", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--folds", type=Path)
    p.add_argument("--view", choices=["main", "lag"], required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--device")
    a = p.parse_args()
    a.data = a.runs / f"{a.view}.npz"
    a.history = a.runs / "direction/inputs" / f"{a.view}.npz"
    a.matches = a.model_root / "model/matches.parquet"
    if a.stage == "spatial":
        build_folds(a)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        job = FixedInputs(a)
        if a.stage == "development":
            job.development()
        else:
            job.prefixes()
