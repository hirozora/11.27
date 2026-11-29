"""Fit one chronological Seq2Event transfer run. The development block is prediction only."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import RELEASE
from train import deterministic, lr_at, rotate_orders
from actor_baselines import Seq2EventHistory
from train_residual_actions import Experiment, SCHEDULE, mix
from evaluate import SEEDS

RECIPES = (0.01, 0.0003, 0.001, 0.0027)
CONFIG = json.loads((RELEASE / "configs/actor_baselines/england.json").read_text())[
    "encoders"
]["seq2event"]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


class Forecast(nn.Module):
    def __init__(self, personal):
        super().__init__()
        self.encoder = Seq2EventHistory(CONFIG)
        # Index 7 explicitly represents actions requiring unavailable tags.
        self.encoder.emb = nn.Embedding(
            8, CONFIG["action_embedding"], scale_grad_by_freq=True
        )
        self.event = nn.Linear(66, 13)
        self.location = nn.Linear(66, 2)
        if personal:
            self.area = nn.Embedding(9, 13)
            self.profile = nn.Linear(13, 13, bias=False)

    def forward(self, d, i):
        h = self.encoder(
            dict(actions=d["cat"][i], continuous=d["cont"][i], valid=d["valid"][i])
        )
        h = torch.cat((h, d["query"][i]), 1)
        return self.event(h), self.location(h)


class Study(Experiment):
    forecast = Forecast
    profile_arms = (("B", True),)
    spatial_width = 2
    spatial_name = "xy"

    def __init__(self, a):
        super().__init__(a)
        self.dest = a.out / f"{a.view}_{a.seed}"
        self.dest.mkdir()
        self.old = a.runs / "action_ownership" / self.dest.name
        with np.load(a.out / f"{a.view}.npz") as f:
            np.testing.assert_array_equal(f["event"], self.event)
            self.native = {k: self.tensor(f[k]) for k in ("cat", "cont", "query", "xy")}
            self.native["valid"] = self.tensor(f["source"] >= 0)
        self.raw_cont = self.native["cont"]
        self.coord_mask = self.native["cat"][:, -1] != 1
        self.ledger = {}
        self.role = self.d["role"]

    def block(self, prefix, rows):
        n = len(np.unique(self.match[prefix]))
        old = self.old
        if n in (88, 199):
            with np.load(old / str(n) / "inputs.npz") as f:
                for k, ref in (
                    ("rows", rows),
                    ("event", self.event[rows]),
                    ("player", self.player[rows]),
                ):
                    np.testing.assert_array_equal(f[k], ref)
                q, groups = self.tensor(f["joint"]), self.tensor(f["group"]).long()
        else:
            if n == 266:
                groups = self.tensor(self.group[rows]).long()
            else:
                folder = (
                    self.a.runs / "action_ownership" / f"folds_{self.a.view}" / str(n)
                )
                with np.load(folder / "keys.npz") as f:
                    ix = np.searchsorted(f["rows"], rows)
                    np.testing.assert_array_equal(f["rows"][ix], rows)
                    np.testing.assert_array_equal(f["player"][ix], self.player[rows])
                    groups = self.tensor(f["group"][ix]).long()
            if n == 70:
                curve = json.loads((old / "prefix_selection.json").read_text())[
                    "88_actor"
                ]
                epoch = min(curve, key=lambda x: x[1])[0]
            else:
                run = self.a.runs / "residual_actions" / self.dest.name / "run.json"
                epoch = json.loads(run.read_text())["selection"]["history_111"]["epoch"]
            self.d["role"] = self.role
            actor, _ = self.fit("111", prefix, epoch)
            self.d["role"] = self.role.clone()
            self.d["role"][rows] = F.one_hot(groups, 8).float()
            q = self.joint(actor, rows)
            self.d["role"] = self.role
            self.ledger[f"actor_{n}"] = dict(
                epoch=epoch, parameters=sum(p.numel() for p in actor.parameters())
            )
            if n == 266:
                torch.save(actor.state_dict(), self.dest / "actor.pt")
        assert not q[~self.d["mask"][rows]].any()
        torch.testing.assert_close(
            q.sum((1, 2)), torch.ones_like(q[:, 0, 0]), rtol=0, atol=2e-6
        )
        return dict(rows=rows, q=q, groups=groups, table=self.lookup(prefix)[1])

    def normalize(self, rows):
        # Use only valid history items in the fitting prefix; accumulate in chunks.
        sums = self.raw_cont.new_zeros(self.raw_cont.shape[-1], dtype=torch.float64)
        squares = torch.zeros_like(sums)
        count = 0
        for i in self.tensor(rows).split(2048):
            x = self.raw_cont[i][self.native["valid"][i]].double()
            sums += x.sum(0)
            squares += x.square().sum(0)
            count += len(x)
        mean = sums / count
        scale = (squares / count - mean.square()).clamp_min(1e-10).sqrt()
        self.native["cont"] = (self.raw_cont - mean.float()) / scale.float()
        return dict(mean=mean.tolist(), scale=scale.tolist())

    def terms(self, net, i, weight, personal):
        logits, xy = net(self.native, i)
        if personal:
            logits = (
                logits + net.area(self.z[i]) + net.profile(self.profile["personal"][i])
            )
        ce = (
            F.cross_entropy(logits, self.y[i], reduction="none") * weight[self.y[i]]
        ).mean()
        mask = self.coord_mask[i]
        err = (xy - self.native["xy"][i])[mask]
        rmse = err.norm() / max(1, err.numel()) ** 0.5
        return 5 * ce, rmse

    @torch.no_grad()
    def outputs(self, net, block, personal):
        net.eval()
        for j in self.tensor(np.arange(len(block["rows"]))).split(256):
            ix = block["rows"][j.cpu().numpy()]
            i = self.tensor(ix)
            logits, xy = net(self.native, i)
            if personal:
                profile = block["table"][self.tensor(self.pid[ix]), block["groups"][j]]
                logits = logits[:, None, None] + net.area.weight + net.profile(profile)
            yield j, i, logits, xy

    @torch.no_grad()
    def validation(self, net, block, personal, weight):
        nll = ce = se = 0.0
        coords = 0
        for j, i, l, xy in self.outputs(net, block, personal):
            y = self.y[i]
            if personal:
                p = mix(l, block["q"][j])
                observed = l[
                    torch.arange(len(i), device=i.device), self.slot[i], self.z[i]
                ]
            else:
                p, observed = l.softmax(-1), l
            nll += -p.gather(1, y[:, None]).double().log().sum()
            ce += (
                (F.cross_entropy(observed, y, reduction="none") * weight[y])
                .double()
                .sum()
            )
            err = (xy - self.native["xy"][i])[self.coord_mask[i]]
            se += err.double().square().sum()
            coords += err.numel()
        n = len(block["rows"])
        return float(nll / n), float(5 * ce / n + (se / max(1, coords)) ** 0.5)

    def loss_weights(self, rows, recipe):
        weight = torch.ones(13, device=self.device)
        if recipe == 0:
            counts = self.y[rows].bincount(minlength=13)
            assert counts.min() > 0
            weight = 1 / counts.float()
            weight /= weight.sum()
        return weight

    def fit_base(self, rows, block, personal, recipe, epochs, replay=None, audit=False):
        seed = self.a.seed
        deterministic(seed)
        net = self.forecast(personal).to(self.device)
        weight = self.loss_weights(rows, recipe)
        if recipe == 0:
            opt = torch.optim.Adam(net.parameters(), lr=RECIPES[0], eps=1e-16)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, factor=0.1, patience=3
            )
        else:
            opt = torch.optim.AdamW(
                net.parameters(), lr=RECIPES[recipe], weight_decay=0.0001
            )
        orders = rotate_orders(self.match[rows], seed, 120, 128)
        curve, schedule, grads = [], [], {}
        for epoch, order in enumerate(orders[:epochs], 1):
            net.train()
            if replay is not None:
                opt.param_groups[0]["lr"] = replay[epoch - 1]
            elif recipe:
                opt.param_groups[0]["lr"] = lr_at(
                    dict(SCHEDULE, lr=RECIPES[recipe]), epoch
                )
            schedule.append(opt.param_groups[0]["lr"])
            for i in self.tensor(rows[order]).split(256):
                ce, rmse = self.terms(net, i, weight, personal)
                opt.zero_grad(set_to_none=True)
                (ce + rmse).backward()
                if recipe:
                    nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
            if audit and epoch in (4, epochs):
                # Same eight training batches for all seeds and both arms in this view.
                fixed = np.random.default_rng(SEEDS[0]).choice(
                    rows, 2048, replace=False
                )
                pairs = []
                with torch.random.fork_rng(devices=[self.device.index]):
                    torch.manual_seed(SEEDS[0])
                    for i in self.tensor(fixed).split(256):
                        ce, rmse = self.terms(net, i, weight, personal)
                        params = list(net.encoder.parameters())
                        g, h = [
                            torch.cat(
                                [
                                    v.flatten()
                                    for v in torch.autograd.grad(
                                        loss, params, retain_graph=True
                                    )
                                ]
                            )
                            for loss in (ce, rmse)
                        ]
                        pairs.append(
                            [
                                float(F.cosine_similarity(g, h, dim=0)),
                                float(g.norm() / h.norm()),
                            ]
                            if min(g.norm(), h.norm()) > 0
                            else None
                        )
                valid = [p for p in pairs if p is not None]
                grads[epoch] = dict(
                    batches=pairs,
                    negative_fraction=(
                        sum(p[0] < 0 for p in valid) / len(valid) if valid else None
                    ),
                )
            if block is not None and (recipe == 0 or epoch % 4 == 0):
                nll, joint = self.validation(net, block, personal, weight)
                if recipe == 0:
                    scheduler.step(joint)
                if epoch % 4 == 0:
                    assert np.isfinite(nll)
                    curve.append((epoch, nll, joint))
        return net, dict(curve=curve, lr=schedule, gradients=grads)

    def run(self):
        small, warm, inner, hist, train, dev = self.splits
        blocks = {}
        for inside, full, following in (
            (small, warm, np.setdiff1d(hist, warm)),
            (inner, hist, np.setdiff1d(train, hist)),
            (hist, train, dev),
        ):
            n = len(np.unique(self.match[full]))
            m = len(np.unique(self.match[inside]))
            print("prefix", n, flush=True)
            tune = (
                blocks[m]
                if m in blocks
                else self.block(inside, np.setdiff1d(full, inside))
            )
            np.testing.assert_array_equal(tune["rows"], np.setdiff1d(full, inside))
            start = time.monotonic()
            block = self.block(full, following)
            self.ledger[f"prepare_{n}_seconds"] = time.monotonic() - start
            blocks[n] = block
            folder = self.dest / str(n)
            folder.mkdir()
            meta = {}
            norm = self.normalize(inside)
            if self.a.seed == SEEDS[0]:
                recipes = range(4)
            else:
                first = (
                    self.a.out / f"{self.a.view}_{SEEDS[0]}" / str(n) / "selection.json"
                )
                recipes = [json.loads(first.read_text())["recipe"]]
            trials = {}
            for recipe in recipes:
                start = time.monotonic()
                _, trial = self.fit_base(inside, tune, False, recipe, 120)
                trial["seconds"] = time.monotonic() - start
                trials[recipe] = trial
                print(
                    "pure recipe",
                    n,
                    recipe,
                    min(x[1] for x in trial["curve"]),
                    flush=True,
                )
            best, ep, recipe = min(
                (v[1], v[0], r) for r, u in trials.items() for v in u["curve"]
            )
            profiles = {}
            for arm, kind in self.profile_arms:
                start = time.monotonic()
                _, result = self.fit_base(inside, tune, kind, recipe, 120)
                result["seconds"] = time.monotonic() - start
                profiles[arm] = result
            final_norm = self.normalize(full)
            np.savez(
                folder / "inputs.npz",
                rows=following,
                match=self.match[following],
                event=self.event[following],
                player=self.player[following],
                joint=block["q"].cpu(),
                group=block["groups"].cpu(),
            )
            for arm, is_person, search in (
                ("A", False, trials[recipe]),
                *((arm, kind, profiles[arm]) for arm, kind in self.profile_arms),
            ):
                ep = min(search["curve"], key=lambda x: (x[1], x[0]))[0]
                start = time.monotonic()
                net, log = self.fit_base(
                    full, None, is_person, recipe, ep, search["lr"], audit=n == 266
                )
                meta[arm] = dict(
                    epoch=ep,
                    parameters=sum(p.numel() for p in net.parameters()),
                    seconds=time.monotonic() - start,
                    **log,
                )
                torch.save(net.state_dict(), folder / f"{arm}.pt")
                shape = (
                    (len(following), 11, 9, 13) if is_person else (len(following), 13)
                )
                scores = np.lib.format.open_memmap(
                    folder / f"{arm}.npy", mode="w+", dtype="float32", shape=shape
                )
                coords = np.empty((len(following), self.spatial_width), np.float32)
                for j, i, l, xy in self.outputs(net, block, is_person):
                    scores[j.cpu().numpy()] = l.cpu().numpy()
                    coords[j.cpu().numpy()] = xy.cpu().numpy()
                scores.flush()
                np.save(folder / f"{arm}_{self.spatial_name}.npy", coords)
            save_json(
                folder / "selection.json",
                dict(
                    recipe=recipe,
                    trials=trials,
                    personal=profiles["B"],
                    profile_selection=profiles,
                    refit=meta,
                    fit_norm=norm,
                    refit_norm=final_norm,
                ),
            )
        save_json(self.dest / "upstream.json", self.ledger)


def arguments(*, participants=False):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model-root", "runs", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    if participants:
        p.add_argument("--participants", required=True, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--view", choices=("main", "lag"), required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    a.data = a.runs / f"{a.view}.npz"
    a.history = a.runs / "direction/inputs" / f"{a.view}.npz"
    a.matches = a.model_root / "model/matches.parquet"
    return a


if __name__ == "__main__":
    Study(arguments()).run()
