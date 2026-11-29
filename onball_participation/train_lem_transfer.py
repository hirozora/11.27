"""Fit chronological tabular LEM variants. Candidate probabilities are fixed external predictions."""

import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from audit_nmstpp_forecasts import actor_distribution, historical_groups, read
from evaluate import SEEDS
from train import deterministic, rotate_orders
from train_events import swap_slots
from train_residual_actions import split_rows, static_tables
from train_seq2event_transfer import save_json


class LEM(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(17 + 32 * 6, 196)
        self.second = nn.Linear(196, 196)
        self.candidate = nn.Linear(8 + 9 + 13 + 22 + 1, 196, bias=False)
        nn.init.zeros_(self.candidate.weight)
        self.third = nn.Linear(196, 196)
        self.output = nn.Linear(196, 101)

    def activate(self, x):
        x = F.relu(x)
        # Couple dropout across candidates of a query, including at the final decoder.
        return (
            x * F.dropout(torch.ones_like(x[:, :1]), 0.3, self.training)
            if x.ndim == 3
            else F.dropout(x, 0.3, self.training)
        )

    def decoder(self, r):
        return self.output(self.activate(self.third(r)))

    @staticmethod
    def logprob(logits):
        return F.log_softmax(F.logsigmoid(logits[..., :13]), dim=-1)

    def forward(self, x, arm, features=None, q=None):
        h = self.second(self.activate(self.first(x)))
        if arm in ("A", "B", "warm"):
            l = self.decoder(self.activate(h))
            return l if arm == "warm" else self.logprob(l)
        r = self.activate(h[:, None] + self.candidate(features))
        if arm == "C":
            return self.logprob(self.decoder((r * q[..., None]).sum(1)))
        assert arm == "D"
        lp = self.logprob(self.decoder(r))
        return torch.logsumexp(lp + q.log()[..., None], dim=1)


class Study:
    def __init__(self, a):
        self.a = a
        self.tensor = lambda x: torch.as_tensor(x, device=a.device)
        self.dest = a.out / f"{a.view}_{a.seed}"
        self.dest.mkdir()
        v = read(a.out / f"{a.view}.npz", "event match state history")
        labels = read(a.out / "labels.npz", "event action xy")
        np.testing.assert_array_equal(labels["event"], v["event"])
        self.event, self.match = v["event"], v["match"]
        self.state = self.tensor(v["state"])
        self.history = self.tensor(v["history"])
        self.y = self.tensor(labels["action"]).long()
        self.xy = self.tensor(labels["xy"]).long()
        b = read(
            a.runs / f"{a.view}.npz",
            "event match val player group slot zone action13 token wzone age context hist",
        )
        for k in ("event", "match"):
            np.testing.assert_array_equal(b[k], v[k])
        np.testing.assert_array_equal(b["action13"], labels["action"])
        m = pd.read_parquet(a.model_root / "model/matches.parquet").set_index(
            "match_id"
        )
        days = m.date.loc[self.match].to_numpy()
        small, warm, _, hist, train, dev = split_rows(
            days, b["val"], np.zeros_like(b["slot"])
        )
        self.small, self.early, self.warm = small, np.setdiff1d(warm, small), warm
        self.first, self.cal, self.dev = (
            np.setdiff1d(hist, warm),
            np.setdiff1d(train, hist),
            dev,
        )
        assert list(map(len, (warm, self.first, self.cal, dev))) == [
            99031,
            128494,
            76074,
            65133,
        ]
        self.reachable = b["slot"] >= 0
        self.history_player = self.tensor(b["hist"])
        self.joint = self.tensor(np.zeros((len(days), 11, 9), np.float32))
        self.groups = self.tensor(np.zeros((len(days), 11), np.uint8))
        self.fold = self.tensor(np.zeros(len(days), np.int8))
        ids = np.unique(b["player"])
        self.pid = self.tensor(np.searchsorted(ids, b["player"]))
        pm = pd.read_parquet(
            a.model_root / "player_match.parquet",
            filters=[("match_id", "in", list(np.unique(self.match[train])))],
        )
        pm = pm.dropna(subset=["dx"]).copy()
        pm["date"] = pm.match_id.map(m.date)
        pm["weight"] = pm.n_events.astype(float)
        pm["horizontal"], pm["lateral"] = pm.dx * pm.weight, pm.mean_y * pm.weight
        allids = np.union1d(ids, pm.player_id)
        roles = json.loads((a.model_root / "model/summary.json").read_text())["roles"]
        keepers = [
            p["wyId"]
            for p in json.loads((a.raw_root / "entities/players.json").read_text())
            if p["role"]["code2"] == "GK"
        ]
        marker = read(
            a.runs / "direction/inputs" / f"{a.view}.npz", "event marker strict"
        )
        np.testing.assert_array_equal(marker["event"], self.event)
        slot = b["slot"]
        ix = np.arange(len(days))
        actual = np.searchsorted(ids, b["player"][ix, slot])
        group = b["group"][ix, slot]
        banks = []
        name = self.dest.name
        checkpoints = [
            a.runs / "action_ownership" / name / "warm_111.pt",
            a.runs / "residual_actions" / name / "history_111.pt",
            a.runs / "seq2event_transfer" / name / "actor.pt",
        ]
        for fold, (prefix, rows, ck) in enumerate(
            zip((warm, hist, train), (self.first, self.cal, dev), checkpoints)
        ):
            cut = days[rows].min()
            assert days[prefix].max() < cut
            groups = historical_groups(pm, cut, roles, allids, keepers)[
                np.searchsorted(allids, b["player"][rows])
            ]
            q, _ = actor_distribution(a, ck, rows, b, marker, groups, False)
            valid = self.reachable[rows]
            n = len(np.unique(self.match[prefix]))
            with np.load(
                a.runs / "seq2event_transfer" / name / str(n) / "inputs.npz"
            ) as f:
                np.testing.assert_array_equal(f["rows"], rows[valid])
                np.testing.assert_array_equal(f["group"], groups[valid])
                # Reproduce the archive's batch ordering for its bfloat16 GRU.
                matched, _ = actor_distribution(
                    a, ck, rows[valid], b, marker, groups[valid], False
                )
                np.testing.assert_allclose(f["joint"], matched, atol=2e-6, rtol=0)
            np.testing.assert_allclose(q.sum((1, 2)), 1, atol=2e-6, rtol=0)
            assert not q[b["player"][rows] == 0].any()
            self.joint[rows], self.groups[rows], self.fold[rows] = (
                self.tensor(q),
                self.tensor(groups),
                fold,
            )
            banks.append(
                static_tables(
                    prefix[self.reachable[prefix]],
                    actual,
                    group,
                    b["zone"],
                    b["action13"],
                    len(ids),
                )[1]
            )
        self.bank = self.tensor(np.stack(banks))
        self.zone = torch.eye(9, device=a.device)
        self.swap = self.tensor(
            swap_slots(b["player"][dev], self.groups[dev].cpu().numpy())
        )
        self.check()

    def inputs(self, i, arm):
        hist = self.history[i].float()
        if arm == "A":
            hist[:, 3:] = -1
        return torch.cat([self.state[i], hist.flatten(1)], 1)

    def candidate_inputs(self, i, swap=None):
        q = self.joint[i]
        groups = self.groups[i].long()
        pid = self.pid[i]
        if swap is not None:
            pid = pid.gather(1, swap)
        profile = self.bank[self.fold[i, None].long(), pid, groups]

        def broadcast(x):
            return x.unsqueeze(2).expand(-1, -1, 9, -1)

        x = torch.cat(
            [
                broadcast(F.one_hot(groups, 8)),
                self.zone.expand(len(i), 11, -1, -1),
                profile,
                broadcast(self.history_player[i].float()),
                q.unsqueeze(-1),
            ],
            -1,
        )
        return x.flatten(1, 2), q.flatten(1)

    def check(self):
        deterministic(self.a.seed)
        net = LEM().to(self.a.device).eval()
        i = self.tensor(self.first[:12])
        x = self.inputs(i, "B")
        f, q = self.candidate_inputs(i)
        with torch.no_grad():
            base = net(x, "B")
            for arm in ("C", "D"):
                torch.testing.assert_close(net(x, arm, f, q), base, rtol=0, atol=2e-6)
            nn.init.normal_(net.candidate.weight, std=0.06)
            perm = torch.arange(98, -1, -1, device=i.device)
            for arm in ("C", "D"):
                torch.testing.assert_close(
                    net(x, arm, f, q),
                    net(x, arm, f[:, perm], q[:, perm]),
                    atol=3e-6,
                    rtol=0,
                )
            one = F.one_hot(q.argmax(1), 99).float()
            torch.testing.assert_close(
                net(x, "C", f, one), net(x, "D", f, one), atol=3e-6, rtol=0
            )
        print("candidate alignment and pooling checks passed", flush=True)

    def warm_loss(self, net, i, arm):
        x = self.inputs(i, arm)
        losses = []
        # Each event contributes equally regardless of available coordinates.
        mask_xy = (self.xy[i] >= 0).all(1)
        for field in range(3):
            target = self.y[i] if field == 0 else self.xy[i, field - 1]
            logits = net(x.clone(), "warm")
            loss = F.binary_cross_entropy_with_logits(
                logits, F.one_hot(target.clamp_min(0), 101).float(), reduction="none"
            ).mean(1)
            losses.append(loss if field == 0 else loss * mask_xy)
            x[:, field + 1] = target.float()
        return (sum(losses) / (1 + 2 * mask_xy)).mean()

    def predict_batch(self, net, i, arm, swap=None):
        extra = self.candidate_inputs(i, swap) if arm in ("C", "D") else ()
        return net(self.inputs(i, arm), arm, *extra)

    @torch.no_grad()
    def predict(self, net, rows, arm, swap=False):
        net.eval()
        parts = []
        for j in range(0, len(rows), 256):
            i = self.tensor(rows[j : j + 256])
            parts.append(
                self.predict_batch(
                    net, i, arm, self.swap[j : j + 256] if swap else None
                )
            )
        return torch.cat(parts)

    def fit(self, arm, rows, epochs, lr, initial, valid, pretrain=False):
        deterministic(self.a.seed)
        net = LEM().to(self.a.device)
        if initial is not None:
            net.load_state_dict(initial)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        orders = rotate_orders(self.match[rows], self.a.seed, epochs, 128)
        best = float("inf")
        curve = []
        selected = None
        for epoch, order in enumerate(orders, 1):
            net.train()
            for i in self.tensor(rows[order]).split(256):
                loss = (
                    self.warm_loss(net, i, arm)
                    if pretrain
                    else F.nll_loss(self.predict_batch(net, i, arm), self.y[i])
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 5.0, error_if_nonfinite=True
                )
                opt.step()
            if valid is not None and epoch % 4 == 0:
                with torch.no_grad():
                    lp = self.predict(net, valid, arm)
                    score = F.nll_loss(lp.double(), self.y[valid]).item()
                curve.append((epoch, score))
                if score < best:
                    best = score
                    selected = copy.deepcopy(net.state_dict())
                if epoch % 24 == 0:
                    print(
                        arm,
                        "warm" if pretrain else "event",
                        lr,
                        epoch,
                        score,
                        flush=True,
                    )
        if valid is not None:
            net.load_state_dict(selected)
        return net, curve

    def run(self):
        initials = {}
        for arm in ("A", "B"):
            _, curve = self.fit(arm, self.small, 120, 0.001, None, self.early, True)
            epoch = min(curve, key=lambda p: p[1])[0]
            net, _ = self.fit(arm, self.warm, epoch, 0.001, None, None, True)
            initials[arm] = copy.deepcopy(net.state_dict())
            torch.save(initials[arm], self.dest / f"warm_{arm}.pt")
            save_json(self.dest / f"warm_{arm}.json", dict(epoch=epoch, curve=curve))
        for arm in "ABCD":
            initial = initials["A" if arm == "A" else "B"]
            rates = (
                [0.0003, 0.001]
                if self.a.seed == SEEDS[0]
                else [
                    json.loads(
                        (
                            self.a.out / f"{self.a.view}_{SEEDS[0]}" / f"{arm}.json"
                        ).read_text()
                    )["lr"]
                ]
            )
            best = float("inf")
            trials = {}
            for lr in rates:
                net, curve = self.fit(arm, self.first, 120, lr, initial, self.cal)
                ep, loss = min(curve, key=lambda p: p[1])
                trials[lr] = curve
                if loss < best:
                    best = loss
                    epoch = ep
                    chosen = lr
                    lp = self.predict(net, self.cal, arm).double()
            grid = []
            for k in range(-32, 33):
                t = 2 ** (k / 32)
                grid.append(
                    (F.cross_entropy(lp / t, self.y[self.cal]).item(), abs(t - 1), t)
                )
            t = min(grid)[-1]
            net, _ = self.fit(
                arm, np.r_[self.first, self.cal], epoch, chosen, initial, None
            )
            pred = self.predict(net, self.dev, arm).double()
            arrays = dict(
                event=self.event[self.dev],
                match=self.match[self.dev],
                action=self.y[self.dev].cpu().numpy(),
                reachable=self.reachable[self.dev],
                raw=pred.exp().cpu().numpy(),
                predicted=(pred / t).softmax(1).cpu().numpy(),
            )
            if arm in ("C", "D"):
                arrays["swap"] = (
                    (self.predict(net, self.dev, arm, True).double() / t)
                    .softmax(1)
                    .cpu()
                    .numpy()
                )
            np.savez(self.dest / f"{arm}.npz", **arrays)
            torch.save(net.state_dict(), self.dest / f"{arm}.pt")
            save_json(
                self.dest / f"{arm}.json",
                dict(
                    epoch=epoch,
                    lr=chosen,
                    temperature=t,
                    curve=trials,
                    calibration=grid,
                ),
            )
            print("archived", arm, epoch, chosen, t, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model-root", "runs", "raw-root", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--view", required=True, choices=["main", "lag"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    deterministic(a.seed)
    Study(a).run()
