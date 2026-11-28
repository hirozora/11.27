"""Fit the chronological nuisance models and evaluate role and personal action corrections."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from build import ACTION13_NAMES
from train import deterministic, lr_at, rotate_orders
from train_events import EventModel, action_profiles, center_log, role_prior, swap_slots
from train_marked import MarkedActor

GRID = (0, 0.25, 0.5, 1, 2, 4, 8, 16)
SCHEDULE = dict(lr=0.0027, milestones=[96, 108], factor=0.3)


def split_rows(days, val, slot):
    edges = pd.to_datetime(["2017-10-01", "2017-10-21", "2017-12-10", "2017-12-27"])
    edges = edges.to_numpy(dtype="datetime64[D]").astype(int)
    valid = slot >= 0
    prefixes = [np.flatnonzero(valid & ~val & (days <= edge)) for edge in edges]
    return *prefixes, np.flatnonzero(valid & ~val), np.flatnonzero(valid & val)


def static_tables(rows, p, g, z, y, size):
    personal = np.zeros((size, 9, 13), dtype=np.int64)
    role = np.zeros((8, 9, 13), dtype=np.int64)
    np.add.at(personal, (p[rows], z[rows], y[rows]), 1)
    np.add.at(role, (g[rows], z[rows], y[rows]), 1)
    prior = role_prior(role)
    profiles = (personal[:, None] + 50 * prior[None]) / (
        personal.sum(-1, keepdims=True)[:, None] + 50
    )
    return center_log(prior), center_log(profiles)


class ResidualBank:
    """Sufficient statistics for exact (1 + cosine)-weighted and uniform residual means."""

    def __init__(self, entity, zone, keys, residual, size, device):
        # Grouped matrix products avoid building an observations x 64 x 13 tensor.
        index = entity.astype(np.int64) * 9 + zone
        count = np.bincount(index, minlength=size * 9)
        ordered = np.argsort(index, kind="stable")
        starts = np.r_[0, count.cumsum()]
        dim = keys.shape[1]
        moments = np.zeros((size * 9, dim + 1, 14), np.float32)
        for j in np.flatnonzero(count):
            ix = ordered[starts[j] : starts[j + 1]]
            h = keys[ix].astype(np.float64)
            r = residual[ix].astype(np.float64)
            moments[j, 0, 0] = len(ix)
            moments[j, 0, 1:] = r.sum(0)
            moments[j, 1:, 0] = h.sum(0)
            moments[j, 1:, 1:] = h.T @ r
        self.moments = torch.as_tensor(moments.reshape(size, 9, dim + 1, 14), device=device)

    def read(self, entity, query):
        m = self.moments[entity]
        total = m[..., 0, :]
        weighted = total + torch.einsum("bd,bizdk->bizk", query, m[..., 1:, :])
        n = total[..., :1]
        den = weighted[..., :1]
        assert ((n == 0) | (den > 0)).all()
        local = weighted[..., 1:] / torch.where(n > 0, den, 1)
        return local - total[..., 1:] / n.clamp_min(1), n


def mix(logits, joint):
    return (joint.unsqueeze(-1) * logits.softmax(-1)).sum((1, 2))


class Experiment:
    def __init__(self, a):
        self.a = a
        self.device = torch.device(a.device)
        with np.load(a.data) as s, np.load(a.history) as h:
            np.testing.assert_array_equal(s["action13_names"], ACTION13_NAMES)
            for k in ("event", "match"):
                np.testing.assert_array_equal(s[k], h[k])
            self.match, self.event, self.player, group, slot, zone, action, val = (
                s[k]
                for k in ("match", "event", "player", "group", "slot", "zone", "action13", "val")
            )
            self.d = {k: self.tensor(s[k]) for k in ("token", "wzone", "age", "context", "hist")}
            self.d.update(
                marker=self.tensor(h["marker"]),
                strict=self.tensor(h["strict"]),
                mask=self.tensor(self.player != 0),
                role=F.one_hot(self.tensor(group).long(), 8).float(),
            )
        matches = pd.read_parquet(a.matches)
        meta = matches.set_index("match_id").loc[self.match]
        self.day = meta.date.to_numpy()
        self.splits = split_rows(self.day, val, slot)
        assert [len(np.unique(self.match[i])) for i in self.splits] == [70, 88, 160, 199, 266, 57]
        self.slot, self.z, self.y = [self.tensor(x).long() for x in (slot, zone, action)]
        self.group = group
        ids = np.unique(self.player)
        self.size = len(ids)
        self.pid = np.searchsorted(ids, self.player)
        rows = np.arange(len(slot))
        self.count_inputs = (self.pid[rows, slot], group[rows, slot], zone, action, self.size)
        # Only date-forward training-row profiles are used here; lookups are built per prefix.
        role, person, *_ = action_profiles(
            matches, self.match, val, slot, zone, action, self.player, group
        )
        self.profile = {"role": self.tensor(role), "personal": self.tensor(person)}
        self.record = {}

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def lookup(self, rows):
        return tuple(self.tensor(x) for x in static_tables(rows, *self.count_inputs))

    def offsets(self, net, lookup, rows):
        p = self.tensor(self.pid[rows])
        g = self.tensor(self.group[rows]).long()
        return net.area.weight + net.profile(lookup[p, g])

    @torch.no_grad()
    def joint(self, model, rows):
        parts = []
        model.eval()
        for i in self.tensor(rows).split(256):
            s, h = model(self.d, i, True, True)
            parts.append(s.softmax(-1)[:, :, None] * model.area(h).softmax(-1))
        return torch.cat(parts)

    def fit(self, kind, train, epochs, tune=None, lookup=None, joint=None):
        deterministic(self.a.seed)
        model = (MarkedActor() if kind == "111" else EventModel(13)).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0027, weight_decay=0.0001)
        groups = [list(model.parameters())]
        if kind == "111":
            groups = [
                [p for n, p in model.named_parameters() if not n.startswith(("area.", "action."))],
                list(model.area.parameters()),
                list(model.action.parameters()),
            ]
        # Generate all 120 orders so a refit prefix uses the original sampling schedule.
        orders = self.tensor(
            train[rotate_orders(self.match[train], self.a.seed, 120, 128)][:epochs]
        )
        curve, best, checkpoint = [], float("inf"), None
        for epoch, order in enumerate(orders, 1):
            model.train()
            optimizer.param_groups[0]["lr"] = lr_at(SCHEDULE, epoch)
            for i in order.split(256):
                if kind == "111":
                    actor, h = model(self.d, i, True, True)
                    chosen = h[torch.arange(len(i), device=self.device), self.slot[i]]
                    loss = (
                        F.cross_entropy(actor, self.slot[i])
                        + F.cross_entropy(model.area(chosen), self.z[i])
                        + F.cross_entropy(model.action(chosen), self.y[i])
                    )
                else:
                    logits = model.context_logits(self.d, i)
                    if kind != "context":
                        logits = (
                            logits + model.area(self.z[i]) + model.profile(self.profile[kind][i])
                        )
                    loss = F.cross_entropy(logits, self.y[i])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                for params in groups:
                    nn.utils.clip_grad_norm_(params, 5)
                optimizer.step()
            if tune is not None and epoch % 4 == 0:
                score = self.selection_loss(model, kind, tune, lookup, joint)
                assert np.isfinite(score)
                curve.append((epoch, score))
                if score < best:
                    best = score
                    checkpoint = copy.deepcopy(model.state_dict())
        if tune is not None:
            model.load_state_dict(checkpoint)
        return model.eval(), curve

    @torch.no_grad()
    def selection_loss(self, model, kind, rows, lookup, joint):
        model.eval()
        losses = []
        for start in range(0, len(rows), 256):
            ix = rows[start : start + 256]
            i = self.tensor(ix)
            if kind == "111":
                actor, _ = model(self.d, i, True, True)
                loss = F.cross_entropy(actor, self.slot[i], reduction="none")
            else:
                logits = model.context_logits(self.d, i)
                if kind == "personal":
                    p = mix(
                        logits[:, None, None] + self.offsets(model, lookup[1], ix),
                        joint[start : start + len(i)],
                    )
                    loss = -p.gather(1, self.y[i, None]).log().flatten()
                else:
                    if kind == "role":
                        g = self.tensor(self.count_inputs[1][ix]).long()
                        logits = (
                            logits + model.area(self.z[i]) + model.profile(lookup[0][g, self.z[i]])
                        )
                    loss = F.cross_entropy(logits, self.y[i], reduction="none")
            losses.append(loss)
        return torch.cat(losses).double().mean().item()

    def prefix(self, inner, full, kinds, tag):
        tune = np.setdiff1d(full, inner)
        lookup = self.lookup(inner)
        joint = None
        models = {}
        for kind in kinds:
            selected, curve = self.fit(kind, inner, 120, tune, lookup, joint)
            if kind == "111":
                joint = self.joint(selected, tune)
            epoch = min(curve, key=lambda p: p[1])[0]
            models[kind], _ = self.fit(kind, full, epoch)
            torch.save(models[kind].state_dict(), self.a.out / f"{tag}_{kind}.pt")
            self.record[f"{tag}_{kind}"] = {"epoch": epoch, "curve": curve}
            print(tag, kind, epoch, flush=True)
        return models

    @torch.no_grad()
    def residuals(self, model, earlier, rows):
        lookup = self.lookup(earlier)[0]
        out = []
        for ix in np.array_split(rows, (len(rows) + 511) // 512):
            i = self.tensor(ix)
            g = self.tensor(self.count_inputs[1][ix]).long()
            logits = (
                model.context_logits(self.d, i)
                + model.area(self.z[i])
                + model.profile(lookup[g, self.z[i]])
            )
            out.append((F.one_hot(self.y[i], 13) - logits.softmax(-1)).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def forecast(self, prefix, cases, query, residuals, models, joint, scales, calibration):
        context, personal = models["context"], models["personal"]

        def encode(rows):
            return torch.cat(
                [context.encode_context(self.d, i) for i in self.tensor(rows).split(512)]
            )

        earlier_keys = encode(prefix)
        mean = earlier_keys.double().mean(0).float()

        def unit(h):
            h = h - mean
            norm = h.norm(dim=1, keepdim=True)
            assert (norm > 0).all()
            return h / norm

        keys = unit(earlier_keys[self.tensor(np.searchsorted(prefix, cases))]).cpu().numpy()
        query_keys = unit(encode(query))
        actor, group, zone, _, size = self.count_inputs
        person_bank = ResidualBank(actor[cases], zone[cases], keys, residuals, size, self.device)
        role_bank = ResidualBank(group[cases], zone[cases], keys, residuals, 8, self.device)
        lookup = self.lookup(prefix)[1]
        perm = swap_slots(self.player[query], self.group[query])
        losses = {arm: np.zeros(len(grid)) for arm, grid in scales.items()}
        outputs = {}
        coverage = np.zeros(3)
        for start in range(0, len(query), 256):
            sl = slice(start, start + 256)
            ix = query[sl]
            i = self.tensor(ix)
            b = torch.arange(len(i), device=self.device)
            q = joint[sl]
            p_delta, n = person_bank.read(self.tensor(self.pid[ix]), query_keys[sl])
            r_delta, _ = role_bank.read(self.tensor(self.group[ix]).long(), query_keys[sl])
            shrink = n / (n + 50)
            coverage += [float((q * (n[..., 0] >= k)).sum().item()) for k in (1, 10, 50)]
            delta = {
                "A": 0,
                "B": r_delta * shrink,
                "C": p_delta * shrink,
                "swap": p_delta[b[:, None], self.tensor(perm[sl])] * shrink,
            }
            base = personal.context_logits(self.d, i)[:, None, None] + self.offsets(
                personal, lookup, ix
            )
            for arm, grid in scales.items():
                for j, beta in enumerate(grid):
                    branch = (base + beta * delta[arm]).softmax(-1)
                    prob = (q[..., None] * branch).sum((1, 2))
                    losses[arm][j] -= prob[b, self.y[i]].double().log().sum().item()
                    if not calibration:
                        s, z = self.slot[i], self.z[i]
                        qa = q[b, s]
                        preds = {
                            arm: prob,
                            arm
                            + "_actor": (qa[..., None] * branch[b, s]).sum(1)
                            / qa.sum(1, keepdim=True),
                            arm + "_both": branch[b, s, z],
                        }
                        for name, value in preds.items():
                            outputs.setdefault(name, []).append(value.cpu().numpy())
        return (
            {k: v / len(query) for k, v in losses.items()},
            {k: np.concatenate(v) for k, v in outputs.items()},
            (coverage / len(query)).tolist(),
        )

    def run(self):
        a = self.a
        inner88, warm, inner199, history, train, valid = self.splits
        first = np.setdiff1d(history, warm)
        cal = np.setdiff1d(train, history)
        early = self.prefix(inner88, warm, ["role"], "warm")
        r1 = self.residuals(early["role"], warm, first)
        shadow = self.prefix(inner199, history, ["111", "context", "role", "personal"], "history")
        r2 = self.residuals(shadow["role"], history, cal)
        grid_loss, _, cal_cov = self.forecast(
            history,
            first,
            cal,
            r1,
            shadow,
            self.joint(shadow["111"], cal),
            {"B": GRID, "C": GRID},
            True,
        )
        assert all(np.isfinite(v).all() for v in grid_loss.values())
        scale = {k: [GRID[np.argmin(v)]] for k, v in grid_loss.items()}
        scale.update(A=[0], swap=scale["C"])
        path = a.runs / "direction/player" / f"{a.view}_{a.seed}" / "111"
        with np.load(path / "validation.npz") as f:
            for k, array in (("match", self.match), ("event", self.event), ("player", self.player)):
                np.testing.assert_array_equal(f[k], array[valid])
            joint = self.tensor(f["joint"])
        models = {}
        for k in ("context", "personal"):
            net = EventModel(13).to(self.device)
            net.load_state_dict(
                torch.load(
                    a.runs / "event13" / f"{a.view}_{a.seed}" / k / "best.pt",
                    weights_only=True,
                    map_location=self.device,
                )
            )
            models[k] = net.eval()
        _, pred, cov = self.forecast(
            train, np.r_[first, cal], valid, np.concatenate([r1, r2]), models, joint, scale, False
        )
        with np.load(path / "events.npz") as f:
            np.testing.assert_array_equal(f["event"], self.event[valid])
            np.testing.assert_array_equal(f["match"], self.match[valid])
            np.testing.assert_allclose(pred["A"], f["predicted"], atol=2e-6, rtol=0)
        np.savez(
            a.out / "validation.npz",
            event=self.event[valid],
            match=self.match[valid],
            action=self.count_inputs[3][valid],
            **pred,
        )
        report = dict(
            view=a.view,
            seed=a.seed,
            grid=GRID,
            scales=scale,
            selection=self.record,
            calibration={k: v.tolist() for k, v in grid_loss.items()},
            coverage_thresholds=[1, 10, 50],
            calibration_coverage=cal_cov,
            development_coverage=cov,
            splits=[
                dict(
                    matches=np.unique(self.match[ix]).tolist(),
                    actions=len(ix),
                    first_day=int(self.day[ix].min()),
                    last_day=int(self.day[ix].max()),
                )
                for ix in (warm, first, cal, valid)
            ],
        )
        (a.out / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "history", "matches", "runs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--view", choices=["main", "lag"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    Experiment(args).run()
