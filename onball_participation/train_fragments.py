"""Train personal and role fragment heads on archived date-forward probabilities."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import VOCAB
from train import deterministic, lr_at, rotate_orders
from train_residual_actions import mix, SCHEDULE

COARSE = list(range(10)) + [0, 0, 0]


class FragmentHead(nn.Module):
    def __init__(self, transfer=False):
        super().__init__()
        self.transfer = transfer
        role_width = 8 if transfer else 0
        self.event = nn.Embedding(
            1 + 2 * len(VOCAB["sub_event_name"]), 8, padding_idx=0
        )
        self.zone = nn.Embedding(10, 4)
        self.encoder = nn.Sequential(
            nn.Linear(3 * (17 + role_width) + 2 + 6, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(16 * 2 + 1 + 9 + 13 + role_width, 32),
            nn.GELU(),
            nn.Linear(32, 10),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("classes", torch.tensor(COARSE))
        self.register_buffer("zones", torch.eye(9))

    def forward(self, d, rows, personal, observed=False, *, shared=False):
        marker = d["marker"][rows].long()
        group = d["group"][rows].long()
        source = group.gather(1, marker.clamp_min(0))
        assignable = (marker >= 0) & (source != 7)
        slots = torch.arange(11, device=rows.device).expand(len(rows), -1)
        key = marker if personal else source
        target = slots if personal else group
        key = torch.where(assignable, key, -1)
        target = torch.where(group != 7, target, -2)
        b = torch.arange(len(rows), device=rows.device)
        if observed:
            truth = d["slot"][rows].long()
            target = target[b, truth, None]
            slots = truth[:, None]
        center = d["center"][rows]
        select = (target[:, :, None] == key[:, None]) & center[:, None]
        if shared:
            select = (assignable & center)[:, None].expand_as(select)
        count = ((slots[:, :, None] == marker[:, None]) & center[:, None]).sum(-1)
        token = d["token"][rows].long()
        area = self.zone(d["wzone"][rows].long())
        secs = d["seconds"][rows]
        age = torch.log1p(secs.clamp(max=3600)) / 8
        features = torch.cat((self.event(token), area, age.unsqueeze(-1)), -1)
        actor = d["actor"][rows]

        def encode(indices, subject):
            valid = indices != 0
            pos = (indices.long() - 1).clamp_min(0)
            row = b[:, None, None]
            owner = key[row, pos]
            opp = token[row, pos] > len(VOCAB["sub_event_name"])
            known = (owner >= 0) & (subject[:, :, None] >= 0)
            same = known & (owner == subject[:, :, None])
            flags = torch.stack((same, known & ~same, opp, ~known & ~opp), -1)
            parts = [features[row, pos], flags]
            if self.transfer:
                absolute = d["step_role"][rows][row, pos].long()
                parts.append(F.one_hot(absolute, 8))
            step = torch.cat(parts, -1) * valid[..., None]
            ids = actor[row, pos]
            times = secs[row, pos]
            gaps = (
                torch.log1p((times[..., :-1] - times[..., 1:]).abs().clamp(max=3600))
                / 8
            )
            gaps = gaps * (valid[..., :-1] & valid[..., 1:])
            repeats = []
            for j, k in ((0, 1), (1, 2), (0, 2)):
                pair = (
                    valid[..., j]
                    & valid[..., k]
                    & (ids[..., j] > 0)
                    & (ids[..., k] > 0)
                )
                repeats.extend([pair, pair & (ids[..., j] == ids[..., k])])
            return self.encoder(
                torch.cat((step.flatten(2), gaps, torch.stack(repeats, -1)), -1)
            ) * valid.any(-1, keepdim=True)

        local = encode(d["local"][rows], key)
        pooled = torch.bmm(select.float(), local) / select.sum(
            -1, keepdim=True
        ).clamp_min(1)
        suffix = encode(
            d["suffix"][rows, None].expand(-1, target.shape[1], -1),
            torch.full_like(target, -2) if shared else target,
        )
        summary = torch.cat(
            (suffix, pooled, torch.log1p(count.float()).unsqueeze(-1)), -1
        )
        if self.transfer:
            roles = group.gather(1, slots)
            summary = torch.cat((summary, F.one_hot(roles, 8)), -1)
        if observed:
            z = d["zone"][rows].long()
            base = d["logits"][rows, truth, z]
            evidence = torch.cat(
                (summary[:, 0], self.zones[z], base - base.mean(-1, keepdim=True)), -1
            )
            mask = d["visible"][rows, None]
        else:
            base = d["logits"][rows]
            evidence = torch.cat(
                (
                    summary[:, :, None].expand(-1, -1, 9, -1),
                    self.zones.expand(len(rows), 11, -1, -1),
                    base - base.mean(-1, keepdim=True),
                ),
                -1,
            )
            mask = d["visible"][rows, None, None, None]
        return base + self.head(evidence)[..., self.classes] * mask


def load(args):
    folder = args.runs / "action_ownership" / f"{args.view}_{args.seed}"
    blocks = [folder / str(n) for n in (88, 199, 266)]
    arrays = []
    for path in blocks:
        with np.load(path / "inputs.npz") as f:
            arrays.append({k: f[k] for k in f.files})
    rows = np.concatenate([x["rows"] for x in arrays])
    bounds = np.r_[0, np.cumsum([len(x["rows"]) for x in arrays])]
    assert len(np.unique(rows)) == len(rows)
    d = {}

    def put(k, v):
        d[k] = torch.as_tensor(v, device=args.device)

    with np.load(args.runs / f"{args.view}.npz") as f, np.load(
        args.out / f"{args.view}.npz"
    ) as h:
        event, match = f["event"][rows], f["match"][rows]
        np.testing.assert_array_equal(event, h["event"][rows])
        np.testing.assert_array_equal(
            event, np.concatenate([x["event"] for x in arrays])
        )
        np.testing.assert_array_equal(
            f["player"][rows], np.concatenate([x["player"] for x in arrays])
        )
        for k in ("token", "wzone", "slot", "zone", "action13"):
            put(k, f[k][rows])
        for k in h.files:
            if k != "event":
                put(k, h[k][rows])
    for k in ("joint", "group"):
        put(k, np.concatenate([x[k] for x in arrays]))
    d["logits"] = torch.empty((len(rows), 11, 9, 13), device=args.device)
    splits = []
    for path, start, end in zip(blocks, bounds, bounds[1:]):
        d["logits"][start:end].copy_(
            torch.from_numpy(np.load(path / "logits.npy", mmap_mode="c"))
        )
        splits.append(np.arange(start, end))
    return d, splits, match, event


@torch.no_grad()
def predict(net, d, rows, personal):
    p, oracle = [], []
    for i in rows.split(256):
        logits = net(d, i, personal) if net is not None else d["logits"][i]
        q = d["joint"][i]
        p.append(mix(logits, q))
        b = torch.arange(len(i), device=i.device)
        actor = d["slot"][i].long()
        w = q[b, actor]
        oracle.append(
            (w[..., None] * logits[b, actor].softmax(-1)).sum(1)
            / w.sum(-1, keepdim=True)
        )
    return torch.cat(p), torch.cat(oracle)


def fit(d, match, rows, cal, personal, seed, epochs):
    deterministic(seed)
    net = FragmentHead().to(d["logits"].device)
    opt = torch.optim.AdamW(net.parameters(), lr=SCHEDULE["lr"], weight_decay=0.0001)
    curve = []
    orders = rotate_orders(match[rows], seed, 120, 128)[:epochs]
    for epoch, order in enumerate(orders, 1):
        opt.param_groups[0]["lr"] = lr_at(SCHEDULE, epoch)
        for i in torch.as_tensor(rows[order], device=net.classes.device).split(256):
            logits = net(d, i, personal, observed=True)
            ordinary = logits[:, [0, 10, 11, 12]].logsumexp(1, keepdim=True)
            loss = F.cross_entropy(
                torch.cat((ordinary, logits[:, 1:10]), 1),
                net.classes[d["action13"][i].long()],
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        if cal is not None and epoch % 4 == 0:
            p, _ = predict(net, d, cal, personal)
            score = (
                -p.gather(1, d["action13"][cal, None].long())
                .double()
                .log()
                .mean()
                .item()
            )
            assert np.isfinite(score)
            curve.append((epoch, score))
            if len(curve) == 1 or score < best:
                best = score
                best_p = p
            print(epoch, score, flush=True)
    return net, curve, best_p if curve else None


def calibration(base, raw, y):
    # The derivative of the convex NLL is monotone, including both endpoints.
    a = base.gather(1, y[:, None]).double()
    diff = raw.gather(1, y[:, None]).double() - a

    def derivative(w):
        return -(diff / (a + w * diff)).mean().item()

    if derivative(0) >= 0:
        return 0.0
    if derivative(1) <= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if derivative(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def train(a):
    d, (first, cal, dev), match, event = load(a)
    tensor = lambda x: torch.as_tensor(x, device=a.device)
    valid, tune = tensor(dev), tensor(cal)
    expected = {"main": 64975, "lag": 64966}[a.view]
    assert len(dev) == expected and len(np.unique(match[dev])) == 57
    base, oracle = predict(None, d, valid, False)
    ref = (
        a.runs
        / "team_match_position/study"
        / f"match_{a.view}_{a.seed}_C"
        / "validation.npz"
    )
    with np.load(ref) as f:
        np.testing.assert_array_equal(event[dev], f["event"])
        np.testing.assert_allclose(base.cpu(), f["action_event"], rtol=0, atol=2e-6)
    base_cal, _ = predict(None, d, tune, False)
    dest = a.out / f"{a.view}_{a.seed}"
    dest.mkdir()
    previous = d["marker"][valid, -2:]
    slot = d["slot"][valid]
    which = torch.where(
        slot == previous[:, 0], 0, torch.where(slot == previous[:, 1], 1, 2)
    )
    categories = torch.where(d["ab"][valid], which, -1)
    np.savez(
        dest / "reference.npz",
        match=match[dev],
        event=event[dev],
        action=d["action13"][valid].cpu(),
        category=categories.cpu(),
        known_actor=oracle.cpu(),
    )
    for arm in ("role", "personal"):
        personal = arm == "personal"
        net = FragmentHead().to(a.device)
        zero, _ = predict(net, d, valid, personal)
        torch.testing.assert_close(zero, base, rtol=0, atol=2e-6)
        _, curve, selected = fit(d, match, first, tune, personal, a.seed, 120)
        epoch = min(curve, key=lambda x: x[1])[0]
        weight = calibration(base_cal, selected, d["action13"][tune].long())
        net, _, _ = fit(d, match, np.r_[first, cal], None, personal, a.seed, epoch)
        raw, known = predict(net, d, valid, personal)
        path = dest / arm
        path.mkdir()
        torch.save(net.state_dict(), path / "head.pt")
        np.savez(
            path / "validation.npz",
            match=match[dev],
            event=event[dev],
            action=d["action13"][valid].cpu(),
            raw=raw.cpu(),
            predicted=torch.lerp(base, raw, weight).cpu(),
            known_actor=torch.lerp(oracle, known, weight).cpu(),
        )
        (path / "selection.json").write_text(
            json.dumps(dict(epoch=epoch, weight=weight, curve=curve))
        )
        print(arm, epoch, weight, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("out", "runs"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--view", choices=["main", "lag"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    train(p.parse_args())
