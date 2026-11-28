"""Fit the paired role/individual history corrections on frozen date-forward predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import VOCAB
from train import deterministic, rotate_orders, lr_at
from train_events import swap_slots
from train_residual_actions import SCHEDULE, mix


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.event = nn.Embedding(1 + 2 * len(VOCAB["sub_event_name"]), 8, padding_idx=0)
        self.area = nn.Embedding(10, 4)
        self.record = nn.Sequential(nn.Linear(13, 16), nn.GELU())
        self.head = nn.Sequential(nn.Linear(16 + 13 + 9 + 1, 32), nn.GELU(), nn.Linear(32, 13))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("zones", torch.eye(9))

    def forward(self, d, i, personal, exchange=False):
        token, marker, group = (d[k][i].long() for k in ("token", "marker", "group"))
        known = (marker >= 0) & (token != 0)
        source_role = group.gather(1, marker.clamp_min(0))
        slot = torch.arange(11, device=i.device)[None, :, None]
        own = (marker[:, None] == slot) & known[:, None]
        count = own.sum(2)
        use = own if personal else (known[:, None] & (source_role[:, None] == group[:, :, None]))
        records = self.record(
            torch.cat(
                (self.event(token), self.area(d["wzone"][i].long()), d["age"][i, :, None].float()),
                -1,
            )
        )
        summary = torch.bmm(use.float(), records) / use.sum(2, keepdim=True).clamp_min(1)
        if exchange:
            summary = summary[torch.arange(len(i), device=i.device)[:, None], d["perm"][i]]
        base = d["logits"][i]
        evidence = torch.cat((summary, torch.log1p(count.float()).unsqueeze(-1)), -1)
        inp = torch.cat(
            (
                evidence[:, :, None].expand(-1, -1, 9, -1),
                base - base.mean(-1, keepdim=True),
                self.zones.expand(len(i), 11, -1, -1),
            ),
            -1,
        )
        active = (group != 7) & d["active"][i] & (count > 0)
        return base + self.head(inp) * active[:, :, None, None]


def load_data(a):
    def tensor(x):
        return torch.as_tensor(x, device=a.device)

    blocks = []
    for prefix in (88, 199, 266):
        path = a.out / str(prefix)
        with np.load(path / "inputs.npz") as f:
            blocks.append({k: f[k] for k in f.files})
    rows = np.concatenate([b["rows"] for b in blocks])
    assert len(np.unique(rows)) == len(rows)
    with np.load(a.runs / f"{a.view}.npz") as f, np.load(
        a.runs / "direction/inputs" / f"{a.view}.npz"
    ) as h:
        event, match = f["event"][rows], f["match"][rows]
        players = f["player"][rows]
        np.testing.assert_array_equal(event, np.concatenate([b["event"] for b in blocks]))
        np.testing.assert_array_equal(players, np.concatenate([b["player"] for b in blocks]))
        np.testing.assert_array_equal(event, h["event"][rows])
        d = {k: tensor(f[k][rows]) for k in ("token", "wzone", "age", "slot", "zone", "action13")}
        marker = h["marker"][rows]
    group = np.concatenate([b["group"] for b in blocks])
    has_record = np.stack([(marker == j).any(1) for j in range(11)], 1)
    perm = swap_slots(np.where((group != 7) & has_record, players, 0), group)
    d.update(
        group=tensor(group),
        active=tensor(players != 0),
        perm=tensor(perm),
        marker=tensor(marker),
        joint=tensor(np.concatenate([b["joint"] for b in blocks])),
    )
    # Write each block directly into its GPU slice.
    d["logits"] = torch.empty((len(rows), 11, 9, 13), device=a.device)
    splits = []
    start = 0
    for prefix, b in zip((88, 199, 266), blocks):
        end = start + len(b["rows"])
        d["logits"][start:end].copy_(
            torch.from_numpy(np.load(a.out / str(prefix) / "logits.npy", mmap_mode="c"))
        )
        splits.append(np.arange(start, end))
        start = end
    return d, splits, match, event


@torch.no_grad()
def forecast(net, d, rows, personal, *, swap=False, oracle=False):
    probabilities, known = [], []
    for i in rows.split(512):
        logits = net(d, i, personal, swap)
        q = d["joint"][i]
        probabilities.append(mix(logits, q))
        if oracle:
            b = torch.arange(len(i), device=i.device)
            actor = d["slot"][i].long()
            weights = q[b, actor]
            known.append(
                (weights[:, :, None] * logits[b, actor].softmax(-1)).sum(1)
                / weights.sum(1, keepdim=True)
            )
    return torch.cat(probabilities), torch.cat(known) if oracle else None


def fit(d, match, rows, tune, arm, seed, epochs):
    deterministic(seed)
    device = d["logits"].device
    net = Correction().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=SCHEDULE["lr"], weight_decay=0.0001)
    orders = rotate_orders(match[rows], seed, 120, 128)[:epochs]
    personal = arm.startswith("P")
    curve = []
    for epoch, order in enumerate(orders, 1):
        opt.param_groups[0]["lr"] = lr_at(SCHEDULE, epoch)
        for i in torch.as_tensor(rows[order], device=device).split(256):
            logits = net(d, i, personal)
            b = torch.arange(len(i), device=device)
            y = d["action13"][i].long()
            loss = F.cross_entropy(logits[b, d["slot"][i].long(), d["zone"][i].long()], y)
            if arm.endswith("2"):
                marginal = mix(logits, d["joint"][i])
                loss = (loss - marginal[b, y].log().mean()) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        if tune is not None and epoch % 4 == 0:
            prob, _ = forecast(net, d, tune, personal)
            nll = -prob.gather(1, d["action13"][tune, None].long()).double().log().mean().item()
            assert np.isfinite(nll)
            curve.append((epoch, nll))
            print(arm, epoch, nll, flush=True)
    return net, curve


def train(a):
    d, (first, cal, dev), match, event = load_data(a)
    valid = torch.as_tensor(dev, device=a.device)
    tune = torch.as_tensor(cal, device=a.device)
    reference = (
        a.runs / "team_match_position/study" / f"match_{a.view}_{a.seed}_C" / "validation.npz"
    )
    with np.load(reference) as f:
        np.testing.assert_array_equal(event[dev], f["event"])
        original = f["action_event"]
    for personal in (False, True):
        prob, _ = forecast(Correction().to(a.device), d, valid, personal)
        np.testing.assert_allclose(prob.cpu().numpy(), original, atol=2e-6, rtol=0)
    for arm in ("R1", "R2", "P1", "P2"):
        path = a.out / arm
        path.mkdir()
        _, curve = fit(d, match, first, tune, arm, a.seed, 120)
        epoch = min(curve, key=lambda v: v[1])[0]
        net, _ = fit(d, match, np.r_[first, cal], None, arm, a.seed, epoch)
        p, known = forecast(net, d, valid, arm.startswith("P"), oracle=True)
        extra = {}
        if arm == "P2":
            swapped, _ = forecast(net, d, valid, True, swap=True)
            extra["swap"] = swapped.cpu().numpy()
        np.savez(
            path / "validation.npz",
            event=event[dev],
            match=match[dev],
            action=d["action13"][valid].cpu().numpy(),
            predicted=p.cpu().numpy(),
            known_actor=known.cpu().numpy(),
            exchangeable=(d["perm"][valid] != torch.arange(11, device=a.device))
            .any(1)
            .cpu()
            .numpy(),
            **extra,
        )
        torch.save(net.state_dict(), path / "head.pt")
        (path / "selection.json").write_text(json.dumps(dict(epoch=epoch, curve=curve)))
        print("finished", arm, epoch, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--view", choices=("main", "lag"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    train(p.parse_args())
