"""Train two independent heads for a matched position-information experiment."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from build import ACTION13_NAMES
from train import SequenceEncoder, deterministic, rotate_orders, lr_at
from train_events import action_profiles, swap_slots
from score_direction import event_branches


def candidate_features(x, role, arm, perm=None):
    n, m = x[..., 36:37], x[..., 37:38]
    raw = x[..., 27:36]
    if perm is not None:
        raw = raw[torch.arange(len(x), device=x.device)[:, None], perm]
    personal = raw * n / (n + 10)
    return torch.cat(
        (
            role,
            x[..., :9],
            x[..., 9:18] * (arm in "BCD"),
            x[..., 18:27] * (arm in "CD"),
            personal * (arm == "D"),
            torch.log1p(n),
            torch.log1p(m),
        ),
        -1,
    )


class Head(SequenceEncoder):
    def __init__(self, action):
        super().__init__()
        self.state = nn.Linear(64 + 46, 64)
        self.dropout = nn.Dropout(0.1)
        self.out = nn.Linear(64, 13 if action else 9)
        if action:
            self.area = nn.Embedding(9, 64)
            self.profile = nn.Linear(13, 64, bias=False)

    def hidden(self, d, i, x):
        h = self.encode_context(d, i)
        if x.ndim == 3:
            h = h[:, None].expand(-1, x.shape[1], -1)
        return self.state(torch.cat((h, x), -1))

    def decode(self, h):
        return self.out(self.dropout(F.gelu(h)))


def train(a):
    deterministic(a.seed)
    device = torch.device(a.device)

    def tensor(x):
        return torch.as_tensor(x, device=device)

    with np.load(a.data) as f, np.load(a.features / "keys.npz") as keys:
        np.testing.assert_array_equal(f["action13_names"], ACTION13_NAMES)
        match, event, val, slot, zone, y, player, group = (
            f[k]
            for k in (
                "match",
                "event",
                "val",
                "slot",
                "zone",
                "action13",
                "player",
                "group",
            )
        )
        for k in ("match", "event", "player"):
            np.testing.assert_array_equal(f[k], keys[k])
        d = {k: tensor(f[k]) for k in ("token", "wzone", "age", "context")}
    raw = tensor(np.load(a.features / (a.window + ".npy")))
    roles = F.one_hot(tensor(group).long(), 8).float()
    tr = np.flatnonzero(~val & (slot >= 0))
    va = np.flatnonzero(val & (slot >= 0))
    vi = tensor(va)
    s, z, y_t = [tensor(v).long() for v in (slot, zone, y)]
    run = a.runs / "direction/player" / f"{a.view}_{a.seed}" / "111"
    with np.load(run / "validation.npz") as f:
        for k, v in [("player", player), ("match", match), ("event", event)]:
            np.testing.assert_array_equal(v[va], f[k])
        q = tensor(f["joint"])
    _, profile, _, lookup, key = action_profiles(
        pd.read_parquet(a.matches), match, val, slot, zone, y, player, group
    )
    table = torch.tensor(lookup)
    key_cpu = torch.tensor(key[va]).long()
    frozen = tensor(
        event_branches(
            a.runs,
            a.view,
            a.seed,
            ({k: v[vi].cpu() for k, v in d.items()}, table, key_cpu),
        )
    )
    with np.load(run / "events.npz") as f:
        np.testing.assert_array_equal(event[va], f["event"])
        # Chunk to bound temporary memory.
        replay = torch.cat(
            [
                (q[j][..., None] * frozen[j]).sum((1, 2))
                for j in torch.arange(len(va), device=device).split(256)
            ]
        )
        np.testing.assert_allclose(
            replay.cpu().numpy(), f["predicted"], atol=2e-6, rtol=0
        )
    prof = tensor(profile)
    table = table.to(device)
    keys = key_cpu.to(device)
    counts = raw[vi, :, 36:].cpu().numpy()
    eligible = (counts > 0).all(2) & (group[va] != 7) & (player[va] != 0)
    perm = tensor(swap_slots(np.where(eligible, player[va], 0), group[va]))
    # swap_slots rotates only occupied eligible slots.
    exchange = (perm != torch.arange(11, device=device)).any(1).cpu().numpy()
    orders = tensor(tr[rotate_orders(match[tr], a.seed, a.epochs, 128)])
    cfg = dict(lr=0.0027, milestones=[96, 108], factor=0.3)
    a.out.mkdir(parents=True, exist_ok=False)
    output = dict(
        match=match[va],
        event=event[va],
        action=y[va],
        slot=slot[va],
        zone=zone[va],
        player=player[va],
        counts=counts.astype(np.int32),
        exchangeable=exchange,
    )
    for task in ("region", "action"):
        action = task == "action"
        deterministic(a.seed)
        model = Head(action).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0027, weight_decay=0.0001)

        @torch.no_grad()
        def forecast(j, swap=False):
            i = vi[j]
            x = candidate_features(raw[i], roles[i], a.arm, perm[j] if swap else None)
            h = model.hidden(d, i, x)
            b = torch.arange(len(i), device=device)
            if action:
                branch = model.decode(
                    h[:, :, None] + model.area.weight + model.profile(table[keys[j]])
                ).softmax(-1)
                return {
                    "event": (q[j][..., None] * branch).sum((1, 2)),
                    "conditional": branch[b, s[i], z[i]],
                }
            p = model.decode(h).softmax(-1)
            joint = q[j].sum(2, keepdim=True) * p
            return {
                "region": p,
                "conditional": p[b, s[i]],
                "joint_true": joint[b, s[i], z[i]],
                "event": (joint[..., None] * frozen[j]).sum((1, 2)),
            }

        best = float("inf")
        curve = []
        for epoch, order in enumerate(orders, 1):
            model.train()
            opt.param_groups[0]["lr"] = lr_at(cfg, epoch)
            for i in order.split(256):
                x = candidate_features(raw[i, s[i]], roles[i, s[i]], a.arm)
                h = model.hidden(d, i, x)
                if action:
                    h = h + model.area(z[i]) + model.profile(prof[i])
                loss = F.cross_entropy(model.decode(h), y_t[i] if action else z[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
            if epoch % 4 == 0:
                model.eval()
                nll = 0.0
                with torch.no_grad():
                    for j in torch.arange(len(va), device=device).split(512):
                        i = vi[j]
                        if action:
                            p = forecast(j)["event"]
                        else:
                            x = candidate_features(raw[i, s[i]], roles[i, s[i]], a.arm)
                            p = model.decode(model.hidden(d, i, x)).softmax(-1)
                        target = y_t[i] if action else z[i]
                        nll -= p.gather(1, target[:, None]).double().log().sum().item()
                nll /= len(va)
                assert np.isfinite(nll)
                curve.append([epoch, nll])
                if nll < best:
                    best = nll
                    torch.save(model.state_dict(), a.out / (task + ".pt"))
                print(task, epoch, nll, flush=True)
        (a.out / (task + "_curve.json")).write_text(json.dumps(curve))
        model.load_state_dict(
            torch.load(a.out / (task + ".pt"), weights_only=True, map_location=device)
        )
        model.eval()
        for swap in [False, True] if a.arm == "D" else [False]:
            parts = {}
            for j in torch.arange(len(va), device=device).split(512):
                for k, v in forecast(j, swap).items():
                    assert torch.isfinite(v).all()
                    if k != "joint_true":
                        torch.testing.assert_close(
                            v.sum(-1), torch.ones_like(v[..., 0]), atol=2e-6, rtol=0
                        )
                    parts.setdefault(k, []).append(v.cpu().numpy())
            for k, v in parts.items():
                output[task + "_" + k + ("_swap" if swap else "")] = np.concatenate(v)
    np.savez(a.out / "validation.npz", **output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "features", "runs", "matches", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--view", choices=("main", "lag"), required=True)
    p.add_argument("--window", choices=("match", "recent"), required=True)
    p.add_argument("--arm", choices=list("ABCD"), required=True)
    p.add_argument("--epochs", type=int, default=120)
    a = p.parse_args()
    assert a.epochs >= 4 and a.epochs % 4 == 0
    train(a)
