"""Train one matched player-representation arm (flags are marker, direction, auxiliary gradient)."""

import argparse
import json
from pathlib import Path

from train import SequenceEncoder, deterministic, rotate_orders, lr_at
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MarkedActor(SequenceEncoder):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(18, 32, batch_first=True)
        self.state = nn.Sequential(nn.Linear(64 + 32 + 22 + 8, 64), nn.GELU(), nn.Dropout(0.1))
        self.actor = nn.Linear(64, 1)
        self.area = nn.Linear(64, 9)
        self.action = nn.Linear(64, 13)

    def forward(self, d, i, marked, directions):
        token = d["token"][i].long()
        n = len(i)
        # Move left padding behind the real steps. Select the last real GRU output.
        length = (token != 0).sum(1)
        idx = (torch.arange(32, device=i.device)[None] + 32 - length[:, None]).clamp(max=31)
        b = torch.arange(n, device=i.device)
        x = torch.cat(
            [self.event(token), self.zone(d["wzone"][i].long()), d["age"][i, :, None].float()], -1
        )
        dr = d["strict"][i] if directions else torch.zeros_like(token)
        codes = (dr[:, :, None] == torch.arange(1, 5, device=i.device)).float()
        seq = torch.cat([x, codes], -1)[b[:, None], idx]
        count = 11 if marked else 1
        if marked:
            marker = (
                d["marker"][i][b[:, None], idx][:, None, :]
                == torch.arange(11, device=i.device)[None, :, None]
            )
        else:
            marker = torch.zeros(n, 1, 32, dtype=torch.bool, device=i.device)
        seq = torch.cat([seq[:, None].expand(-1, count, -1, -1), marker[:, :, :, None].float()], -1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out, _ = self.gru(seq.reshape(n * count, 32, 18))
        memory = out.reshape(n, count, 32, 32)[b, :, (length - 1).clamp(min=0)].float()
        memory = memory * (length > 0)[:, None, None]
        c = self.encode_context(d, i)
        h = self.state(
            torch.cat(
                [
                    c[:, None].expand(-1, 11, -1),
                    memory.expand(-1, 11, -1),
                    d["hist"][i].float(),
                    d["role"][i],
                ],
                -1,
            )
        )
        return self.actor(h).squeeze(-1).masked_fill(~d["mask"][i], -torch.inf), h


def main():
    p = argparse.ArgumentParser()
    for arg in ("data", "history", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--arm", choices=[f"{i:03b}" for i in range(8)], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    deterministic(a.seed)
    marked, directions, aux = map(int, a.arm)

    def tensor(x):
        return torch.as_tensor(x, device=a.device)

    with np.load(a.data) as f, np.load(a.history) as past:
        match, event, val, slot, player = (
            f[k] for k in ("match", "event", "val", "slot", "player")
        )
        for k in ("match", "event"):
            np.testing.assert_array_equal(f[k], past[k])
        d = {k: tensor(f[k]) for k in ("token", "wzone", "age", "context", "hist")}
        d.update(
            role=F.one_hot(tensor(f["group"]).long(), 8).float(),
            mask=tensor(player != 0),
            marker=tensor(past["marker"]),
            strict=tensor(past["strict"]),
        )
        z = tensor(f["zone"]).long()
        y = tensor(f["action13"]).long()
    tr = np.flatnonzero((slot >= 0) & ~val)
    va = np.flatnonzero((slot >= 0) & val)
    orders = tensor(tr[rotate_orders(match[tr], a.seed, 120, 128)])
    vi = tensor(va)
    truth = tensor(slot).long()
    model = MarkedActor().to(a.device)
    backbone = [
        v for name, v in model.named_parameters() if not name.startswith(("area.", "action."))
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=0.0027, weight_decay=0.0001)
    cfg = dict(lr=0.0027, milestones=[96, 108], factor=0.3)
    a.out.mkdir(parents=True, exist_ok=False)
    curve = []
    best = float("inf")
    for epoch, order in enumerate(orders, 1):
        model.train()
        opt.param_groups[0]["lr"] = lr_at(cfg, epoch)
        for i in order.split(256):
            score, h = model(d, i, marked, directions)
            chosen = h[torch.arange(len(i), device=a.device), truth[i]]
            loss = (
                F.cross_entropy(score, truth[i])
                + F.cross_entropy(model.area(chosen), z[i])
                + F.cross_entropy(model.action(chosen if aux else chosen.detach()), y[i])
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for group in (backbone, model.area.parameters(), model.action.parameters()):
                nn.utils.clip_grad_norm_(group, 5)
            opt.step()
        if epoch % 4 == 0:
            model.eval()
            with torch.no_grad():
                nll = sum(
                    F.cross_entropy(
                        model(d, i, marked, directions)[0], truth[i], reduction="sum"
                    ).item()
                    for i in vi.split(256)
                ) / len(va)
            assert np.isfinite(nll)
            curve.append([epoch, nll])
            if nll < best:
                best = nll
                torch.save(model.state_dict(), a.out / "best.pt")
            (a.out / "curve.json").write_text(json.dumps(curve) + "\n")
    model.load_state_dict(torch.load(a.out / "best.pt", map_location=a.device, weights_only=True))
    joint = []
    with torch.no_grad():
        for i in vi.split(256):
            s, h = model(d, i, marked, directions)
            joint.append((s.softmax(-1)[:, :, None] * model.area(h).softmax(-1)).cpu().numpy())
    q = np.concatenate(joint)
    np.testing.assert_allclose(q.sum((1, 2)), 1, atol=2e-6)
    assert not q[player[va] == 0].any()
    np.savez(a.out / "validation.npz", match=match[va], event=event[va], player=player[va], joint=q)
    print(a.arm, a.seed, best, flush=True)


if __name__ == "__main__":
    main()
