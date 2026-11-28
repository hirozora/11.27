"""Paired next-event models conditioned on delivery of the last pass record."""

import argparse
import json
from pathlib import Path

from train_events import EventModel, action_profiles, predict, deterministic, rotate_orders, lr_at
from build import VOCAB
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def pass_tokens(original, code, size):
    tokens = original.clone()
    enabled = code > 0
    tokens[enabled, -1] = (size - 1 + code[enabled]).to(tokens.dtype)
    return tokens


def main():
    ap = argparse.ArgumentParser()
    for arg in ("data", "history", "participants", "matches", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    deterministic(a.seed)

    def tensor(x):
        return torch.as_tensor(x, device=a.device)

    with np.load(a.data) as f, np.load(a.history) as h:
        match, event, val, slot, zone, y, player, group = (
            f[k] for k in ("match", "event", "val", "slot", "zone", "action13", "player", "group")
        )
        np.testing.assert_array_equal(h["event"], event)
        np.testing.assert_array_equal(h["match"], match)
        delivered, previous = h["delivered"], h["previous"]
        d = {k: tensor(f[k]) for k in ("token", "wzone", "context", "age")}
    valid = val & (slot >= 0)
    tr = np.flatnonzero(~val & (slot >= 0) & (delivered > 0))
    va = np.flatnonzero(valid & (delivered > 0))
    with np.load(a.participants) as f:
        np.testing.assert_array_equal(f["event"], event[valid])
        np.testing.assert_array_equal(f["match"], match[valid])
        np.testing.assert_array_equal(f["player"], player[valid])
        joint = tensor(f["joint"][delivered[valid] > 0])
    _, prof, _, lookup, key = action_profiles(
        pd.read_parquet(a.matches), match, val, slot, zone, y, player, group
    )
    keys = {"personal": tensor(key[va]).long()}
    lookup = {"personal": tensor(lookup)}
    prof = tensor(prof)
    target = tensor(y).long()
    area = tensor(zone).long()
    vi = tensor(va)
    rows = torch.arange(len(va), device=a.device)
    orders = tensor(tr[rotate_orders(match[tr], a.seed, 120, 128)])
    cfg = dict(lr=0.0027, milestones=[96, 108], factor=0.3)
    original = d["token"]
    for name in ("masked", "open"):
        dest = a.out / name
        dest.mkdir()
        deterministic(a.seed)
        model = EventModel(13).to(a.device)
        old = model.event.weight.detach()
        size = len(old)
        model.event = nn.Embedding(size + 4, old.shape[1], padding_idx=0, device=a.device)
        with torch.no_grad():
            model.event.weight[:size].copy_(old)
            model.event.weight[size:].copy_(old[1 + VOCAB["sub_event_name"].index("Simple pass")])
        code = delivered if name == "open" else np.zeros_like(delivered)
        d["token"] = pass_tokens(original, tensor(code), size)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0001)
        best = float("inf")
        curve = []
        for epoch, order in enumerate(orders, 1):
            model.train()
            opt.param_groups[0]["lr"] = lr_at(cfg, epoch)
            for i in order.split(256):
                logits = model.context_logits(d, i) + model.area(area[i]) + model.profile(prof[i])
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(logits, target[i]).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
            if epoch % 4 == 0:
                p = predict(model, "personal", d, vi, joint, lookup, keys, None)["predicted"]
                nll = -p[rows, target[vi]].log().double().mean().item()
                assert np.isfinite(nll)
                curve.append([epoch, nll])
                if nll < best:
                    best = nll
                    torch.save(model.state_dict(), dest / "best.pt")
                    np.savez(
                        dest / "validation.npz",
                        match=match[va],
                        event=event[va],
                        previous=previous[va],
                        direction=code[va],
                        action13=y[va],
                        predicted=p.cpu().numpy(),
                    )
        (dest / "curve.json").write_text(json.dumps(curve) + "\n")
        print(name, best, flush=True)


if __name__ == "__main__":
    main()
