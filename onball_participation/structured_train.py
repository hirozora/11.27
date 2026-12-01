"""Fit one prespecified 120-epoch internal experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from formal_data import Games, SEEDS
from formal_model import Upstream, latest_state, event_loss
from formal_train import evaluate, predict
from structured_model import ARMS, INPUTS, ProbabilityAnchor, Structured, losses
from train import deterministic, rotate_orders

KEYS = ("token", "area", "rank", "age", "actor", "roster", "context", "strict")


def structured_block(root, events, view, seed, device, start, end):
    prefixes = {(88, 199): [88], (199, 266): [199], (266, 323): [266],
                (88, 266): [88, 199]}[(start, end)]
    folder = root / "equal" / view
    archive = root / "runs/equal" / view / f"upstream_{seed}"
    mids = np.load(folder / "matches.npy")
    g = Games(folder, start, end, KEYS).prepare(prefixes, device)
    raw = pd.read_parquet(events, columns=["match_id", "event_id", "player_id"],
                          filters=[("match_id", "in", mids[start:end].tolist())])
    players = raw.set_index(["match_id", "event_id"]).player_id
    assert players.index.is_unique
    slot = g.data["slot"].copy()
    unique = g.data["target_id"] > 0
    keys = pd.MultiIndex.from_arrays([mids[g.match[unique]], g.data["target_id"][unique]])
    actor = players.loc[keys].to_numpy()
    slot[unique] = np.where((slot[unique] < 0) & (actor > 0), 11, slot[unique])
    g.data["label_slot"] = slot.astype(np.int64)
    y = g.data["action"] >= 0
    if start in (199, 266):
        expected = {(199, "main"): (72631, 72232, 583, 163),
                    (199, "lag"): (72631, 72232, 583, 169),
                    (266, "main"): (62114, 61803, 519, 164),
                    (266, "lag"): (62114, 61803, 519, 169)}
        assert (len(y), y.sum(), (y & (slot < 0)).sum(), (y & (slot == 11)).sum()) == expected[start, view]
    rates = np.empty((len(slot), 6), dtype=np.float32)
    for cutoff, stop in zip(prefixes, prefixes[1:] + [end]):
        clock = Upstream().to(device).eval()
        clock.load_state_dict(torch.load(archive / f"upstream{cutoff}.pt", map_location=device, weights_only=True))
        begin, finish = g.offsets[cutoff-start], g.offsets[stop-start]
        with torch.no_grad():
            for j in range(begin, finish, 256):
                rows = slice(j, min(finish, j + 256))
                d = g.batch(rows)
                state, _ = latest_state(clock.clock, d, d["actor"])
                rates[rows] = ((F.softplus(clock.rate(torch.cat((state, d["context"]), 1))) + 1e-6) / clock.scale).cpu().numpy()
    g.data["rate"] = rates
    return g


def blocks(root, events, arm, seed, device):
    if arm == "anchor":
        folder = root / "equal/main"
        archive = root / "runs/equal/main" / f"upstream_{seed}"
        return [Games(folder, start, end, KEYS, archive).prepare([start], device)
                for start, end in ((88, 199), (199, 266))]
    return [structured_block(root, events, "main", seed, device, start, end)
            for start, end in ((88, 199), (199, 266))]


def audit(net, d):
    visible = {k: d[k] for k in INPUTS}
    with torch.no_grad():
        lp, (mass, w, cond, survival, _) = net(visible)
        for v in (mass, w):
            torch.testing.assert_close(v.sum((1, 2, 3)), torch.ones_like(survival))
        assert not (w * (d["horizon"][:, None] <= w.new_tensor([0,2,5,10,20,60]))[:, :, None, None]).any()
        torch.testing.assert_close(lp.exp(), torch.einsum("bkiz,bkize->be", w, cond))
        torch.testing.assert_close(lp.exp().sum(1), torch.ones_like(survival))
        perm = torch.arange(10, -1, -1, device=lp.device)
        for k in ("roster", "profile", "role_profile", "group"):
            visible[k] = visible[k][:, perm]
        rev, details = net(visible)
        torch.testing.assert_close(rev, lp)
        torch.testing.assert_close(details[1][:, :, :11], w[:, :, perm])


def gradient_report(net, train):
    rng = np.random.default_rng(20260715)
    rows = np.flatnonzero((train.data["slot"] >= 0) & (train.data["zone"] >= 0) & (train.data["action"] >= 0))
    params = tuple(net.encoder.parameters())
    values = []
    for _ in range(64):
        d = train.batch(rng.choice(rows, 256, replace=False))
        lp, parts = net(d)
        _, event, person = losses(lp, parts, d)
        gradients = []
        for loss in (event, person):
            grads = torch.autograd.grad(loss.mean(), params, retain_graph=loss is event)
            gradients.append(torch.cat([v.flatten() for v in grads]))
        a, b = gradients
        values.append([F.cosine_similarity(a, b, dim=0).item(), a.norm().item(), b.norm().item()])
    return values


def run(a):
    dest = a.out / f"{a.arm}_{a.seed}"
    dest.mkdir(exist_ok=False)
    train, valid = blocks(a.formal, a.events, a.arm, a.seed, a.device)
    deterministic(a.seed)
    anchor = a.arm == "anchor"
    net = (ProbabilityAnchor() if anchor else Structured(a.arm)).to(a.device)
    if not anchor:
        audit(net, valid.batch(slice(0, 64)))
    rows = np.flatnonzero(train.data["action"] >= 0) if anchor else np.arange(len(train.match))
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    curve = []
    for epoch, order in enumerate(rotate_orders(train.match[rows], a.seed, 120, 128), 1):
        net.train()
        opt.param_groups[0]["lr"] = .001 * .3 ** ((epoch > 96) + (epoch > 108))
        for j in range(0, len(order), 256):
            d = train.batch(rows[order[j:j + 256]])
            lp, parts = net(d)
            loss = event_loss(lp, parts, d) if anchor else losses(lp, parts, d)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
        if epoch % 4 == 0:
            r = evaluate(net, valid)
            curve.append(dict(epoch=epoch, **r))
            (dest / "curve.json").write_text(json.dumps(curve))
            print(a.arm, a.seed, epoch, r["nll"], flush=True)
    torch.save(net.state_dict(), dest / "final.pt")
    i, lp = predict(net, valid)
    np.savez(dest / "internal.npz", logp=lp, match=valid.match[i],
             **{k: valid.data[k][i] for k in ("action", "team", "period", "sec", "target_id")})
    if not anchor:
        (dest / "gradients.json").write_text(json.dumps(gradient_report(net, train)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("formal", "events", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--arm", choices=("anchor", *ARMS), required=True)
    p.add_argument("--seed", choices=SEEDS, type=int, required=True)
    p.add_argument("--device", required=True)
    run(p.parse_args())
