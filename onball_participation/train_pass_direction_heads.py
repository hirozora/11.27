"""Fit paired four-way residual heads on chronologically out-of-sample Seq2Event branches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from build import VOCAB, target_action13
from evaluate_events import PASS
from seq2event_fragments import load, train_head
from train import deterministic, lr_at, rotate_orders
from train_fragments import FragmentHead, calibration
from train_residual_actions import SCHEDULE
from train_seq2event_transfer import save_json


def profiles(pid, group, zone, bin_id, size):
    pc = np.zeros((size, 9, 10), np.int64)
    gc = np.zeros((8, 9, 10), np.int64)
    np.add.at(pc, (pid, zone, bin_id), 1)
    np.add.at(gc, (group, zone, bin_id), 1)
    pool = gc.sum(0) + 1
    pool = pool / pool.sum(-1, keepdims=True)
    roles = (gc + 50 * pool) / (gc.sum(-1, keepdims=True) + 50)
    roles[7] = pool
    person = (pc[:, None] + 50 * roles) / (pc.sum(-1, keepdims=True)[:, None] + 50)
    return roles.astype("f"), person.astype("f")


def context(d, extra):
    suffix = d["suffix"].long()
    valid = suffix > 0
    ix = (suffix - 1).clamp_min(0)
    token = d["token"].long().gather(1, ix)
    zone = d["wzone"].long().gather(1, ix)
    age = torch.log1p(d["seconds"].gather(1, ix).clamp(max=3600)) / 8
    step = torch.cat(
        (
            F.one_hot(token, 1 + 2 * len(VOCAB["sub_event_name"])),
            F.one_hot(zone, 10),
            age[..., None],
            valid[..., None],
        ),
        -1,
    )
    return torch.cat(((step * valid[..., None]).flatten(1), extra), 1)


def build_banks(a, d, splits):
    device = d["joint"].device
    with np.load(a.data) as f:
        match, event, slot, group, zone, players, label, val, ctx = (
            f[k]
            for k in (
                "match",
                "event",
                "slot",
                "group",
                "zone",
                "player",
                "action13",
                "val",
                "context",
            )
        )
    dates = (
        pd.read_parquet(a.matches).set_index("match_id").loc[match, "date"].to_numpy()
    )
    ids = np.unique(players)
    hist = pd.read_parquet(
        a.model_root / "actions.parquet",
        columns=[
            "match_id",
            "event_id",
            "player_id",
            "action",
            "x",
            "y",
            "end_x",
            "end_y",
        ],
    ).set_index(["match_id", "event_id"], verify_integrity=True)
    role, person, block_ids = [], [], []
    src = d["rows"].cpu().numpy()
    for fold, (n, ix) in enumerate(zip((88, 199, 266), splits)):
        cut = dates[src[ix]].min()
        before = (dates < cut) & ~val
        assert len(np.unique(match[before])) == n
        rows = np.flatnonzero(before & (slot >= 0) & np.isin(label, PASS))
        p = players[rows, slot[rows]]
        h = hist.loc[
            pd.MultiIndex.from_arrays((match[rows], event[rows]))
        ].reset_index()
        np.testing.assert_array_equal(h.player_id, p)
        np.testing.assert_array_equal(target_action13(h, h), label[rows])
        delta = (
            h[["end_x", "end_y"]].to_numpy(float) - h[["x", "y"]].to_numpy(float)
        ) * [1.05, 0.68]
        length = np.linalg.norm(delta, axis=1)
        direction = np.searchsorted(PASS, label[rows])
        bins = np.where(
            direction == 3,
            9,
            3 * direction + np.searchsorted([10.0, 20.0], length, side="right"),
        )
        g, individual = profiles(
            np.searchsorted(ids, p), group[rows, slot[rows]], zone[rows], bins, len(ids)
        )
        role.append(g)
        person.append(individual)
        block_ids.extend([fold] * len(ix))
    tensor = lambda x: torch.as_tensor(x, device=device)
    d["ctx"] = context(d, tensor(ctx[src]).float())
    d["role_hist"], d["person_hist"] = tensor(np.stack(role)), tensor(np.stack(person))
    d["pid"], d["fold"] = tensor(np.searchsorted(ids, players[src])), tensor(block_ids)


class DirectionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.context = nn.Linear(width, 32)
        self.group = nn.Embedding(8, 32)
        self.zone = nn.Embedding(9, 32)
        self.hist = nn.Linear(10, 32, bias=False)
        self.out = nn.Linear(32, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, d, i, personal, observed):
        h = self.context(d["ctx"][i])
        fold = d["fold"][i]
        group = d["group"][i].long()
        pid = d["pid"][i]
        if observed:
            b = torch.arange(len(i), device=i.device)
            slot = d["slot"][i].long()
            z = d["zone"][i].long()
            group = group[b, slot]
            pid = pid[b, slot]
            base = d["base4"][i, slot, z]
        else:
            z = torch.arange(9, device=i.device)
            h = h[:, None, None]
            group = group[:, :, None]
            pid = pid[:, :, None]
            fold = fold[:, None, None]
            base = d["base4"][i]
        hist = (
            d["person_hist"][fold, pid, group, z]
            if personal
            else d["role_hist"][fold, group, z]
        )
        return base + self.out(
            F.gelu(h + self.group(group) + self.zone(z) + self.hist(hist))
        )


@torch.no_grad()
def freeze_mass(d, ix, shared, temperature, weight):
    shared.eval()
    for i in ix.split(256):
        b = (d["logits"][i] / temperature).softmax(-1)
        c = (shared(d, i, False, shared=True) / temperature).softmax(-1)
        branch = torch.lerp(b, c, weight)
        q = d["joint"][i]
        d["reference"][i] = (q[..., None] * branch).sum((1, 2))
        d["weighted_pass"][i] = q * branch[..., PASS].sum(-1)
        cond = branch[..., PASS] / branch[..., PASS].sum(-1, keepdim=True)
        torch.testing.assert_close(
            cond, (d["base4"][i] / temperature).softmax(-1), atol=2e-6, rtol=0
        )


@torch.no_grad()
def predict(net, d, ix, personal, temp, *, score_observed=False):
    output = []
    oracle = []
    for i in ix.split(512):
        r = (net(d, i, personal, False) / temp).softmax(-1)
        p = d["reference"][i].clone()
        p[:, PASS] = (d["weighted_pass"][i, ..., None] * r).sum((1, 2))
        output.append(p)
        if score_observed:
            oracle.append(
                r[
                    torch.arange(len(i), device=i.device),
                    d["slot"][i].long(),
                    d["zone"][i].long(),
                ]
            )
    return torch.cat(output), torch.cat(oracle) if score_observed else None


def fit(d, match, rows, valid, personal, seed, epochs, temp):
    deterministic(seed)
    net = DirectionHead(d["ctx"].shape[1]).to(d["ctx"].device)
    opt = torch.optim.AdamW(net.parameters(), lr=SCHEDULE["lr"], weight_decay=1e-4)
    y = d["direction"]
    rows = rows[y[rows].cpu().numpy() >= 0]
    orders = rotate_orders(match[rows], seed, 120, 128)
    curve = []
    best = None
    best_score = float("inf")
    if valid is not None:
        pv = valid[y[valid] >= 0]
        other = valid[y[valid] < 0]
        labels = d["action13"].long()
        constant = -d["reference"][other, labels[other]].double().log().sum()
    for epoch, order in enumerate(orders[:epochs], 1):
        net.train()
        opt.param_groups[0]["lr"] = lr_at(SCHEDULE, epoch)
        for i in torch.as_tensor(rows[order], device=y.device).split(256):
            loss = F.cross_entropy(net(d, i, personal, True), y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        if valid is not None and epoch % 4 == 0:
            net.eval()
            p, _ = predict(net, d, pv, personal, temp)
            score = float(
                (constant - p.gather(1, labels[pv, None]).double().log().sum())
                / len(valid)
            )
            assert np.isfinite(score)
            curve.append((epoch, score))
            if score < best_score:
                best_score = score
                best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if best is not None:
        net.load_state_dict(best)
    return net, curve


def run(a, arms=("role", "personal")):
    a.data = a.runs / f"{a.view}.npz"
    a.matches = a.model_root / "model/matches.parquet"
    folder = a.transfer / f"{a.view}_{a.seed}"
    dest = a.out / f"{a.view}_{a.seed}"
    dest.mkdir()
    selection = json.loads((folder / "calibration.json").read_text())["shared"]
    temp, weight = selection["temperature"], selection["weight"]
    upstream = argparse.Namespace(**vars(a))
    upstream.out = a.transfer
    d, splits, match = load(upstream)
    first, cal, dev = splits
    device = a.device
    vc, vd = [torch.as_tensor(ix, device=device) for ix in (cal, dev)]
    build_banks(a, d, splits)
    d["base4"] = d["logits"][..., PASS].contiguous()
    d["direction"] = torch.full_like(d["action13"], -1, dtype=torch.long)
    for k, code in enumerate(PASS):
        d["direction"][d["action13"] == code] = k
    d["reference"] = torch.zeros((len(match), 13), device=device)
    d["weighted_pass"] = torch.zeros_like(d["joint"])
    replay, _ = train_head(d, match, first, None, "shared", a.seed, selection["epoch"])
    freeze_mass(d, vc, replay, temp, weight)
    shared = FragmentHead(transfer=True).to(device)
    shared.load_state_dict(
        torch.load(folder / "shared.pt", map_location=device, weights_only=True)
    )
    freeze_mass(d, vd, shared, temp, weight)
    with np.load(folder / "shared_development.npz") as f:
        for k, x in [
            ("match", match[dev]),
            ("event", d["event"][vd].cpu()),
            ("action", d["action13"][vd].cpu()),
        ]:
            np.testing.assert_array_equal(x, f[k])
        np.testing.assert_allclose(
            d["reference"][vd].cpu(), f["predicted"], atol=2e-6, rtol=0
        )
    zero = DirectionHead(d["ctx"].shape[1]).to(device)
    base, oracle = predict(zero, d, vd, False, temp, score_observed=True)
    torch.testing.assert_close(base, d["reference"][vd], atol=2e-6, rtol=0)

    def archive(name, raw, final, conditional):
        for p in (raw, final):
            torch.testing.assert_close(
                p[:, PASS].sum(-1), base[:, PASS].sum(-1), atol=2e-6, rtol=0
            )
            torch.testing.assert_close(p[:, 1:10], base[:, 1:10], atol=2e-6, rtol=0)
        np.savez(
            dest / f"{name}.npz",
            match=match[dev],
            event=d["event"][vd].cpu(),
            action=d["action13"][vd].cpu(),
            raw=raw.cpu(),
            predicted=final.cpu(),
            oracle=conditional.cpu(),
        )

    archive("shared", d["reference"][vd], d["reference"][vd], oracle)
    print("verified archived shared probabilities", flush=True)
    for arm in arms:
        person = arm == "personal"
        net, curve = fit(d, match, first, vc, person, a.seed, 120, temp)
        epoch = min(curve, key=lambda x: x[1])[0]
        p, _ = predict(net, d, vc, person, temp)
        alpha = calibration(d["reference"][vc], p, d["action13"][vc].long())
        final, _ = fit(d, match, np.r_[first, cal], None, person, a.seed, epoch, temp)
        raw, cond = predict(final, d, vd, person, temp, score_observed=True)
        archive(
            arm,
            raw,
            torch.lerp(d["reference"][vd], raw, alpha),
            torch.lerp(oracle, cond, alpha),
        )
        torch.save(final.state_dict(), dest / f"{arm}.pt")
        save_json(
            dest / f"{arm}.json",
            dict(epoch=epoch, weight=alpha, curve=curve, temperature=temp),
        )
        print(arm, epoch, alpha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "transfer", "model-root", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--view", choices=["main", "lag"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    run(parser.parse_args())
