"""Measure conditional tag predictability and locate parent-action errors, without training a network.

The 199 earlier matches supply player/role tag counts. Only the following 67
matches are scored. A future tag never enters the thirteen-class model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_pass_signals import PASS, PSEUDO
from build import ACTION13_NAMES
from formal_model import time_bin
from structured_model import INPUTS, Structured
from train_relations import EPOCHS, SEEDS
from train_spatial import dataset


FINE = {
    0: ("accurate", "inaccurate"),
    1: ("High pass", "Launch"),
    2: ("left_foot", "right_foot", "head_or_body"),
    6: ("unmarked", "left_marked", "right_marked"),
    7: ("left_foot", "right_foot", "head_or_body"),
    8: ("unmarked", "interception_marked"),
    9: ("unmarked", "interception_marked"),
}
SUBTYPES = {
    "Simple pass": 0,
    "High pass": 1,
    "Launch": 1,
    "Cross": 2,
    "Ground attacking duel": 6,
    "Shot": 7,
    "Clearance": 8,
    "Touch": 9,
}
CONDITIONS = (
    "normal",
    "true_actor",
    "true_zone",
    "true_actor_zone",
    "true_time_bin",
    "true_time_actor_zone",
)


def fine_label(parent, event):
    tags = {t["id"] for t in event["tags"]}
    if parent == 1:
        return FINE[parent].index(event["subEventName"])
    if parent in (8, 9):
        return int(1401 in tags)
    if parent == 6:
        hits = [i for i, tag in enumerate((503, 504), 1) if tag in tags]
        return 0 if not hits else hits[0] if len(hits) == 1 else -1
    schema = (1801, 1802) if parent == 0 else (401, 402, 403)
    hits = [i for i, tag in enumerate(schema) if tag in tags]
    return hits[0] if len(hits) == 1 else -1


def tag_profiles(raw, folder):
    mids = np.load(folder / "matches.npy")[:266]
    train, internal = set(mids[:199]), set(mids[199:266])
    assert len(train) == 199 and len(internal) == 67 and train.isdisjoint(internal)
    with np.load(folder / "bank199.npz") as bank:
        group = bank["group"]
        index = {int(pid): i for i, pid in enumerate(bank["ids"])}
    counts = {p: np.zeros((len(index), 9, len(labels))) for p, labels in FINE.items()}
    tags = {}
    with raw.open() as source:
        for e in json.load(source):
            game = e["matchId"]
            if game not in train and game not in internal:
                continue
            parent = SUBTYPES.get(e["subEventName"])
            if parent is None:
                continue
            label = fine_label(parent, e)
            if game in internal:
                tags[game, e["id"]] = parent, label
            elif (
                label >= 0
                and e["matchPeriod"] in ("1H", "2H")
                and e["eventSec"] < 2700
                and e["playerId"]
                and e["positions"]
            ):
                xy = e["positions"][0]
                if 0 <= xy["x"] <= 100 and 0 <= xy["y"] <= 100:
                    zone = min(int(xy["x"] * 3 // 100), 2) * 3 + min(
                        int(xy["y"] * 3 // 100), 2
                    )
                    counts[parent][index[e["playerId"]], zone, label] += 1
    profiles = {}
    for parent, c in counts.items():
        pooled = c.sum(0) + 1
        by_role = np.zeros((int(group.max()) + 1, *c.shape[1:]))
        np.add.at(by_role, group, c)
        role = by_role + PSEUDO * pooled / pooled.sum(-1, keepdims=True)
        role = (role / role.sum(-1, keepdims=True))[group]
        person = (c + PSEUDO * role) / (c.sum(-1, keepdims=True) + PSEUDO)
        profiles[parent] = (role, person)
    return mids, tags, profiles


def normalized(p):
    return p / p.sum(-1, keepdim=True)


@torch.inference_mode()
def evaluate(a, mids, tags, profiles):
    g = dataset(a, 199, 266)
    all_rows = np.flatnonzero(g.data["action"] >= 0)
    mask = (g.data["slot"][all_rows] >= 0) & (g.data["zone"][all_rows] >= 0)
    rows = all_rows[mask]
    keys = pd.DataFrame(
        {k: g.data[k][rows] for k in ("period", "sec", "team", "target_id", "action")}
    )
    keys["game"] = g.match[rows] - 199
    ys = keys.action.to_numpy()
    parent = np.where(np.isin(ys, PASS), 0, ys)
    fine = np.full(len(rows), -1)
    for i, (mid, eid, p) in enumerate(zip(mids[g.match[rows]], keys.target_id, parent)):
        if p in FINE:
            raw_parent, fine[i] = tags[mid, eid]
            assert p == raw_parent
    keys["fine"] = fine
    keys["parent"] = parent

    root = a.relations / a.view / str(a.seed)
    epoch = EPOCHS[a.view][SEEDS.index(a.seed)]
    net = Structured("team_joint", spatial=True, relation="both").to(a.device).eval()
    net.load_state_dict(
        torch.load(
            root / "both" / f"r3_e{epoch}.pt", map_location=a.device, weights_only=True
        )
    )
    with np.load(root / "internal.npz") as archive:
        np.testing.assert_array_equal(
            archive["target_id"], g.data["target_id"][all_rows]
        )
        np.testing.assert_array_equal(archive["match"], g.match[all_rows])
        expected = np.exp(archive["both"][mask])

    losses, predictions, tag_scores = [], [], []
    for start in range(0, len(rows), 256):
        sl = slice(start, start + 256)
        d = g.batch(rows[sl])
        truth, actor, zone = d["action"], d["slot"], d["zone"]
        b = torch.arange(len(truth), device=a.device)
        k = time_bin(d["wait"])
        lp, (_, w, r, _, _) = net({key: d[key] for key in (*INPUTS, "offset")})
        joint = w.double()[..., None] * r.double()
        iz = joint.sum(1)
        forecast = torch.stack(
            [
                iz.sum((1, 2)),
                normalized(iz[b, actor].sum(1)),
                normalized(iz[b, :, zone].sum(1)),
                normalized(iz[b, actor, zone]),
                normalized(joint[b, k].sum((1, 2))),
                normalized(joint[b, k, actor, zone]),
            ],
            dim=1,
        )
        np.testing.assert_allclose(
            forecast[:, 0].cpu().numpy(), expected[sl], rtol=0, atol=2e-6
        )
        torch.testing.assert_close(
            forecast.sum(-1), torch.ones_like(forecast[..., 0]), atol=2e-6, rtol=0
        )
        losses.append(-forecast[b, :, truth].log().cpu().numpy())
        predictions.append(forecast.argmax(-1).cpu().numpy())
        # Condition on the action family before mixing candidate tag profiles.
        # The two tag forecasts use the same joint weights, including the unnamed slot.
        roster = torch.nn.functional.pad(d["roster"], (0, 1)).cpu().numpy()
        tag_loss = np.full((len(truth), 2, 2), np.nan)
        for p, (role, person) in profiles.items():
            idx = np.flatnonzero((parent[sl] == p) & (fine[sl] >= 0))
            if not len(idx):
                continue
            sub = iz[idx]
            w_parent = sub[..., PASS.tolist()].sum(-1) if p == 0 else sub[..., p]
            post = w_parent.cpu().numpy()
            post /= post.sum((1, 2), keepdims=True)
            ix = np.arange(len(idx))
            actual_i = actor[idx].cpu().numpy()
            actual_z = zone[idx].cpu().numpy()
            observed = fine[sl][idx]
            for h, table in enumerate((role, person)):
                marks = table[roster[idx]]
                pred = np.einsum("biz,bizm->bm", post, marks)
                np.testing.assert_allclose(pred.sum(1), 1, atol=1e-10)
                tag_loss[idx, 0, h] = -np.log(pred[ix, observed])
                tag_loss[idx, 1, h] = -np.log(marks[ix, actual_i, actual_z, observed])
        tag_scores.append(tag_loss)
    return (
        keys,
        np.concatenate(losses),
        np.concatenate(predictions),
        np.concatenate(tag_scores),
    )


def summary(a, keys, loss, pred, marks):
    game, y = keys.game.to_numpy(), keys.action.to_numpy()
    draws = np.random.default_rng(20260715).multinomial(67, np.ones(67) / 67, 10000)

    def gain(values, mask):
        totals = np.bincount(game[mask], weights=values[mask], minlength=67)
        n = np.bincount(game[mask], minlength=67)
        denom = draws @ n
        sampled = (draws @ totals)[denom > 0] / denom[denom > 0]
        return [totals.sum() / n.sum(), *np.quantile(sampled, [0.025, 0.975])]

    event_rows, mark_rows = [], []
    groups = {"all": np.ones(len(y), bool)}
    for i, name in enumerate(ACTION13_NAMES):
        groups[name] = y == i
    for p, types in FINE.items():
        family = "simple_pass" if p == 0 else ACTION13_NAMES[p]
        for j, label in enumerate(types):
            subset = (keys.parent.to_numpy() == p) & (keys.fine.to_numpy() == j)
            if subset.any():
                groups[f"{family}/{label}"] = subset
        subset = (keys.parent.to_numpy() == p) & (keys.fine.to_numpy() >= 0)
        for j, condition in enumerate(("normal", "true_actor_zone")):
            role, person = marks[:, j, :].T
            delta, lo, hi = gain(role - person, subset)
            mark_rows.append(
                dict(
                    family=family,
                    labels="|".join(types),
                    condition=condition,
                    n=int(subset.sum()),
                    role_nll=role[subset].mean(),
                    personal_nll=person[subset].mean(),
                    nll_gain=delta,
                    lo95=lo,
                    hi95=hi,
                )
            )
    for group, subset in groups.items():
        for j, condition in enumerate(CONDITIONS):
            delta, lo, hi = gain(loss[:, 0] - loss[:, j], subset)
            event_rows.append(
                dict(
                    group=group,
                    condition=condition,
                    n=int(subset.sum()),
                    nll=loss[subset, j].mean(),
                    gain_vs_normal=delta,
                    lo95=lo,
                    hi95=hi,
                    correct=(pred[:, subset, j] == y[None, subset]).mean(),
                    predict_lateral=(pred[:, subset, j] == 11).mean(),
                )
            )
    pd.DataFrame(mark_rows).to_csv(a.out / f"{a.view}_tag_scores.csv", index=False)
    pd.DataFrame(event_rows).to_csv(a.out / f"{a.view}_event_scores.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "formal", "events", "relations", "out"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--view", required=True, choices=("main", "lag"))
    p.add_argument("--device", required=True)
    a = p.parse_args()
    mids, tags, profiles = tag_profiles(a.raw, a.formal / "equal" / a.view)
    logs, top, tag_losses = [], [], []
    for a.seed in SEEDS:
        keys, loss, pred, mark = evaluate(a, mids, tags, profiles)
        if logs:
            pd.testing.assert_frame_equal(keys, ref)
        else:
            ref = keys
        logs.append(loss)
        top.append(pred)
        tag_losses.append(mark)
        print(a.view, a.seed, "checked", len(keys), flush=True)
    summary(a, ref, np.mean(logs, axis=0), np.stack(top), np.mean(tag_losses, axis=0))


if __name__ == "__main__":
    main()
