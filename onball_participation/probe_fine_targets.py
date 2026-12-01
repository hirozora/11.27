"""Chronological 19-class prediction, using archived model probabilities and historical counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_pass_signals import PASS, PSEUDO, SEEDS
from build import ACTION13_NAMES, ACTION_OF
from build_direction import visible_window
from pass_phase_length import label_pass

# A leaf always identifies the executed action, including the length of directional Simple passes.
CHILDREN = {
    0: ("forward_le12", "forward_gt12"),
    10: ("backward_le12", "backward_gt12"),
    11: ("lateral_le12", "lateral_gt12"),
    1: ("High pass", "Launch"),
    8: ("clearance_unmarked", "clearance_interception"),
    9: ("touch_unmarked", "touch_interception"),
}
LEAVES = [s for j, name in enumerate(ACTION13_NAMES) for s in CHILDREN.get(j, (name,))]
PARENT = np.array(
    [j for j, name in enumerate(ACTION13_NAMES) for _ in CHILDREN.get(j, (name,))]
)
WITHIN = np.array(
    [
        i
        for j, name in enumerate(ACTION13_NAMES)
        for i, _ in enumerate(CHILDREN.get(j, (name,)))
    ]
)
NO_SOURCE = 13 * 2 * 10
ARMS = ("split_only", "coarse_history", "fine_history")
PEERS = ((0, 1), (1, 2), (0, 2))


def label_stream(events, raw, mids):
    selected = set(mids)
    lookup = {}
    leaf_id = {name: i for i, name in enumerate(LEAVES)}
    with raw.open() as f:
        for e in json.load(f):
            if e["matchId"] not in selected:
                continue
            sub = e["subEventName"]
            action = ACTION_OF.get((e["eventName"], sub))
            if action is None:
                continue
            if action == "short_pass":
                d, l = label_pass(e["positions"])
                name = ACTION13_NAMES[12] if d == 3 else CHILDREN[PASS[d]][l]
            elif action == "long_pass":
                name = sub
            elif action in ("clearance", "touch"):
                marked = any(t["id"] == 1401 for t in e["tags"])
                name = CHILDREN[ACTION13_NAMES.index(action)][int(marked)]
            else:
                name = action
            lookup[e["id"]] = leaf_id[name]
    stream = pd.read_parquet(
        events,
        filters=[("match_id", "in", mids.tolist())],
        columns=[
            "match_id",
            "event_id",
            "event_name",
            "sub_event_name",
            "team_id",
            "period",
            "sec",
            "seq",
            "x",
            "y",
            "xy_valid",
        ],
    )
    stream = stream.sort_values(["match_id", "period", "sec", "seq"])
    stream["leaf"] = stream.event_id.map(lookup).fillna(-1).astype(int)
    return stream, lookup


def source_feature(g, team, period, sec, lag):
    w, times, _ = visible_window(g, team, period, sec, lag)
    valid = w >= 0
    t = times[w]
    leaf = g.leaf.to_numpy()
    contact = (
        g.event_name.isin(["Pass", "Shot"]) | g.sub_event_name.eq("Touch")
    ).to_numpy()
    confirm_at = np.where(valid & contact[w], t, -np.inf).max(1)
    old = (t < confirm_at[:, None]) & (t < (10000 * period + sec - 2)[:, None])
    eligible = valid & old & (leaf[w] >= 0)
    last = np.where(eligible, t, -np.inf).max(1)
    same = valid & (t == last[:, None])
    use = same.sum(1) == 1
    row = w[np.arange(len(w)), same.argmax(1)]
    parent = PARENT[leaf[row]]
    opp = g.team_id.to_numpy()[row] != team
    xy = g[["x", "y"]].to_numpy()[row]
    xy = np.where(opp[:, None], 100 - xy, xy)
    zone = np.minimum(xy.astype(int) * 3 // 100, 2) @ [3, 1]
    zone = np.where(g.xy_valid.to_numpy()[row], zone, 9)
    context = (2 * parent + opp) * 10 + zone
    return np.where(use, context, NO_SOURCE), np.where(use, WITHIN[leaf[row]], 0)


def prepare(folder, stream, lookup, lag):
    mids = np.load(folder / "matches.npy")[:266]
    groups = stream.groupby("match_id", sort=False)
    counts = np.zeros((NO_SOURCE + 1, 2, len(LEAVES)), dtype=np.float64)
    internal = []
    for j, mid in enumerate(mids):
        with np.load(folder / f"{j:03}.npz") as f:
            event, y13, side, half, clock = (
                f[key] for key in ("target_id", "action", "team", "period", "sec")
            )
        valid = y13 >= 0
        event, y13, side, half, clock = (
            a[valid] for a in (event, y13, side, half, clock)
        )
        y = np.fromiter((lookup[v] for v in event), int, len(event))
        np.testing.assert_array_equal(PARENT[y], y13)
        x = np.full(len(y), NO_SOURCE)
        child = np.zeros(len(y), int)
        game = groups.get_group(mid)
        for team in np.unique(side):
            for period in np.unique(half):
                ix = np.flatnonzero((side == team) & (half == period))
                g = game[game.period == period]
                x[ix], child[ix] = source_feature(g, team, half[ix], clock[ix], lag)
                if j == 199 and ix.size:
                    # Removing the target, its annotation, and all other future rows changes no feature.
                    cut = ix[:1]
                    prefix = g[g.sec < clock[cut[0]]]
                    xp, tp = source_feature(prefix, team, half[cut], clock[cut], lag)
                    np.testing.assert_array_equal(xp, x[cut])
                    np.testing.assert_array_equal(tp, child[cut])
        if j < 199:
            # All forecast times have unit weight, matching the final query-level metric.
            np.add.at(counts, (x, child, y), 1)
        else:
            internal.append(
                np.column_stack(
                    (np.full(len(y), j), event, side, half, clock, y, x, child)
                )
            )
    return counts, np.concatenate(internal)


def norm(a):
    return a / a.sum(-1, keepdims=True)


def split(p13, reference):
    by_family = np.stack(
        [reference[..., PARENT == j].sum(-1) for j in range(13)], axis=-1
    )
    return p13[:, PARENT] * reference / by_family[..., PARENT]


def probabilities(counts, x, child, p13):
    total = norm(counts.sum((0, 1)) + 1)
    pooled = norm(counts.sum(1) + PSEUDO * total)
    detail = norm(counts + PSEUDO * pooled[:, None, :])
    n = counts.sum(-1)
    # Marginalize the historical subtype for the masked input on exactly the same lookup table.
    historical_mix = np.divide(
        n,
        n.sum(1, keepdims=True),
        out=np.full_like(n, 0.5),
        where=n.sum(1, keepdims=True) > 0,
    )
    coarse = np.einsum("xs,xsy->xy", historical_mix, detail)
    freq = split(p13, total)
    base = split(p13, coarse[x])
    fine = norm(base * detail[x, child] / coarse[x])
    for p in (freq, base, fine):
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-10)
    for p in (freq, base):
        np.testing.assert_allclose(
            np.column_stack([p[:, PARENT == j].sum(1) for j in range(13)]),
            p13,
            atol=1e-10,
        )
    return (freq, base, fine)


def evaluate(a, view, counts, records):
    game, event, side, half, clock, y, x, child = records.T
    y, x, child, game = (arr.astype(int) for arr in (y, x, child, game))
    draws = np.vstack(
        [
            np.ones(67),
            np.random.default_rng(20260715).multinomial(67, np.ones(67) / 67, 10000),
        ]
    )
    scores = []
    flow = []
    confusions = []
    for seed in SEEDS:
        with np.load(a.relations / view / str(seed) / "internal.npz") as f:
            for key, v in (
                ("match", game),
                ("team", side),
                ("period", half),
                ("sec", clock),
                ("target_id", event),
                ("action", PARENT[y]),
            ):
                np.testing.assert_array_equal(f[key], v)
            p13 = norm(np.exp(f["both"].astype(float)))
        old = p13.argmax(1)
        n = len(LEAVES)
        seed_scores = []
        for name, p in zip(ARMS, probabilities(counts, x, child, p13)):
            pred = p.argmax(1)
            cm = np.bincount(
                ((game - 199) * n + y) * n + pred, minlength=67 * n * n
            ).reshape(67, n * n)
            confusions.append(
                pd.DataFrame(cm.sum(0).reshape(n, n), columns=LEAVES).assign(
                    true_class=LEAVES, arm=name, seed=seed
                )
            )
            losses = np.bincount(
                game - 199, weights=-np.log(p[np.arange(len(y)), y]), minlength=67
            )
            sums = draws @ losses
            agg = (draws @ cm).reshape(-1, n, n)
            true = agg.diagonal(axis1=1, axis2=2)
            denom = agg.sum((1, 2))
            seed_scores.append(
                np.column_stack(
                    (
                        sums / denom,
                        true.sum(1) / denom,
                        (2 * true / (agg.sum(1) + agg.sum(2)).clip(min=1)).mean(1),
                    )
                )
            )
            cases = {
                "forward_as_lateral": (PARENT[y] == 0) & (old == 11),
                "backward_as_lateral": (PARENT[y] == 10) & (old == 11),
            }
            for k in np.flatnonzero(np.isin(PARENT, (0, 10))):
                cases[LEAVES[k] + "_as_lateral"] = (y == k) & (old == 11)
            for j in (1, 8, 9):
                for k in np.flatnonzero(PARENT == j):
                    cases[LEAVES[k] + "_as_simple"] = (y == k) & np.isin(old, PASS)
            cases["correct_lateral_to_forward_back"] = (PARENT[y] == 11) & (old == 11)
            for case, mask in cases.items():
                flow.append(
                    dict(
                        seed=seed,
                        arm=name,
                        case=case,
                        n=int(mask.sum()),
                        exact=int((mask & (pred == y)).sum()),
                        predicted_forward_back=int(
                            (mask & np.isin(PARENT[pred], (0, 10))).sum()
                        ),
                        predicted_lateral=int((mask & (PARENT[pred] == 11)).sum()),
                    )
                )
        scores.append(seed_scores)
    means = np.mean(scores, axis=0)
    rows = []
    metrics = ("nll19", "top1", "macro_f1")
    for i, name in enumerate(ARMS):
        rows.append(dict(arm=name, **dict(zip(metrics, means[i, 0]))))
    diff = []
    for i, j in PEERS:
        delta = (means[j] - means[i]) * [-1, 1, 1]
        for m, col in zip(metrics, delta.T):
            diff.append(
                dict(
                    comparison=ARMS[j] + " vs " + ARMS[i],
                    metric=m,
                    gain=col[0],
                    lo95=np.quantile(col[1:], 0.025),
                    hi95=np.quantile(col[1:], 0.975),
                )
            )
    pd.DataFrame(rows).to_csv(a.out / f"{view}_fine_scores.csv", index=False)
    pd.DataFrame(diff).to_csv(a.out / f"{view}_fine_deltas.csv", index=False)
    pd.DataFrame(flow).to_csv(a.out / f"{view}_old_errors.csv", index=False)
    pd.concat(confusions).to_csv(a.out / f"{view}_confusions.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("formal", "relations", "events", "raw", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    a = p.parse_args()
    folder = a.formal / "equal"
    mids = np.load(folder / "main/matches.npy")[:266]
    stream, lookup = label_stream(a.events, a.raw, mids)
    pd.DataFrame(dict(leaf=LEAVES, parent=np.array(ACTION13_NAMES)[PARENT])).to_csv(
        a.out / "vocabulary.csv", index=False
    )
    for view in ("main", "lag"):
        np.testing.assert_array_equal(
            mids, np.load(folder / view / "matches.npy")[:266]
        )
        counts, data = prepare(folder / view, stream, lookup, view == "lag")
        assert len(data) == 72232 and len(np.unique(data[:, 0])) == 67
        evaluate(a, view, counts, data)
        print(view, "verified", flush=True)


if __name__ == "__main__":
    main()
