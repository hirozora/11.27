"""Frozen phase and 12-metre pass-profile experiment, England matches 1–266."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_pass_signals import PASS, PSEUDO
from build import ACTION_OF, VOCAB
from build_direction import visible_window
from formal_data import SEEDS
from structured_model import INPUTS, Structured
from train_relations import EPOCHS
from train_spatial import dataset

ARMS = (
    "baseline",
    "role",
    "personal_length",
    "personal",
    "role_direct",
    "personal_direct",
)
MOVING = PASS[:3].tolist()
PHASES = ("unknown", "regain", "sequence")


def label_pass(positions):
    a, b = positions
    dx = 105 * (b["x"] - a["x"])
    dy = 68 * (b["y"] - a["y"])
    direction = (
        3 if dx == dy == 0 else 0 if dx >= abs(dy) else 1 if -dx >= abs(dy) else 2
    )
    return direction, int(dx * dx + dy * dy > 1200**2)


def classify(game, team, period, sec, lag):
    w, times, own = visible_window(game, team, period, sec, lag)
    last, prev = w[:, -1], w[:, -2]
    t = times[w]
    # All comparisons use the original clock (including the query's epsilon).
    old = t[:, -1] < period * 10000 + sec - 2
    single = (last >= 0) & ((prev < 0) | (t[:, -1] != t[:, -2]))
    unique_prev = (prev >= 0) & ((w[:, -3] < 0) | (t[:, -2] != t[:, -3]))
    mark = game.mark.to_numpy()
    passing = game.event_name.eq("Pass").to_numpy() & own
    eligible = pd.MultiIndex.from_frame(game[["event_name", "sub_event_name"]]).isin(
        ACTION_OF
    )
    regain = old & single & own[last] & eligible[last] & mark[last]
    chain = (
        old
        & single
        & unique_prev
        & passing[last]
        & passing[prev]
        & ~mark[last]
        & ~mark[prev]
    )
    return np.select([regain, chain], [1, 2], default=0).astype("int8"), w


def prepare(a, folder, group):
    mids = np.load(folder / "matches.npy")[:266]
    events = pd.read_parquet(
        a.events,
        filters=[("match_id", "in", mids.tolist())],
        columns=[
            "match_id",
            "period",
            "sec",
            "seq",
            "team_id",
            "event_id",
            "event_name",
            "sub_event_name",
        ],
    )
    selected = set(mids)
    marks, labels = set(), {}
    with a.raw.open() as source:
        for row in json.load(source):
            if row["matchId"] in selected:
                if any(t["id"] == 1401 for t in row["tags"]):
                    marks.add(row["id"])
                if row["subEventName"] == "Simple pass":
                    labels[row["id"]] = label_pass(row["positions"])
    events["mark"] = events.event_id.isin(marks)
    games = events.groupby("match_id")
    phases, records = [], []
    for j, mid in enumerate(mids):
        stream = games.get_group(mid).sort_values(["period", "sec", "seq"])
        with np.load(folder / f"{j:03}.npz") as data:
            team, period, sec, target, action, slot, zone, roster, token = (
                data[k]
                for k in (
                    "team",
                    "period",
                    "sec",
                    "target_id",
                    "action",
                    "slot",
                    "zone",
                    "roster",
                    "token",
                )
            )
        state = np.zeros(len(sec), np.int8)
        for side in np.unique(team):
            for half in np.unique(period):
                rows = np.flatnonzero((team == side) & (period == half))
                g = stream[stream.period == half]
                state[rows], w = classify(
                    g, side, period[rows], sec[rows], a.view == "lag"
                )
                sub = pd.Index(VOCAB["sub_event_name"]).get_indexer(g.sub_event_name)
                tok = (
                    1
                    + sub
                    + len(VOCAB["sub_event_name"]) * g.team_id.ne(side).to_numpy()
                )
                np.testing.assert_array_equal(np.where(w >= 0, tok[w], 0), token[rows])
                if j == 199 and len(rows):
                    r = rows[:1]
                    prefix = g[g.sec < sec[r[0]]]
                    replay, _ = classify(
                        prefix, side, period[r], sec[r], a.view == "lag"
                    )
                    np.testing.assert_array_equal(replay, state[r])
        if j >= 199:
            phases.append(state)
        ix = np.flatnonzero(np.isin(action, PASS))
        ix = ix[np.lexsort((sec[ix], target[ix]))]
        ix = ix[np.r_[True, np.diff(target[ix]) != 0]]
        d, length = np.array([labels[v] for v in target[ix]]).T
        np.testing.assert_array_equal(action[ix], PASS[d])
        person = np.where(slot[ix] >= 0, roster[ix, slot[ix].clip(min=0)], 0)
        records.append(
            pd.DataFrame(
                dict(
                    game=j,
                    direction=d,
                    length=length,
                    phase=state[ix],
                    zone=zone[ix],
                    person=person,
                    role=group[person],
                )
            )
        )
    return pd.concat(records, ignore_index=True), np.concatenate(phases)


def distributions(cases):
    train, test = cases[cases.game < 199], cases[cases.game >= 199]
    assert len(test) == 31759 and (test.direction == 2).sum() == 17243
    assert ((test.direction == 2) & (test.length == 0)).sum() == 5005
    cells = []
    for l in (0, 1):
        prior = (
            train[(train.length == l) & (train.person > 0) & (train.zone >= 0)]
            .groupby(["role", "zone"])
            .size()
        )
        subsets = [test[(test.phase == s) & (test.length == l)] for s in range(3)]

        def counts(f):
            f = f[(f.person > 0) & (f.zone >= 0)]
            return (
                f.groupby(["role", "zone", "direction"])
                .size()
                .unstack(fill_value=0)
                .reindex(columns=range(4), fill_value=0)
            )

        tables = list(map(counts, subsets))
        common = prior.index.intersection(tables[1].index).intersection(tables[2].index)
        for s, f in enumerate(subsets):
            raw = np.bincount(f.direction, minlength=4)
            info = dict(
                phase=PHASES[s],
                length=l,
                games=f.game.nunique(),
                counts=raw.tolist(),
                n=len(f),
                share_within_phase=len(f) / max(1, (test.phase == s).sum()),
            )
            if s and len(common):
                c = tables[s].loc[common]
                info.update(
                    standardized=np.average(
                        c.div(c.sum(1), axis=0), axis=0, weights=prior.loc[common]
                    ).tolist(),
                    covered=int(c.values.sum()),
                )
            cells.append(info)
    people = [
        set(train.loc[(train.phase == s) & (train.person > 0), "person"])
        for s in (1, 2)
    ]
    return dict(
        cells=cells,
        train_players_in_both=len(people[0] & people[1]),
        train_players_per_phase=list(map(len, people)),
    )


def norm(x):
    return x / x.sum(-1, keepdims=True)


def ratios(train, group):
    train = train[(train.person > 0) & (train.zone >= 0) & (train.direction < 3)]
    # Counts by actor, zone, phase (3 means pooled), length, direction.
    pc = np.zeros((len(group), 9, 4, 2, 3))
    np.add.at(
        pc, (train.person, train.zone, train.phase, train.length, train.direction), 1
    )
    pc[:, :, 3] = pc[:, :, :3].sum(2)
    rc = np.zeros((int(group.max()) + 1, *pc.shape[1:]))
    np.add.at(rc, group, pc)

    def fit(p, r):
        zone = norm(r[:, :, 3].sum(0) + 1)
        role_base = norm(r[:, :, 3] + PSEUDO * zone)
        person_base = norm(p[:, :, 3] + PSEUDO * role_base[group])
        role = norm(r + PSEUDO * np.expand_dims(role_base, 2))
        role[:, :, 3] = role_base
        change = role / np.expand_dims(role_base, 2)
        prior = norm(np.expand_dims(person_base, 2) * change[group])
        person = norm(p + PSEUDO * prior)
        person[:, :, 3] = person_base
        return role[group], person

    rl, pl = fit(pc.sum(-1), rc.sum(-1))
    rd, pdist = fit(pc, rc)
    r0, p0 = fit(pc.sum(-2), rc.sum(-2))
    qs = [
        np.sum(l[..., None] * d, axis=-2) for l, d in ((rl, rd), (pl, rd), (pl, pdist))
    ]
    qs.extend([r0, p0])
    result = np.array([q / q[:, :, 3:4] for q in qs])
    empty = pc.sum((-2, -1)) == 0
    for j, role in [(1, 0), (2, 0), (4, 3)]:
        result[j][empty] = result[role][empty]
    result[:, :, :, 0] = 1
    return result


@torch.inference_mode()
def replay(a, tables, state):
    for seed_i, seed in enumerate(SEEDS):
        a.seed = seed
        g = dataset(a, 199, 266)
        root = a.relations / a.view / str(seed)
        epoch = EPOCHS[a.view][seed_i]
        net = (
            Structured("team_joint", spatial=True, relation="both").to(a.device).eval()
        )
        net.load_state_dict(
            torch.load(
                root / "both" / f"r3_e{epoch}.pt",
                map_location=a.device,
                weights_only=True,
            )
        )
        output = []
        for start in range(0, len(state), 256):
            sl = slice(start, start + 256)
            d = g.batch(sl)
            inputs = {k: d[k] for k in (*INPUTS, "offset")}
            lp, (_, w, r, _, _) = net(inputs)
            if start == 0:
                for k in ("target_id", "action", "zone", "slot", "xy"):
                    if k in d:
                        d[k] = d[k].flip([0])
                again, _ = net({k: d[k] for k in (*INPUTS, "offset")})
                torch.testing.assert_close(again, lp)
            w, r = w.double(), r.double()
            base = (w[..., None] * r).sum((1, 2, 3))
            torch.testing.assert_close(base, lp.exp().double(), atol=2e-6, rtol=0)
            moved = r[:, :, :-1, :, MOVING]
            mass = moved.sum(-1, keepdim=True)
            weights = w[:, :, :-1, :, None]
            named = (weights * moved).sum((1, 2, 3))
            pred = [base]
            roster = g.data["roster"][sl]
            for table in tables:
                factor = table[roster[:, :, None], np.arange(9), state[sl, None, None]]
                x = moved * torch.as_tensor(factor, device=a.device)[:, None]
                new = base.clone()
                new[:, MOVING] += (weights * mass * (x / x.sum(-1, keepdim=True))).sum(
                    (1, 2, 3)
                ) - named
                torch.testing.assert_close(new.sum(1), base.sum(1))
                assert (new > 0).all()
                pred.append(new)
            output.append(torch.stack(pred).cpu().numpy())
        p = np.concatenate(output, axis=1)
        y = g.data["action"]
        valid = y >= 0
        with np.load(root / "internal.npz") as old:
            np.testing.assert_array_equal(old["target_id"], g.data["target_id"][valid])
            np.testing.assert_allclose(
                p[0, valid], np.exp(old["both"]), rtol=0, atol=2e-6
            )
        assert (len(y), valid.sum()) == (72631, 72232)
        np.savez_compressed(
            a.out / f"{a.view}_{seed}.npz",
            p=p[:, valid],
            game=g.match[valid] - 199,
            phase=state[valid],
            y=y[valid],
            target=g.data["target_id"][valid],
            sec=g.data["sec"][valid],
            team=g.data["team"][valid],
            period=g.data["period"][valid],
        )
        print(a.view, seed, "verified", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("formal", "events", "raw", "relations", "out"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--view", choices=("main", "lag"), required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    folder = a.formal / "equal" / a.view
    with np.load(folder / "bank199.npz") as b:
        group = b["group"]
    cases, state = prepare(a, folder, group)
    desc = distributions(cases)
    (a.out / f"{a.view}_distribution.json").write_text(json.dumps(desc, indent=2))
    train = cases[cases.game < 199]
    replay(a, ratios(train, group), state)


if __name__ == "__main__":
    main()
