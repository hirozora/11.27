"""Create pre-event LEM tables and keep all labels in a separate archive."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from build import VOCAB, ON_BALL
from build_direction import visible_window


def encode(stream, query, team, home, lag):
    period, sec = query.period.to_numpy(), query.sec.to_numpy()
    w, _, _ = visible_window(stream, team, period, sec, lag)
    valid = w >= 0
    half = stream.period.to_numpy()[w]
    when = stream.sec.to_numpy()[w]
    sub = pd.Index(VOCAB["sub_event_name"]).get_indexer(stream.sub_event_name)
    assert min(sub) >= 0
    table = np.full((*w.shape, 6), -1, np.int16)
    table[..., 0] = stream.team_id.to_numpy()[w] == home
    table[..., 1] = sub[w]
    xy = stream[["x", "y"]].to_numpy()
    table[..., 2:4] = np.where(stream.xy_valid.to_numpy()[w, None], xy[w], -1)
    ok = valid[:, 1:] & valid[:, :-1] & (half[:, 1:] == half[:, :-1])
    table[:, 1:, 4] = np.where(ok, np.floor(np.clip(np.diff(when), 0, 100)), -1)
    table[~valid] = -1
    latest = valid[:, -1]
    state = np.full((len(query), 6 + 9 + 2), -1, np.float32)
    state[:, 0] = team == home
    state[:, 6] = np.where(latest, half[:, -1], -1)
    state[:, 7] = np.where(latest, when[:, -1] // 60, -1)
    state[:, 8] = np.where(latest, when[:, -1] % 60 // 1, -1)
    state[:, -2:] = np.stack([period, sec / 3600], 1)
    source = np.where(valid, stream.event_id.to_numpy()[w], -1)
    return table[:, ::-1], state, source[:, ::-1]


def build(a):
    model = a.model_root / "model"
    events = pd.read_parquet(model / "events_in.parquet")
    q = pd.read_parquet(
        model / "targets_meta.parquet",
        columns=["match_id", "event_id", "team_id", "period", "sec"],
    )
    home = {}
    mids = set(q.match_id)
    for m in json.loads((a.raw_root / "matches/matches_England.json").read_text()):
        if m["wyId"] in mids:
            (home[m["wyId"]],) = [
                int(k) for k, t in m["teamsData"].items() if t["side"] == "home"
            ]
    assert len(mids) == 323 and mids == set(home)
    xy = events.set_index("event_id").loc[q.event_id, ["x", "y", "xy_valid"]]
    coords = np.where(xy.xy_valid.to_numpy()[:, None], xy[["x", "y"]], -1).astype(
        "int16"
    )
    streams = dict(tuple(events.groupby("match_id")))
    for view in ("main", "lag"):
        table = np.empty((len(q), 32, 6), np.int16)
        state = np.empty((len(q), 17), np.float32)
        src = np.empty((len(q), 32), np.int32)
        with np.load(a.runs / "seq2event_transfer" / f"{view}.npz") as f:
            np.testing.assert_array_equal(f["event"], q.event_id)
            reference = f["fragment"][:, ::-1]
        for (mid, team), g in q.groupby(["match_id", "team_id"]):
            e = streams[mid]
            ix = g.index
            short = g[["period", "sec"]]
            table[ix], state[ix], src[ix] = encode(
                e, short, team, home[mid], view == "lag"
            )
            # Remove every forbidden raw record and replay a real query in each match/team.
            j = len(g) // 2
            t = g.iloc[j]
            same = e.period == t.period
            near = (e.team_id == team) & (
                e.event_name.isin(ON_BALL)
                | e.sub_event_name.eq("Ground attacking duel")
            )
            visible = (e.period < t.period) | (same & (e.sec < t.sec - 2))
            if view == "main":
                visible |= same & (e.sec < t.sec) & near
            if visible.any():
                replay = encode(
                    e[visible], short.iloc[[j]], team, home[mid], view == "lag"
                )
                for actual, expected in zip(replay, (table, state, src)):
                    np.testing.assert_array_equal(actual[0], expected[ix[j]])
        np.testing.assert_array_equal(src, reference)
        assert (table[..., 5] == -1).all() and (state[:, 1:6] == -1).all()
        with np.load(a.runs / f"{view}.npz") as f:
            np.testing.assert_array_equal(f["event"], q.event_id)
            if view == "main":
                np.savez(
                    a.out / "labels.npz",
                    event=q.event_id,
                    action=f["action13"],
                    xy=coords,
                )
            else:
                with np.load(a.out / "labels.npz") as labels:
                    np.testing.assert_array_equal(labels["action"], f["action13"])
        np.savez(
            a.out / f"{view}.npz",
            event=q.event_id,
            match=q.match_id,
            history=table,
            state=state,
            source=src,
        )
        print(view, len(q), "raw-history checks passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model-root", "runs", "raw-root", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    build(p.parse_args())
