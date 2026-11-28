"""Build query-aligned historical fields. Direction codes 1..4 are forward/backward/lateral/stationary."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build import ON_BALL, VOCAB, preceding, target_action13


def visible_window(stream, team, period, sec, lag):
    times = stream.period.to_numpy() * 10000 + stream.sec.to_numpy()
    qt = period * 10000 + sec
    own = stream.team_id.to_numpy() == team
    sub = stream.sub_event_name
    onball = stream.event_name.isin(ON_BALL).to_numpy() | sub.eq("Ground attacking duel").to_numpy()
    early = preceding(np.arange(len(times)), times, qt - 2)
    near = preceding(np.flatnonzero(own & onball), times, qt)
    near[(near < 0) | (times[near] < qt[:, None] - 2) | lag] = -1
    w = np.sort(np.concatenate([early, near], axis=1), axis=1)[:, -32:]
    return w, times, own


def history(stream, team, period, sec, candidates, lag):
    w, times, own = visible_window(stream, team, period, sec, lag)
    sub = stream.sub_event_name
    valid = w >= 0
    p = stream.period.to_numpy()[w]
    t = times[w]
    ids = stream.player_id.to_numpy()[w]
    hits = (ids[:, :, None] == candidates[:, None, :]) & (ids[:, :, None] > 0)
    marked = np.where(valid & own[w] & hits.any(2), hits.argmax(2), -1)
    touch = stream.event_name.isin(["Pass", "Shot"]).to_numpy() | sub.eq("Touch").to_numpy()
    confirmed = np.zeros_like(valid)
    # A later visible contact in the same half can confirm an older pass.
    latest = np.full(len(sec), -np.inf)
    for k in reversed(range(32)):
        if k < 31:
            latest = np.where(p[:, k] == p[:, k + 1], latest, -np.inf)
        confirmed[:, k] = valid[:, k] & (latest > t[:, k])
        latest = np.where(valid[:, k] & touch[w[:, k]], np.maximum(latest, t[:, k]), latest)
    direction = stream.direction.to_numpy()[w]
    strict = np.where(confirmed, direction, 0)
    eligible = (marked[:, -1] >= 0) & (p[:, -1] == period) & (direction[:, -1] > 0)
    code = pd.Index(VOCAB["sub_event_name"]).get_indexer(sub)
    token = np.where(valid, 1 + code[w] + len(VOCAB["sub_event_name"]) * (~own[w]), 0)
    return (
        dict(
            marker=marked.astype("int8"),
            strict=strict.astype("uint8"),
            previous=np.where(valid[:, -1], stream.event_id.to_numpy()[w[:, -1]], -1),
            delivered=np.where(eligible, direction[:, -1], 0).astype("uint8"),
        ),
        token,
    )


def raw_directions(records, mids):
    passes = [
        (r["id"], *[pos[k] for pos in r["positions"] for k in ("x", "y")])
        for r in records
        if r["matchId"] in mids and r["subEventName"] == "Simple pass"
    ]
    frame = pd.DataFrame(passes, columns=["event_id", "x", "y", "end_x", "end_y"])
    frame["action"] = "short_pass"
    labels = target_action13(frame, frame)
    return pd.Series(labels, index=frame.event_id).map({0: 1, 10: 2, 11: 3, 12: 4})


def main():
    p = argparse.ArgumentParser()
    for arg in ("model", "raw", "views", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    a = p.parse_args()
    events = pd.read_parquet(a.model / "events_in.parquet")
    q = pd.read_parquet(a.model / "targets_meta.parquet")
    mids = set(q.match_id)
    with a.raw.open() as f:
        lookup = raw_directions(json.load(f), mids)
    events["direction"] = events.event_id.map(lookup).fillna(0).astype("uint8")
    assert np.array_equal(events.direction > 0, events.sub_event_name == "Simple pass")
    streams = dict(tuple(events.groupby("match_id", sort=False)))
    a.out.mkdir(parents=True, exist_ok=True)
    for view in ("main", "lag"):
        with np.load(a.views / f"{view}.npz") as d:
            players, tokens, slot, val = (d[k] for k in ("player", "token", "slot", "val"))
            np.testing.assert_array_equal(d["event"], q.event_id)
        out = {}
        for (mid, team), g in q.groupby(["match_id", "team_id"], sort=False):
            i = g.index.to_numpy()
            fields, token = history(
                streams[mid], team, g.period.to_numpy(), g.sec.to_numpy(), players[i], view == "lag"
            )
            np.testing.assert_array_equal(token, tokens[i])
            for k, v in fields.items():
                if k not in out:
                    out[k] = np.empty((len(q), *v.shape[1:]), v.dtype)
                out[k][i] = v
        ok = (slot >= 0) & (out["delivered"] > 0)
        counts = [int((ok & ~val).sum()), int((ok & val).sum())]
        assert counts == ({"main": [160237, 33594], "lag": [142116, 29678]}[view])
        assert not out["strict"][:, -1].any()
        np.savez(a.out / f"{view}.npz", match=q.match_id, event=q.event_id, **out)
        print(view, counts, flush=True)


if __name__ == "__main__":
    main()
