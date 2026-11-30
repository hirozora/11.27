"""Build NMSTPP inputs from delivered Wyscout records. Target joins supply labels only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build import ON_BALL
from actor_native_inputs import CENTERS, NM_ACTION, initial_action

UNKNOWN_ACTION = 5
UNKNOWN_ZONE = 20


def zones(xy):
    return ((xy[:, None] - CENTERS) ** 2).sum(-1).argmin(1)


def native_window(events, queries, team, lag, windows=None):
    period = events.period.to_numpy()
    sec = events.sec.to_numpy()
    stamp = period * 10000 + sec
    assert np.all(np.diff(stamp) >= 0)
    own = events.team_id.to_numpy() == team
    near = (
        own
        & (
            events.event_name.isin(ON_BALL)
            | events.sub_event_name.eq("Ground attacking duel")
        ).to_numpy()
    )
    codes = []
    for name, sub in zip(events.event_name, events.sub_event_name):
        if sub in ("Ground attacking duel", "Touch"):
            codes.append(UNKNOWN_ACTION)
        else:
            code = initial_action(dict(eventName=name, subEventName=sub), set())
            codes.append(NM_ACTION.get(code, -1))
    area = zones(events[["x", "y"]].to_numpy())
    area[~events.xy_valid.to_numpy()] = UNKNOWN_ZONE
    ids = events.event_id.to_numpy()
    # Last two features refer to the acting team's attacking goal.
    centers = np.vstack((CENTERS, [0, 0]))
    gx, gy = (centers[:, 0] - 100) * 1.05, (centers[:, 1] - 50) * 0.68
    goal = np.stack((np.hypot(gx, gy), np.abs(np.arctan2(gy, gx))), axis=1)
    goal[-1] = 0
    history = []

    def append(j, last):
        if codes[j] < 0:
            return last
        gap = dx = dy = 0.0
        if last is not None and period[j] == period[last]:
            if own[j] != own[last] and sec[j] > sec[last]:
                # Geometry is the preceding action's; availability begins at confirmation.
                history.append(
                    (
                        ids[j],
                        NM_ACTION["_"],
                        area[last],
                        (0.0, 0.0, 0.0, 0.0, *goal[area[last]]),
                    )
                )
            gap = min(60.0, sec[j] - sec[last])
            if UNKNOWN_ZONE not in (area[j], area[last]):
                dx, dy = centers[area[j]] - centers[area[last]]
        features = (gap, np.hypot(dy * 1.05, dx * 0.68), dx, dy, *goal[area[j]])
        history.append((ids[j], codes[j], area[j], features))
        return j

    if windows is not None:
        for q, window in zip(queries.itertuples(), windows, strict=True):
            history.clear()
            tail = None
            for j in window[window >= 0]:
                tail = append(j, tail)
            known = tail is not None
            yield q.Index, history[-40:], (q.period, q.sec / 3600,
                min(60., q.sec - sec[tail]) / 60 if known else 0.,
                float(known and own[tail]), float(known))
        return

    cursor, last = 0, None
    for q in queries.sort_values(["period", "sec"], kind="stable").itertuples():
        t = q.period * 10000 + q.sec
        end, limit = stamp.searchsorted([t - 2, t])
        while cursor < end:
            last = append(cursor, last)
            cursor += 1
        length, tail = len(history), last
        if not lag:
            for j in range(end, limit):
                if near[j]:
                    tail = append(j, tail)
        known = tail is not None and period[tail] == q.period
        query = (
            q.period,
            q.sec / 3600,
            min(60.0, q.sec - sec[tail]) / 60 if known else 0.0,
            float(known and own[tail]),
            float(known),
        )
        yield q.Index, history[-40:], query
        del history[length:]


def build(root, runs, view, out):
    events = pd.read_parquet(root / "events_in.parquet")
    q = pd.read_parquet(root / "targets_meta.parquet")
    with np.load(runs / f"{view}.npz") as data:
        np.testing.assert_array_equal(q.event_id, data["event"])
        reachable = data["slot"] >= 0
    n = len(q)
    cat = np.zeros((n, 40), np.uint8)
    area = np.full_like(cat, UNKNOWN_ZONE)
    source = np.full((n, 40), -1, np.int32)
    cont = np.zeros((n, 40, 6), np.float32)
    query = np.zeros((n, 5), np.float32)
    streams = dict(tuple(events.groupby("match_id", sort=False)))
    for (mid, team), rows in q.groupby(["match_id", "team_id"], sort=False):
        for i, h, context in native_window(streams[mid], rows, team, view == "lag"):
            query[i] = context
            if h:
                (
                    source[i, -len(h) :],
                    cat[i, -len(h) :],
                    area[i, -len(h) :],
                    cont[i, -len(h) :],
                ) = zip(*h)
    target = events.set_index(["match_id", "event_id"], verify_integrity=True).loc[
        pd.MultiIndex.from_frame(q[["match_id", "event_id"]])
    ]
    assert target.xy_valid.to_numpy()[reachable].all()
    np.savez(
        out / f"{view}.npz",
        event=q.event_id,
        cat=cat,
        area=area,
        cont=cont,
        source=source,
        query=query,
        target20=zones(target[["x", "y"]].to_numpy()).astype(np.uint8),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model-root", "runs", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    for view in ("main", "lag"):
        build(a.model_root / "model", a.runs, view, a.out)
        print(view, flush=True)
