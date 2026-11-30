"""Query-visible native 40-step inputs and source IDs for both histories."""

import math
import numpy as np
import pandas as pd
from build import ON_BALL
from build_direction import visible_window
from actor_native_inputs import initial_action, SEQ_ACTION

UNKNOWN = 7


def native_window(stream, queries, team, lag, windows=None):
    times = (stream.period * 10000 + stream.sec).to_numpy()
    assert np.all(times[1:] >= times[:-1])
    own = stream.team_id.to_numpy() == team
    near = (
        stream.event_name.isin(ON_BALL)
        | stream.sub_event_name.eq("Ground attacking duel")
    ).to_numpy() & own
    codes = []
    for name, sub in zip(stream.event_name, stream.sub_event_name):
        if sub in ("Ground attacking duel", "Touch"):
            codes.append(UNKNOWN)
        else:
            action = initial_action(dict(eventName=name, subEventName=sub), set())
            codes.append(SEQ_ACTION.get(action, -1))
    code = np.array(codes)
    xy = stream[["x", "y"]].to_numpy() / 100
    clock = (stream.period * 3600 + np.floor(stream.sec)).to_numpy()
    ids = stream.event_id.to_numpy()
    xyvalid = stream.xy_valid.to_numpy()

    # State describes the last accepted team action. Near-window replay never
    # modifies the permanent prefix. Boundary provenance is the confirming action.
    def append(j, state, history):
        if code[j] < 0:
            return state
        x, y = xy[j] if xyvalid[j] else (0.0, 0.0)
        dt = dx = dy = 0.0
        if state is not None:
            last, px, py = state
            if own[last] and not own[j]:
                prev = history[-1][2]
                history.append(
                    (ids[j], SEQ_ACTION["_"], (*prev[:6], 0.0, 0.0, 0.0, 0.0))
                )
            dt = clock[j] - clock[last]
            if xyvalid[j] and xyvalid[last]:
                dx, dy = x - px, y - py
        if own[j]:
            gx, gy = (x - 1) * 1.05, (y - 0.5) * 0.68
            features = (
                clock[j],
                x,
                y,
                math.hypot(gx, gy),
                abs(math.atan2(gy, gx)),
                0.0,
                dt,
                dx,
                dy,
                math.hypot(dx * 1.05, dy * 0.68),
            )
            history.append((ids[j], code[j], features))
        return j, x, y

    if windows is not None:
        for q, window in zip(queries.itertuples(), windows, strict=True):
            history = []
            tail = None
            for j in window[window >= 0]:
                tail = append(j, tail, history)
            yield q.Index, history[-40:]
        return

    cursor, state, history = 0, None, []
    for row in queries.sort_values(["period", "sec"], kind="stable").itertuples():
        t = row.period * 10000 + row.sec
        cutoff = times.searchsorted(t - 2)
        while cursor < cutoff:
            state = append(cursor, state, history)
            cursor += 1
        permanent = len(history)
        branch = state
        if not lag:
            for j in range(cursor, times.searchsorted(t)):
                if near[j]:
                    branch = append(j, branch, history)
        yield row.Index, history[-40:]
        del history[permanent:]


def build(model, runs, view, dest):
    events = pd.read_parquet(model / "events_in.parquet")
    q = pd.read_parquet(model / "targets_meta.parquet")
    with np.load(runs / f"{view}.npz") as f:
        np.testing.assert_array_equal(q.event_id, f["event"])
        reachable = f["slot"] >= 0
    n = len(q)
    cat = np.zeros((n, 40), np.uint8)
    cont = np.zeros((n, 40, 10), np.float32)
    source = np.full((n, 40), -1, np.int32)
    fragment = np.full((n, 32), -1, np.int32)
    streams = dict(tuple(events.groupby("match_id", sort=False)))
    for (mid, team), queries in q.groupby(["match_id", "team_id"], sort=False):
        e = streams[mid]
        w, _, _ = visible_window(
            e, team, queries.period.to_numpy(), queries.sec.to_numpy(), view == "lag"
        )
        fragment[queries.index] = np.where(w >= 0, e.event_id.to_numpy()[w], -1)
        for i, h in native_window(e, queries, team, view == "lag"):
            if h:
                src, act, feat = zip(*h)
                source[i, -len(h) :], cat[i, -len(h) :], cont[i, -len(h) :] = (
                    src,
                    act,
                    feat,
                )
    e = events.set_index(["match_id", "event_id"]).loc[
        pd.MultiIndex.from_frame(q[["match_id", "event_id"]])
    ]
    assert e.xy_valid.to_numpy()[reachable].all()
    query = np.column_stack((q.period, q.sec / 3600)).astype(np.float32)
    np.savez(
        dest,
        event=q.event_id,
        cat=cat,
        cont=cont,
        source=source,
        fragment=fragment,
        query=query,
        xy=e[["x", "y"]].to_numpy(np.float32) / 100,
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "runs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for view in ("main", "lag"):
        build(args.model, args.runs, view, args.out / f"{view}.npz")
        print("built", view, flush=True)
