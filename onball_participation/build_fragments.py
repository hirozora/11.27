"""Build query-visible three-record fragments. Index zero is the unknown/padding step."""


import numpy as np
import pandas as pd

from build import ACTION_OF, VOCAB
from build_direction import visible_window


def fragments(stream, team, period, sec, roster, lag):
    w, times, own = visible_window(stream, team, period, sec, lag)
    used = w >= 0
    valid = used & (stream.period.to_numpy()[w] == period[:, None])
    ts = times[w]
    tied = np.zeros_like(valid)
    eq = valid[:, 1:] & valid[:, :-1] & (ts[:, 1:] == ts[:, :-1])
    tied[:, 1:] |= eq
    tied[:, :-1] |= eq
    single = valid & ~tied
    edge = single[:, 1:] & single[:, :-1] & (ts[:, 1:] > ts[:, :-1])
    index = np.broadcast_to(np.arange(1, 33), w.shape)
    left, right = np.zeros_like(w), np.zeros_like(w)
    left[:, 1:] = np.where(edge, index[:, :-1], 0)
    right[:, :-1] = np.where(edge, index[:, 1:], 0)
    local = np.stack((left, np.where(valid, index, 0), right), -1)
    suffix = np.where(single[:, -3:], index[:, -3:], 0)
    pid = stream.player_id.to_numpy()[w]
    hits = (pid[:, :, None] == roster[:, None, :]) & (pid[:, :, None] > 0)
    marker = np.where(valid & own[w] & hits.any(-1), hits.argmax(-1), -1)
    sub = pd.Index(VOCAB["sub_event_name"]).get_indexer(stream.sub_event_name)
    assert (sub >= 0).all()
    token = 1 + sub[w] + len(VOCAB["sub_event_name"]) * (~own[w])
    center = pd.MultiIndex.from_frame(stream[["event_name", "sub_event_name"]]).isin(
        list(ACTION_OF)
    )
    simple = 1 + VOCAB["sub_event_name"].index("Simple pass")
    ab = (
        edge[:, -1]
        & (token[:, -2:] == simple).all(1)
        & (marker[:, -2:] >= 0).all(1)
        & (marker[:, -2] != marker[:, -1])
    )
    return dict(
        local=local.astype("uint8"),
        suffix=suffix.astype("uint8"),
        actor=np.where(valid, pid, 0).astype("int32"),
        marker=marker.astype("int8"),
        center=(valid & center[w] & (marker >= 0)),
        visible=valid.any(1),
        seconds=np.where(valid, period[:, None] * 10000 + sec[:, None] - ts, 0).astype(
            "float32"
        ),
        ab=ab,
    ), np.where(used, token, 0)


def build(model, runs, view, dest):
    e = pd.read_parquet(model / "events_in.parquet")
    q = pd.read_parquet(model / "targets_meta.parquet")
    streams = dict(tuple(e.groupby("match_id", sort=False)))
    with np.load(runs / f"{view}.npz") as f:
        roster, token = f["player"], f["token"]
        np.testing.assert_array_equal(q.event_id, f["event"])
    result = {}
    for (mid, team), g in q.groupby(["match_id", "team_id"], sort=False):
        ix = g.index.to_numpy()
        fields, replay = fragments(
            streams[mid],
            team,
            g.period.to_numpy(),
            g.sec.to_numpy(),
            roster[ix],
            view == "lag",
        )
        np.testing.assert_array_equal(replay, token[ix])
        for key, arr in fields.items():
            if key not in result:
                result[key] = np.empty((len(q), *arr.shape[1:]), arr.dtype)
            result[key][ix] = arr
    np.savez(dest, event=q.event_id, **result)
