"""Materialize chronological unknown-time queries and the native and equal-source histories."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from build import ACTIONS, ACTION_OF, inputs, preceding
from build_direction import history as direction_history, visible_window
from train_pass_direction_heads import profiles
from build_encoder_pilot import targets, prefix, make_bank, read_stream
from build_seq2event import native_window as seq_window
from build_nmstpp import native_window as nm_window, zones
from build_fragments import fragments
from build_lem_transfer import encode


def summaries(game, q, team, roster, window, matched):
    time = game.sec.to_numpy()
    person = game.player_id.to_numpy()
    region = game.start_zone.to_numpy()
    codes = pd.MultiIndex.from_frame(game[["event_name", "sub_event_name"]]).map(
        ACTION_OF
    )
    action = pd.Index(ACTIONS).get_indexer(codes)
    out = np.zeros((*roster.shape, 22), np.float16)
    for p in np.unique(roster[roster > 0]):
        row, slot = np.where(roster == p)
        if matched:
            history = window[row]
            valid = (history >= 0) & (person[history] == p) & (action[history] >= 0)
        else:
            ix = np.flatnonzero(
                (person == p) & (game.team_id.to_numpy() == team) & (action >= 0)
            )
            # Eligible own actions are visible immediately in main and with the embargo in lag.
            history = preceding(ix, time, q.sec.to_numpy()[row] - q.embargo.iloc[0])
            valid = history >= 0
        n = valid.sum(1)
        for j in range(9):
            out[row, slot, j] = ((region[history] == j) & valid).sum(1) / n.clip(min=1)
        for j in range(10):
            out[row, slot, 9 + j] = ((action[history] == j) & valid).sum(1) / n.clip(
                min=1
            )
        pos = np.where(valid, history, -1).max(1)
        out[row, slot, 19] = n / 32
        out[row, slot, 20] = np.where(
            n, np.log1p((q.sec.to_numpy()[row] - time[pos]).clip(0, 3600)) / 8, 1
        )
        out[row, slot, 21] = np.where(n, (region[pos] + 1) / 10, 0)
    return out


def build(a):
    base = pd.read_parquet(a.data / "model/matches.parquet").sort_values(
        ["date", "kickoff", "match_id"]
    )
    assert base.block.value_counts().to_dict() == {
        "model_train": 266,
        "model_validation": 57,
    }
    mids = base.match_id.tolist()
    assert list(base.block[:266].unique()) == ["model_train"]
    assert all(base.date.iloc[i - 1] < base.date.iloc[i] for i in (70, 88, 199, 266))
    stream, roster, subs = read_stream(
        a.data, a.raw / "events/events_England.json", mids
    )
    ids = np.unique(np.r_[0, stream.player_id, roster.player_id])
    home = {
        m["wyId"]: next(
            int(k) for k, t in m["teamsData"].items() if t["side"] == "home"
        )
        for m in json.loads((a.raw / "matches/matches_England.json").read_text())
        if m["wyId"] in set(mids)
    }
    dest = a.out / a.track / a.view
    dest.mkdir(parents=True, exist_ok=False)
    conf = SimpleNamespace(
        out=dest, data=a.data, players=a.raw / "entities/players.json"
    )
    for n in (70, 88, 199, 266):
        make_bank(conf, mids[:n], ids, stream, f"bank{n}.npz")
        with np.load(dest / f"bank{n}.npz") as b:
            groups = b["group"]
        past = pd.read_parquet(
            a.data / "actions.parquet",
            filters=[("match_id", "in", mids[:n]), ("action", "=", "short_pass")],
        )
        past = past.loc[past.player_id.gt(0)].copy()
        labels = stream.set_index("event_id").loc[past.event_id]
        assert labels.label13.isin([0, 10, 11, 12]).all()
        direction = np.searchsorted([0, 10, 11, 12], labels.label13)
        length = np.hypot((past.end_x - past.x) * 1.05, (past.end_y - past.y) * 0.68)
        bins = np.where(
            direction == 3,
            9,
            3 * direction + np.searchsorted([10.0, 20.0], length, side="right"),
        )
        pid = np.searchsorted(ids, past.player_id)
        role, person = profiles(
            pid, groups[pid], labels.start_zone.to_numpy(), bins, len(ids)
        )
        np.save(dest / f"role_direction{n}.npy", role[groups])
        np.save(dest / f"direction{n}.npy", person[np.arange(len(ids)), groups])
    materialize(a.track, a.view, dest, mids, stream, roster, subs, ids, home, 0)


def materialize(track, view, dest, mids, stream, roster, subs, ids, home, start):
    stream["direction"] = (
        stream.label13.map({0: 1, 10: 2, 11: 3, 12: 4}).fillna(0).astype("uint8")
    )
    games = stream.groupby("match_id").indices
    for j, mid in enumerate(mids, start):
        full = stream.iloc[games[mid]].reset_index(drop=True)
        parts = []
        for team in sorted(full.team_id.unique()):
            queries = targets(full, team)
            r = roster.loc[(roster.match_id == mid) & (roster.team_id == team)]
            s = subs.loc[(subs.match_id == mid) & (subs.team_id == team)]
            lag = view == "lag"
            for period, q in queries.groupby("period"):
                q = q.reset_index(drop=True)
                game = full.loc[full.period == period].reset_index(drop=True)
                x = prefix(full, q, r, s, lag, ids)
                w, _, _ = visible_window(
                    game, team, q.period.to_numpy(), q.sec.to_numpy(), lag
                )
                candidate = ids[x["roster"]]
                dr, _ = direction_history(
                    game, team, q.period.to_numpy(), q.sec.to_numpy(), candidate, lag
                )
                x["strict"] = dr["strict"]
                assert not x["strict"][:, -1].any()
                q["embargo"] = 2 if lag else 0
                x["hist"] = summaries(game, q, team, candidate, w, track == "equal")
                frag, _ = fragments(
                    game, team, q.period.to_numpy(), q.sec.to_numpy(), candidate, lag
                )
                for k in ("local", "suffix", "marker", "center", "visible"):
                    x[k] = frag[k]
                x["history"], x["state"], source = encode(game, q, team, home[mid], lag)
                assert np.array_equal(
                    source[:, ::-1], np.where(w >= 0, game.event_id.to_numpy()[w], -1)
                )
                windows = w if track == "equal" else None
                n = len(q)
                for name, width in [("seq", 10), ("nm", 6)]:
                    cat = np.zeros((n, 40), np.uint8)
                    cont = np.zeros((n, 40, width), np.float32)
                    src = np.full((n, 40), -1, np.int32)
                    native = seq_window if name == "seq" else nm_window
                    area = np.zeros((n, 40), np.uint8)
                    ctx = np.zeros((n, 5), np.float32)
                    for rec in native(game, q, team, lag, windows):
                        i, h = rec[:2]
                        if name == "nm":
                            ctx[i] = rec[2]
                        if h:
                            pos = slice(-len(h), None)
                            cols = list(zip(*h))
                            src[i, pos], cat[i, pos], cont[i, pos] = (
                                cols[0],
                                cols[1],
                                cols[-1],
                            )
                            if name == "nm":
                                area[i, pos] = cols[2]
                    if windows is not None:
                        allowed = source[:, ::-1]
                        for k in range(40):
                            assert (
                                (src[:, k] < 0) | (src[:, k, None] == allowed).any(1)
                            ).all()
                    x[name + "_cat"], x[name + "_cont"], x[name + "_valid"] = (
                        cat,
                        cont,
                        src >= 0,
                    )
                    if name == "nm":
                        x["nm_area"], x["nm_query"] = area, ctx
                x["seq_query"] = np.column_stack((q.period, q.sec / 3600)).astype("f")
                lookup = game.set_index("event_id").reindex(q.target_id)
                xy = lookup[["x", "y"]].fillna(0).to_numpy()
                ok = lookup.xy_valid.eq(True).to_numpy()
                x["xy"] = np.where(ok[:, None], xy, -1).astype("f")
                x["zone20"] = np.where(ok, zones(xy), -1).astype("int8")
                mark = (candidate == q.executor.to_numpy()[:, None]) & (candidate > 0)
                x["slot"] = np.where(mark.any(1), mark.argmax(1), -1).astype("int8")
                for k in (
                    "action",
                    "zone",
                    "target_id",
                    "wait",
                    "observed",
                    "tied",
                    "sec",
                    "period",
                ):
                    x[k] = q[k].to_numpy()
                x["team"] = np.full(n, team, np.int32)
                parts.append(x)
        np.savez(
            dest / f"{j:03}.npz",
            **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]},
        )
        if j % 30 == 0:
            print(j, mid, flush=True)
    np.save(dest / "matches.npy", mids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "raw", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--track", choices=["native", "equal"], required=True)
    p.add_argument("--view", choices=["main", "lag"], required=True)
    build(p.parse_args())
