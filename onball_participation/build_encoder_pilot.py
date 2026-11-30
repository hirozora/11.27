"""Build unknown-time, same-team queries inside the original training block only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build import ACTION13_NAMES, ACTION_OF, GROUP_OF, GROUPS, inputs, target_action13
from build_candidates import role_index
from build_direction import visible_window
from train_events import center_log, role_prior


def targets(stream, team):
    rows = []
    for period, half in stream.loc[stream.team_id.eq(team) & stream.eligible].groupby("period"):
        half = half.loc[half.sec.lt(2700)]
        times, first, counts = np.unique(half.sec, return_index=True, return_counts=True)
        trigger = times[times + 2 < 2700]
        anchor = trigger + 2
        following = np.searchsorted(times, anchor, side="right")
        observed = following < len(times)
        index = following.clip(max=len(times) - 1)
        label = half.iloc[first[index]]
        unique = observed & (counts[index] == 1)
        rows.append(pd.DataFrame(dict(
            period=period, team_id=team, sec=anchor + 1e-7, clock=2700 * period + anchor + 1e-7,
            observed=observed, tied=observed & ~unique, wait=np.where(observed, times[index], 2700) - anchor,
            action=np.where(unique, label.label13, -1), zone=np.where(unique, label.start_zone, -1),
            executor=np.where(unique, label.player_id, 0), target_id=np.where(unique, label.event_id, 0),
        )))
    return pd.concat(rows, ignore_index=True)


def prefix(stream, query, roster, subs, lag, ids):
    q = query[["team_id", "period", "sec", "clock"]]
    x = inputs(stream, q, roster, subs, lag)
    win, times, _ = visible_window(stream, q.team_id.iloc[0], q.period.to_numpy(), q.sec.to_numpy(), lag)
    valid = (win >= 0) & (stream.period.to_numpy()[win] == q.period.to_numpy()[:, None])
    assert (valid.sum(1) > 0).all()
    qt = 10000 * q.period.to_numpy() + q.sec.to_numpy()
    age = np.where(valid, qt[:, None] - times[win], 0)
    assert (age[valid] > 0).all()
    if lag:
        assert (age[valid] > 2).all()
    different = valid & (np.arange(32) == 0)
    different[:, 1:] = valid[:, 1:] & (~valid[:, :-1] | (times[win[:, 1:]] != times[win[:, :-1]]))
    rank = different.cumsum(1)
    return dict(
        context=x["context"], token=np.where(valid, x["token"], 0).astype(np.uint8),
        area=np.where(valid, x["wzone"], 9).astype(np.uint8),
        actor=np.where(valid, np.searchsorted(ids, stream.player_id.to_numpy()[win]), 0).astype(np.int16),
        age=age.astype(np.float32), rank=rank.astype(np.uint8),
        roster=np.searchsorted(ids, x["player"]).astype(np.int16),
    )


def make_bank(a, early, ids, labels, filename="bank.npz"):
    pm = pd.read_parquet(a.data / "player_match.parquet", filters=[("match_id", "in", early)],
                         columns=["player_id", "dx", "mean_y", "n_events"]).dropna(subset=["dx"])
    pm["xsum"], pm["ysum"] = pm.dx * pm.n_events, pm.mean_y * pm.n_events
    total = pm.groupby("player_id")[["n_events", "xsum", "ysum"]].sum()
    roles = json.loads((a.data / "model/summary.json").read_text())["roles"]
    code = role_index(total.xsum / total.n_events, total.ysum / total.n_events, roles)
    group = np.full(len(ids), len(GROUPS), np.uint8)
    group[np.searchsorted(ids, total.index)] = [GROUPS.index(GROUP_OF[roles[j]]) for j in code]
    keepers = [p["wyId"] for p in json.loads(a.players.read_text()) if p["role"]["code2"] == "GK"]
    group[np.isin(ids, keepers)] = GROUPS.index("GK")
    rows = labels.loc[labels.match_id.isin(early) & labels.eligible & labels.player_id.gt(0)
                      & labels.label13.ge(0) & labels.start_zone.ge(0)]
    player = np.searchsorted(ids, rows.player_id)
    counts = np.zeros((len(ids), 9, 13), dtype=int)
    by_role = np.zeros((len(GROUPS) + 1, 9, 13), dtype=int)
    np.add.at(counts, (player, rows.start_zone, rows.label13), 1)
    np.add.at(by_role, (group[player], rows.start_zone, rows.label13), 1)
    prior = role_prior(by_role)
    personal = (counts + 50 * prior[group]) / (counts.sum(-1, keepdims=True) + 50)
    np.savez(a.out / filename, profile=center_log(personal), role_profile=center_log(prior[group]), group=group,
             ids=ids, action_names=ACTION13_NAMES)


def read_stream(data, raw_events, mids):
    filters = [("match_id", "in", mids)]
    stream = pd.read_parquet(data / "model/events_in.parquet", filters=filters).sort_values(["match_id", "period", "sec", "seq"])
    roster = pd.read_parquet(data / "onpitch.parquet", filters=filters)
    subs = pd.read_parquet(data / "model/substitutions.parquet", filters=filters)
    return label_stream(stream, raw_events, mids), roster, subs


def label_stream(stream, raw_events, mids):
    coarse = pd.MultiIndex.from_frame(stream[["event_name", "sub_event_name"]]).map(ACTION_OF)
    stream["eligible"] = coarse.notna()
    label = pd.Series(coarse, index=stream.index).map({name: j for j, name in enumerate(ACTION13_NAMES)})
    # Direction is a label-only join. Keep every eligible pass even when the vendor omitted its actor.
    members = set(mids)
    passes = []
    with raw_events.open() as infile:
        raw = json.load(infile)
    for event in raw:
        if event["matchId"] in members and event["subEventName"] == "Simple pass":
            start, end = event["positions"]
            passes.append((event["id"], "short_pass", start["x"], start["y"], end["x"], end["y"]))
    del raw
    labels = pd.DataFrame(passes, columns=["event_id", "action", "x", "y", "end_x", "end_y"])
    coded = pd.Series(target_action13(labels, labels), index=labels.event_id.to_numpy())
    assert coded.index.is_unique
    stream["label13"] = stream.event_id.map(coded).fillna(label).fillna(-1).astype(int)
    assert np.array_equal(stream.label13.ge(0), stream.eligible)
    xy = stream[["x", "y"]].to_numpy()
    stream["start_zone"] = np.where(stream.xy_valid, np.minimum(xy * 3 / 100, 2).astype(int) @ [3, 1], -1)
    stream["player_id"] = stream.player_id.fillna(0).astype(int)
    return stream


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    matches = pd.read_parquet(a.data / "model/matches.parquet", filters=[("block", "=", "model_train")])
    matches = matches.sort_values(["date", "kickoff", "match_id"]).reset_index(drop=True)
    assert len(matches) == 266 and all(matches.date[i-1] < matches.date[i] for i in (88, 199))
    mids = matches.match_id.to_list()
    filters = [("match_id", "in", mids)]
    stream, roster, subs = read_stream(a.data, a.raw_events, mids)
    ids = np.unique(np.r_[0, stream.player_id, roster.player_id])
    assert ids[0] == 0 and len(ids) < 32768
    if a.view == "main":
        make_bank(a, mids[:88], ids, stream)
    lookup = stream.groupby("match_id").indices
    parts = []
    for j, mid in enumerate(mids):
        game = stream.iloc[lookup[mid]].reset_index(drop=True)
        for team in np.unique(game.team_id):
            q = targets(game, team)
            r = roster.loc[roster.match_id.eq(mid) & roster.team_id.eq(team)]
            s = subs.loc[subs.match_id.eq(mid) & subs.team_id.eq(team)]
            x = prefix(game, q, r, s, a.view == "lag", ids)
            if j == 0:
                # Strip future and embargoed records for one fixed query. Keep the original candidate rules.
                probe = len(q) // 3
                t = q.iloc[probe]
                before = (game.period < t.period) | ((game.period == t.period) & (game.sec < t.sec))
                if a.view == "lag":
                    before &= (game.period < t.period) | (game.sec < t.sec - 2)
                check = prefix(game.loc[before].reset_index(drop=True), q.iloc[[probe]], r, s, a.view == "lag", ids)
                for key in x:
                    np.testing.assert_array_equal(x[key][probe], check[key][0])
            mark = (x["roster"] == np.searchsorted(ids, q.executor.to_numpy())[:, None]) & (q.executor.to_numpy()[:, None] > 0)
            x.update(slot=np.where(mark.any(1), mark.argmax(1), -1).astype(np.int8),
                     match=np.full(len(q), mid, np.int32), fold=np.full(len(q), (j >= 88) + int(j >= 199), np.uint8),
                     team=np.full(len(q), team, np.int32), period=q.period.to_numpy(np.uint8), sec=q.sec.to_numpy(),
                     wait=q.wait.to_numpy(), observed=q.observed.to_numpy(), tied=q.tied.to_numpy(),
                     action=q.action.to_numpy(np.int8), zone=q.zone.to_numpy(np.int8), target_id=q.target_id.to_numpy())
            parts.append(x)
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    assert (data["wait"][data["observed"]] > 1e-7).all() and (data["wait"] > 0).all()
    for fold in range(3):
        take = data["fold"] == fold
        print(a.view, fold, len(np.unique(data["match"][take])), int(take.sum()), int(data["observed"][take].sum()),
              int((data["action"][take] >= 0).sum()), flush=True)
    np.savez(a.out / f"{a.view}.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--raw-events", type=Path, required=True)
    parser.add_argument("--players", type=Path, required=True)
    parser.add_argument("--view", choices=["main", "lag"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
