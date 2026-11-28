"""Construct match-prefix spatial features for each candidate in the archived roster."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from build import ACTION_OF, GROUP_OF, GROUPS, ON_BALL


def counts():
    return defaultdict(lambda: np.zeros(9))


def prior(count, parent):
    return (count + 50 * parent) / (count.sum() + 50)


def window_stats(times, observations, ids, pid, usual, lower, cutoff):
    """Counts and deviations in [lower, cutoff), excluding the candidate from peers."""

    def interval(values):
        prefix = np.vstack((np.zeros(9), values.cumsum(0)))
        hi = times.searchsorted(cutoff)
        lo = np.minimum(times.searchsorted(lower), hi)
        return prefix[hi] - prefix[lo]

    own = ids == pid
    here = interval(observations * own[:, None])
    away = interval(observations * (~own)[:, None])
    n, m = here.sum(1, keepdims=True), away.sum(1, keepdims=True)
    expected = np.array([usual[j] for j in ids]).reshape(-1, 9)
    team = interval((observations - expected) * (~own)[:, None]) / (m + 10)
    raw = here / np.maximum(n, 1) - usual[pid] - team
    raw[(n[:, 0] == 0) | (m[:, 0] == 0)] = 0
    return np.column_stack((team, raw, n, m))


def build(root, archive, view, out, *, prefix=None, following=None):
    def read(name):
        return pd.read_parquet(root / "model" / (name + ".parquet"))

    matches = read("matches")
    events = read("events_in")
    meta = read("targets_meta").set_index(
        ["match_id", "event_id"], verify_integrity=True
    )
    subs = read("substitutions")
    roles = json.loads((root / "model/summary.json").read_text())["roles"]
    hist = read("history")
    if prefix is not None:
        from build_model_data import history

        matches = matches[matches.match_id.isin(np.r_[prefix, following])].copy()
        matches["block"] = np.where(matches.match_id.isin(prefix), "model_train", "model_validation")
        later = hist[hist.match_id.isin(following)][["match_id", "player_id"]]
        frozen = history(later, pd.read_parquet(root / "player_match.parquet"), matches, roles,
                         set(hist.loc[hist.is_gk, "player_id"]))
        hist = pd.concat([hist[hist.match_id.isin(prefix)], frozen])
    group = {
        (r.match_id, r.player_id): (
            GROUPS.index(GROUP_OF[roles[r.prior_role]]) if r.prior_role >= 0 else 7
        )
        for r in hist.itertuples()
    }
    with np.load(archive) as f:
        match, event, players, groups = (
            f[k] for k in ("match", "event", "player", "group")
        )
    if prefix is not None:
        fold_rows = np.flatnonzero(np.isin(match, following))
        match, event, players = match[fold_rows], event[fold_rows], players[fold_rows]
        groups = np.full(players.shape, 7, np.uint8)
        for mid in following:
            ix = np.flatnonzero(match == mid)
            ids, inv = np.unique(players[ix], return_inverse=True)
            groups[ix] = np.array([group.get((mid, pid), 7) for pid in ids])[inv].reshape(players[ix].shape)
    q = meta.loc[pd.MultiIndex.from_arrays([match, event])].reset_index()
    event_groups = events.groupby("match_id").indices
    query_groups = q.groupby(["match_id", "team_id"]).indices
    out.mkdir(parents=True, exist_ok=False)
    feats = {
        w: np.lib.format.open_memmap(
            out / (w + ".npy"), mode="w+", dtype="float32", shape=(*players.shape, 38)
        )
        for w in (("match", "recent") if prefix is None else ("match",))
    }
    league, role, person, club, club_person = (
        np.zeros(9),
        counts(),
        counts(),
        counts(),
        counts(),
    )
    for _, games in matches.groupby("date", sort=True):
        updates = []
        for game in games.itertuples():
            mid = game.match_id
            e = events.iloc[event_groups[mid]]
            for team, records in e.groupby("team_id"):
                ix = query_groups.get((mid, team))
                if ix is None and (prefix is None or game.block != "model_train"):
                    continue
                t = records.period.to_numpy() * 10000 + records.sec.to_numpy()
                order = np.argsort(t, kind="stable")
                t, records = t[order], records.iloc[order]
                ball = (
                    records.event_name.isin(ON_BALL).to_numpy()
                    | (records.sub_event_name == "Ground attacking duel").to_numpy()
                )
                ids = records.player_id.to_numpy()
                take = np.fromiter(
                    (
                        k in ACTION_OF
                        for k in zip(records.event_name, records.sub_event_name)
                    ),
                    bool,
                )
                take &= records.xy_valid.to_numpy() & (ids > 0)
                loc = np.minimum(
                    (records.loc[take, ["x", "y"]].to_numpy() * 3 / 100).astype(int), 2
                ) @ [3, 1]
                obs = np.eye(9)[loc]
                if game.block == "model_train":
                    for pid in np.unique(ids[take]):
                        updates.append(
                            (
                                team,
                                group.get((mid, pid), 7),
                                pid,
                                obs[ids[take] == pid].sum(0),
                            )
                        )
                if ix is None:
                    continue
                typical, club_shift = {}, {}
                for pid in np.union1d(ids[take], players[ix].ravel()):
                    g = group.get((mid, pid), 7)
                    pool = (league + 1) / (league.sum() + 9)
                    base = prior(role[g], pool) if g != 7 else pool
                    typical[pid] = prior(person[pid], base)
                    peers = club[team, g] - club_person[team, g, pid]
                    club_shift[pid] = (
                        prior(peers, base) - base if g != 7 else np.zeros(9)
                    )
                incoming = subs[(subs.match_id == mid) & (subs.team_id == team)]
                minutes = dict(zip(incoming.player_in, incoming.minute))
                for pid in np.unique(players[ix]):
                    if not pid:
                        continue
                    row, slot = np.where(players[ix] == pid)
                    rows = ix[row]
                    assert (groups[rows, slot] == group.get((mid, pid), 7)).all()
                    queries = q.iloc[rows]
                    clock = queries.period.to_numpy() * 10000 + queries.sec.to_numpy()
                    cutoff = clock - (2 if view == "lag" else 0)
                    start = np.zeros_like(clock)
                    if pid in minutes:
                        admin = (minutes[pid] + 1) * 60
                        admin_t = admin if admin <= 2700 else 10000 + admin - 2700
                        early = t[ids == pid]
                        own = t[(ids == pid) & ball]
                        start = np.where(
                            queries.clock.to_numpy() >= admin, admin_t, np.inf
                        )
                        if len(early):
                            start = np.minimum(
                                start, np.where(early[0] < clock - 2, early[0], np.inf)
                            )
                        if view == "main" and len(own):
                            start = np.minimum(
                                start, np.where(own[0] < clock, own[0], np.inf)
                            )
                        assert np.isfinite(start).all()
                    for w, dest in feats.items():
                        lower = (
                            start
                            if w == "match"
                            else np.maximum.reduce(
                                (start, clock - 900, queries.period.to_numpy() * 10000)
                            )
                        )
                        values = window_stats(
                            t[take], obs, ids[take], pid, typical, lower, cutoff
                        )
                        dest[rows, slot, :9] = typical[pid]
                        dest[rows, slot, 9:18] = club_shift[pid]
                        dest[rows, slot, 18:] = values
        for team, g, pid, c in updates:
            league += c
            role[g] += c
            person[pid] += c
            club[team, g] += c
            club_person[team, g, pid] += c
    for f in feats.values():
        f.flush()
    extra = {} if prefix is None else {"rows": fold_rows, "group": groups}
    np.savez(out / "keys.npz", match=match, event=event, player=players, **extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--view", choices=("main", "lag"), required=True)
    a = p.parse_args()
    build(a.root, a.archive, a.view, a.out)
