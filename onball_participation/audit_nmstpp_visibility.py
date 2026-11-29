"""Audit archived histories, roster membership, temporal splits and suspect-event subsets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from build import ON_BALL, inputs
from build_fragments import fragments
from build_model_data import PLACEHOLDER_SUBEVENTS
from build_nmstpp import UNKNOWN_ZONE, native_window
from evaluate import SEEDS, contrast
from train_residual_actions import split_rows


def raw_check(raw, events, matches):
    """Compare every allowlisted event to its own raw record, retaining directions for auditing."""
    assert events.event_id.is_unique
    row = dict(zip(events.event_id, range(len(events))))
    members = set(matches.match_id)
    direction = np.zeros(len(events), np.uint8)
    cards, rows = {}, []
    for e in json.loads((raw / "events/events_England.json").read_text()):
        mid = e["matchId"]
        if mid not in members:
            continue
        i = row[e["id"]]
        valid = bool(e["positions"]) and e["subEventId"] not in PLACEHOLDER_SUBEVENTS
        start = e["positions"][0] if valid else {"x": 0, "y": 0}
        half = {"1H": 0, "2H": 1}[e["matchPeriod"]]
        rows.append(
            (
                e["id"],
                mid,
                half,
                e["eventSec"],
                e["teamId"],
                e["playerId"],
                e["eventName"],
                e["subEventName"],
                start["x"],
                start["y"],
                valid,
            )
        )
        if e["subEventName"] == "Simple pass":
            end = e["positions"][1]
            dx, dy = (end["x"] - start["x"]) * 105, (end["y"] - start["y"]) * 68
            direction[i] = (
                4
                if dx == dy == 0
                else 1 if dx >= abs(dy) else 2 if -dx >= abs(dy) else 3
            )
        if any(tag["id"] in (1701, 1703) for tag in e["tags"]):
            key = mid, e["teamId"], e["playerId"]
            when = half * 10000 + e["eventSec"]
            cards[key] = min(cards.get(key, when), when)
    raw_frame = pd.DataFrame(
        rows,
        columns=[
            "event_id",
            "match_id",
            "period",
            "sec",
            "team_id",
            "player_id",
            "event_name",
            "sub_event_name",
            "x",
            "y",
            "xy_valid",
        ],
    )
    assert len(rows) == len(events) and raw_frame.event_id.is_unique
    raw_frame = raw_frame.set_index("event_id").loc[events.event_id]
    for col in raw_frame.columns:
        np.testing.assert_array_equal(raw_frame[col], events[col])
    formations = {
        (m["wyId"], int(team)): v["formation"]
        for m in json.loads((raw / "matches/matches_England.json").read_text())
        if m["wyId"] in members
        for team, v in m["teamsData"].items()
    }
    return direction, cards, formations


def prospective_roster(formation, e, q, allowed, own, cards):
    """Begin with the announced XI; apply visible changes, never start from eventual participants."""
    starters = {p["playerId"] for p in formation["lineup"]} - {0}
    subs = formation["substitutions"]
    changes = [] if subs == "null" else subs
    players = np.array(
        sorted(starters | {s["playerIn"] for s in changes if s["playerIn"]})
    )
    active = np.broadcast_to(
        np.isin(players, list(starters)), (len(q), len(players))
    ).copy()
    early = np.zeros(len(q), bool)
    for s in changes:
        clock = q.clock.to_numpy() >= (s["minute"] + 1) * 60
        incoming = s["playerIn"]
        observed = (
            allowed[:, (e.player_id.to_numpy() == incoming) & own].any(1)
            if incoming
            else np.zeros(len(q), bool)
        )
        early |= observed & ~clock
        changed = observed | clock
        if incoming:
            active[changed, np.searchsorted(players, incoming)] = True
        if s["playerOut"] in players:
            active[changed, np.searchsorted(players, s["playerOut"])] = False
    for k, p in enumerate(players):
        card = cards.get((q.match_id.iloc[0], q.team_id.iloc[0], p))
        if card is not None:
            active[:, k] &= q.period.to_numpy() * 10000 + q.sec.to_numpy() - 2 <= card
    out = np.zeros((len(q), 11), np.int64)
    i, j = np.nonzero(active)
    out[i, active.cumsum(1)[i, j] - 1] = players[j]
    return out, early


def sensitivity(root, view, masks, ref):
    result = {}
    for name, mask in masks.items():
        loss = {}
        correct = {}
        for seed in SEEDS:
            folder = root / f"{view}_{seed}"
            for arm in ("A", "Bgroup", "B", "shared", "D"):
                pfile = (
                    root / "directions" / folder.name / "role.npz"
                    if arm == "D"
                    else folder / f"{arm}_development.npz"
                )
                with np.load(pfile) as f:
                    for k, v in zip(("match", "event", "action"), ref):
                        np.testing.assert_array_equal(f[k], v)
                    y = ref[2][mask]
                    p = f["predicted"][mask]
                    loss.setdefault(arm, []).append(
                        -np.log(p[np.arange(len(y)), y].astype(float))
                    )
                    if arm in ("A", "D"):
                        correct.setdefault(arm, []).append(
                            (p.argmax(-1) == y).astype(float)
                        )
        effects = {}
        for l, r in (("A", "D"), ("Bgroup", "B"), ("B", "shared"), ("shared", "D")):
            effects[l + "_" + r] = contrast(
                np.asarray(loss[l]) - np.asarray(loss[r]), ref[0][mask], SEEDS[0]
            )
        accuracy = contrast(
            np.asarray(correct["D"]) - np.asarray(correct["A"]), ref[0][mask], SEEDS[0]
        )
        result[name] = dict(
            targets=int(mask.sum()), effects=effects, A_D_accuracy=accuracy
        )
    return result


def check_view(a, view, e_all, meta, matches, pairs, cards, formations):
    lag = view == "lag"
    nm, seq = a.runs / "nmstpp_transfer", a.runs / "seq2event_transfer"

    def arrays(path, names):
        with np.load(path) as f:
            np.testing.assert_array_equal(f["event"], meta.event_id)
            return {k: f[k] for k in names.split()}

    base = arrays(
        a.runs / f"{view}.npz",
        "token wzone age context hist player group slot val zone action13",
    )
    dr = arrays(a.runs / "direction/inputs" / f"{view}.npz", "marker strict previous")
    frag = arrays(
        a.runs / "player_fragments" / f"{view}.npz",
        "actor center marker seconds local suffix visible",
    )
    seqsrc = arrays(seq / f"{view}.npz", "source fragment")
    native = arrays(nm / f"{view}.npz", "source cat area cont query")
    val = base["val"]
    reach = base["slot"] >= 0
    np.testing.assert_array_equal(val, meta.block == "model_validation")
    flags = {
        k: np.zeros(len(meta), bool)
        for k in (
            "listed_coincidence",
            "mirror_duel",
            "near_opponent",
            "same_player_same_spot",
            "early_sub",
            "quiet4",
        )
    }
    flags["listed_coincidence"][:] = meta.event_id.isin(pairs.target_event_id)
    split = split_rows(
        meta.match_id.map(matches.set_index("match_id").date).to_numpy(),
        val,
        base["slot"],
    )
    block_stats = []
    for n, train, later in (
        (88, split[1], np.setdiff1d(split[3], split[1])),
        (199, split[3], np.setdiff1d(split[4], split[3])),
        (266, split[4], split[5]),
    ):
        days = meta.match_id.map(matches.set_index("match_id").date).to_numpy()
        assert (
            set(meta.match_id.iloc[train]).isdisjoint(meta.match_id.iloc[later])
            and days[train].max() < days[later].min()
        )
        for seed in SEEDS:
            name = f"{view}_{seed}"
            with np.load(nm / name / str(n) / "inputs.npz") as h, np.load(
                seq / name / str(n) / "inputs.npz"
            ) as parent:
                for k in ("joint", "group", "player", "rows", "event", "match"):
                    np.testing.assert_array_equal(h[k], parent[k])
                np.testing.assert_array_equal(h["rows"], later)
                np.testing.assert_array_equal(h["event"], meta.event_id.iloc[later])
                np.testing.assert_array_equal(h["player"], base["player"][later])
                q = h["joint"]
                assert (q >= 0).all() and not q[h["player"] == 0].any()
                np.testing.assert_allclose(q.sum((1, 2)), 1, atol=2e-6, rtol=0)
        block_stats.append(
            dict(
                prefix=n,
                days_end=int(days[train].max()),
                next_day=int(days[later].min()),
                following_matches=int(meta.match_id.iloc[later].nunique()),
                targets=len(later),
            )
        )
    streams = dict(tuple(e_all.groupby("match_id", sort=False)))
    flagged_pairs = pairs.groupby("match_id")
    counts = dict(
        nm_sources=0,
        seq_sources=0,
        fragment_sources=0,
        old_pairs_checked=0,
        old_pairs_visible=0,
        confirmed_directions=0,
        nonzero_last_direction=0,
    )
    roster_db = pd.read_parquet(a.data / "onpitch.parquet")
    substitutions = pd.read_parquet(a.data / "model/substitutions.parquet")
    for (mid, team), g in meta.groupby(["match_id", "team_id"], sort=False):
        e = streams[mid]
        ix = g.index.to_numpy()
        ids = e.event_id.to_numpy()
        by_id = pd.Index(ids)
        own = e.team_id.to_numpy() == team
        t = e.sec.to_numpy()[None, :]
        qt = g.sec.to_numpy()[:, None]
        half = e.period.to_numpy()[None, :]
        ph = g.period.to_numpy()[:, None]
        close = (half == ph) & (t < qt) & (t >= qt - 2)
        recent_ball = (
            e.event_name.isin(ON_BALL) | e.sub_event_name.eq("Ground attacking duel")
        ).to_numpy()
        allowed = (half < ph) | ((half == ph) & (t < qt - 2))
        if not lag:
            allowed |= close & (own & recent_ball)
        query_id = pd.Index(g.event_id)
        linked = flagged_pairs.get_group(mid)
        links = linked[linked.target_event_id.isin(query_id)]
        counts["old_pairs_checked"] += len(links)
        counts["old_pairs_visible"] += int(
            allowed[
                query_id.get_indexer(links.target_event_id),
                by_id.get_indexer(links.record_event_id),
            ].sum()
        )
        flags["quiet4"][ix] = ~((half == ph) & (t < qt) & (t >= qt - 4)).any(1)
        w = np.full((len(g), 32), -1)
        for row, mask in enumerate(allowed):
            prior = np.flatnonzero(mask)[-32:]
            if len(prior):
                w[row, -len(prior) :] = prior
        valid = w >= 0
        np.testing.assert_array_equal(
            seqsrc["fragment"][ix], np.where(valid, ids[w], -1)
        )
        for name, src in (
            ("nm_sources", native["source"]),
            ("seq_sources", seqsrc["source"]),
        ):
            hist = src[ix]
            h = hist >= 0
            i, j = h.nonzero()
            pos = by_id.get_indexer(hist[i, j])
            assert (pos >= 0).all() and allowed[i, pos].all(), (view, mid, name)
            counts[name] += len(pos)
        counts["fragment_sources"] += int(valid.sum())
        group_roster, early = prospective_roster(
            formations[mid, team], e, g, allowed, own, cards
        )
        np.testing.assert_array_equal(group_roster, base["player"][ix])
        flags["early_sub"][ix] = early
        # Replay candidate histories and all shared features against archived inputs as well.
        now = g[["team_id", "period", "sec", "clock"]]
        # Rebuild the archived native values as well as checking which record IDs were visible.
        # The query carries no target payload, even during history construction.
        clean = {k: np.zeros_like(v[ix]) for k, v in native.items()}
        clean["source"].fill(-1)
        clean["area"].fill(UNKNOWN_ZONE)
        for j, h, c in native_window(e, now.reset_index(drop=True), team, lag):
            clean["query"][j] = c
            if h:
                for k, v in zip(("source", "cat", "area", "cont"), zip(*h)):
                    clean[k][j, -len(h) :] = v
        for k in clean:
            np.testing.assert_array_equal(clean[k], native[k][ix])
        roster = roster_db[(roster_db.match_id == mid) & (roster_db.team_id == team)]
        subs = substitutions[
            (substitutions.match_id == mid) & (substitutions.team_id == team)
        ]
        replay = inputs(e, now, roster, subs, lag)
        for k, arr in replay.items():
            np.testing.assert_array_equal(arr, base[k][ix])
        fields, token = fragments(
            e, team, g.period.to_numpy(), g.sec.to_numpy(), group_roster, lag
        )
        np.testing.assert_array_equal(token, base["token"][ix])
        for k in frag:
            np.testing.assert_array_equal(fields[k], frag[k][ix])
        pid = e.player_id.to_numpy()
        hits = pid[w][..., None] == group_roster[:, None, :]
        eligible = valid & own[w] & (pid[w] > 0) & hits.any(-1)
        np.testing.assert_array_equal(
            np.where(eligible, hits.argmax(-1), -1), dr["marker"][ix]
        )
        tm = e.sec.to_numpy()[w]
        pp = e.period.to_numpy()[w]
        touch = (
            valid
            & (
                e.event_name.isin(["Pass", "Shot"]) | e.sub_event_name.eq("Touch")
            ).to_numpy()[w]
        )
        rawdir = e.audit_direction.to_numpy()[w]
        expected = np.zeros_like(rawdir)
        for k in range(31):
            later = (
                touch[:, k + 1 :]
                & (pp[:, k + 1 :] == pp[:, k, None])
                & (tm[:, k + 1 :] > tm[:, k, None])
            )
            expected[:, k] = np.where(valid[:, k] & later.any(1), rawdir[:, k], 0)
        np.testing.assert_array_equal(expected, dr["strict"][ix])
        np.testing.assert_array_equal(
            np.where(valid[:, -1], ids[w[:, -1]], -1), dr["previous"][ix]
        )
        counts["confirmed_directions"] += int(np.count_nonzero(expected))
        counts["nonzero_last_direction"] += int(np.count_nonzero(expected[:, -1]))
        # The target payload below is used exclusively for retrospective risk strata.
        source = by_id.get_indexer(g.event_id)
        assert (source >= 0).all()
        px = e.x.to_numpy()
        py = e.y.to_numpy()
        looks_defensive = (~own) & e.sub_event_name.eq(
            "Ground defending duel"
        ).to_numpy()
        wide = (
            (half == ph) & (t >= qt - 6) & (t < qt - 2) & ~own & e.xy_valid.to_numpy()
        )
        i, j = np.nonzero(wide)
        near = (np.abs(px[j] + px[source[i]] - 100) <= 5) & (
            np.abs(py[j] + py[source[i]] - 100) <= 5
        )
        flags["near_opponent"][ix[np.unique(i[near])]] = True
        for row in np.flatnonzero(
            e.sub_event_name.to_numpy()[source] == "Ground attacking duel"
        ):
            j = source[row]
            cand = np.flatnonzero(
                looks_defensive
                & (half[0] == ph[row, 0])
                & (t[0] >= qt[row, 0] - 6)
                & (t[0] < qt[row, 0] - 2)
            )
            flags["mirror_duel"][ix[row]] = bool(
                ((px[cand] + px[j] == 100) & (py[cand] + py[j] == 100)).any()
            )
        for row, j in enumerate(source):
            cand = np.flatnonzero(close[row] & own & recent_ball)
            flags["same_player_same_spot"][ix[row]] = bool(
                (
                    (pid[cand] == pid[j]) & (px[cand] == px[j]) & (py[cand] == py[j])
                ).any()
            )
    assert counts["old_pairs_visible"] == 0 and counts["old_pairs_checked"] == len(
        pairs
    )
    dev = val & reach
    risk = (
        flags["listed_coincidence"]
        | flags["mirror_duel"]
        | flags["same_player_same_spot"]
        | flags["early_sub"]
    )
    np.savez_compressed(
        a.out.parent / f"strata_{view}.npz",
        event=meta.event_id.to_numpy()[val],
        reachable=reach[val],
        clear=~risk[val],
        clear_wide=~(risk | flags["near_opponent"])[val],
        quiet4=flags["quiet4"][val],
    )
    return dict(
        queries=len(meta),
        blocks=block_stats,
        train=int((~val & reach).sum()),
        dev=int(dev.sum()),
        excluded_train=int((~val & ~reach).sum()),
        excluded_dev=int((val & ~reach).sum()),
        source_counts=counts,
        flags={
            k: dict(train=int((v & ~val & reach).sum()), dev=int((v & dev).sum()))
            for k, v in flags.items()
        },
        sensitivity=sensitivity(
            nm,
            view,
            dict(
                all=np.ones(dev.sum(), bool),
                exclude_flags=~risk[dev],
                exclude_wide=~(risk | flags["near_opponent"])[dev],
                quiet4=flags["quiet4"][dev],
            ),
            (
                meta.match_id.to_numpy()[dev],
                meta.event_id.to_numpy()[dev],
                base["action13"][dev],
            ),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "raw", "manifests", "runs", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    model = a.data / "model"
    matches = pd.read_parquet(model / "matches.parquet")
    train, dev, sealed = [
        {
            r["match_id"]
            for r in json.loads((a.manifests / ("England_" + k + ".json")).read_text())
        }
        for k in ("model_train", "model_validation", "test")
    ]
    assert (
        len(train) == 266
        and len(dev) == 57
        and train.isdisjoint(dev)
        and (train | dev).isdisjoint(sealed)
    )
    assert (
        set(matches.loc[matches.block == "model_train", "match_id"]) == train
        and set(matches.loc[matches.block == "model_validation", "match_id"]) == dev
    )
    e = pd.read_parquet(model / "events_in.parquet")
    q = pd.read_parquet(model / "targets_meta.parquet")
    assert set(e.match_id) == set(q.match_id) == train | dev and q.event_id.is_unique
    dr, cards, formations = raw_check(a.raw, e, matches)
    e["audit_direction"] = dr
    pairs = pd.read_parquet(a.data / "coinciding.parquet")
    report = dict(
        raw_records=len(e),
        listed_pairs=len(pairs),
        development_listed_pairs=int(pairs.match_id.isin(dev).sum()),
        match_counts=[len(train), len(dev), len(sealed)],
    )
    print("raw records and manifests verified", flush=True)
    for v in ("main", "lag"):
        report[v] = check_view(a, v, e, q, matches, pairs, cards, formations)
        print(v, report[v]["source_counts"], report[v]["flags"], flush=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
