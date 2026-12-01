"""Chronological four-direction signal audit on the first 266 England matches."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build import GROUPS, VOCAB, target_action13


PASS = np.array([0, 10, 11, 12])  # forward, backward, lateral, stationary
SEEDS = (20260715, 20260716, 20260717)
PSEUDO = 50
ROSTER = [f"slot_{j}" for j in range(11)]


def last_agreed(mask, rank, location):
    """All records tied at the most recent eligible time must agree."""
    last = mask & (rank == np.where(mask, rank, -1).max(axis=1, keepdims=True))
    lo = np.where(last, location, 100).min(axis=1)
    hi = np.where(last, location, -1).max(axis=1)
    return np.where(lo == hi, hi, -1)


def spatial_cell(xy):
    """Four subcells nested within each of the existing nine zones."""
    x, y = np.moveaxis(np.minimum(xy.astype(int) * 6 // 100, 5), -1, 0)
    zone = (x // 2) * 3 + y // 2
    subcell = (x % 2) * 2 + y % 2
    return np.where((xy >= 0).all(axis=-1), 4 * zone + subcell, -1)


def relative(start_zone, previous):
    return np.where((start_zone >= 0) & (previous >= 0),
                    np.sign(start_zone // 3 - previous) + 1, 3)


def pass_cases(folder, match_ids):
    records = []
    for game, mid in enumerate(match_ids):
        with np.load(folder / f"{game:03}.npz") as data:
            action = data["action"]
            ix = np.flatnonzero(np.isin(action, PASS))
            event, clock, half, team = (data[k] for k in ("target_id", "sec", "period", "team"))
            # Earliest eligible query per target event. Sorting never uses the direction.
            ix = ix[np.lexsort((clock[ix], event[ix]))]
            same = event[ix][1:] == event[ix][:-1]
            for field in (action, half, team, data["zone"]):
                np.testing.assert_array_equal(field[ix][1:][same], field[ix][:-1][same])
            ix = ix[np.r_[True, ~same]]
            token, rank, area = (data[k][ix].astype(int) for k in ("token", "rank", "area"))
            own = (token > 0) & (token <= len(VOCAB["sub_event_name"]))
            zone, slot = data["zone"][ix], data["slot"][ix]
            roster = data["roster"][ix]
            person = np.where(slot >= 0, roster[np.arange(len(ix)), slot.clip(min=0)], 0)
            assert np.array_equal(slot >= 0, person > 0)
            actor_mask = own & (data["actor"][ix] == person[:, None]) & (person[:, None] > 0)
            third = np.where(area < 9, area // 3, -1)
            last_team = last_agreed(own, rank, third)
            last_person = last_agreed(actor_mask, rank, third)
            # For the designated team's own records the stored start already faces its attack direction.
            cells = spatial_cell(data["history"][ix, ::-1, 2:4])
            np.testing.assert_array_equal((cells // 4)[own], np.where(area < 9, area, -1)[own])
            previous_cell = last_agreed(own, rank, cells)
            previous_person_cell = last_agreed(actor_mask, rank, cells)
            target_cell = spatial_cell(data["xy"][ix])
            np.testing.assert_array_equal(target_cell // 4, zone)
            records.append(pd.DataFrame(dict(
                game=game, match_id=mid, event_id=event[ix], sec=clock[ix], period=half[ix],
                team=team[ix], direction=np.searchsorted(PASS, action[ix]), zone=zone,
                cell=np.where(target_cell >= 0, target_cell % 4, -1), person=person,
                T=relative(zone, last_team), S=relative(zone, last_person),
                previous_team_cell=np.where((previous_cell >= 0) & (previous_cell // 4 == zone), previous_cell % 4, 4),
                previous_person_cell=np.where((previous_person_cell >= 0) & (previous_person_cell // 4 == zone),
                                              previous_person_cell % 4, 4)))
                           .join(pd.DataFrame(roster, columns=ROSTER)))
    return pd.concat(records, ignore_index=True)


def label_audit(cases, match_ids, source, forecasts):
    internal = cases[cases.game >= 199]
    raw = pd.read_parquet(source, columns=[
        "match_id", "event_id", "action", "x", "y", "end_x", "end_y"],
        filters=[("match_id", "in", match_ids[199:].tolist()), ("action", "=", "short_pass")])
    raw["direction"] = np.searchsorted(PASS, target_action13(raw, raw))
    xy = raw[["x", "y", "end_x", "end_y"]].to_numpy()
    dx, dy = (xy[:, 2:] - xy[:, :2]).T
    angle = np.degrees(np.arctan2(abs(dy * 68), abs(dx * 105)))
    moving = (dx != 0) | (dy != 0)
    raw["near"] = moving & (abs(angle - 45) <= 5)
    join = internal.merge(raw, on=["match_id", "event_id"], how="left",
                          validate="one_to_one", suffixes=("", "_recomputed"), indicator=True)
    seen = join._merge == "both"
    np.testing.assert_array_equal(join.loc[seen, "direction"], join.loc[seen, "direction_recomputed"])
    identity = ["game", "event_id", "period", "sec", "team", "direction"]
    probabilities = []
    for seed in SEEDS:
        with np.load(forecasts / f"main_team_joint_{seed}" / "internal.npz") as f:
            ix = np.flatnonzero(np.isin(f["action"], PASS))
            keys = pd.DataFrame(dict(game=f["match"][ix], event_id=f["target_id"][ix],
                period=f["period"][ix], sec=f["sec"][ix], team=f["team"][ix],
                direction=np.searchsorted(PASS, f["action"][ix])))
            if probabilities:
                pd.testing.assert_frame_equal(keys, query)
            else:
                query = keys
            probabilities.append(np.exp(f["fine"][ix]))
    p = np.mean(probabilities, axis=0)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-6)
    query["lateral_first"] = p.argmax(axis=1) == PASS[2]
    scored = join.loc[seen].merge(query, on=identity, validate="one_to_one")
    assert len(scored) == seen.sum()
    fb = scored.direction.isin([0, 1])
    confused = fb & scored.lateral_first
    return dict(unique_targets=int(len(internal)), joined=int(seen.sum()),
                raw_internal=int(len(raw)), stationary=int((scored.direction == 3).sum()),
                by_direction=np.bincount(scored.direction, minlength=4).tolist(),
                moving_near_45_share=float(scored.loc[scored.direction != 3, "near"].mean()),
                true_fb=int(fb.sum()), true_fb_near=int(scored.loc[fb, "near"].sum()),
                fb_to_lateral=int(confused.sum()),
                fb_to_lateral_near=int(scored.loc[confused, "near"].sum()))


def frozen_comparison(root, view):
    """Decompose the archived 13-way score, retaining all scorable queries."""
    gains, counts = [], []
    for seed in SEEDS:
        probabilities = []
        for arm in ("team_joint_no_profile", "team_joint"):
            with np.load(root / f"{view}_{arm}_{seed}" / "internal.npz") as f:
                key = np.column_stack([f[k] for k in ("match", "target_id", "team", "period", "sec", "action")])
                if not probabilities and not gains:
                    identity = key
                np.testing.assert_array_equal(key, identity)
                probabilities.append(np.exp(f["fine"].astype(np.float64)))
        role, person = probabilities
        y = identity[:, -1].astype(int)
        game = identity[:, 0].astype(int) - 199
        row = np.arange(len(y))
        is_pass = np.isin(y, PASS)
        old_mass, new_mass = (p[:, PASS].sum(axis=1) for p in probabilities)
        total = np.log(person[row, y] / role[row, y])
        folded = np.where(is_pass, np.log(new_mass / old_mass), total)
        direction = (np.log(person[row[is_pass], y[is_pass]] / new_mass[is_pass])
                     - np.log(role[row[is_pass], y[is_pass]] / old_mass[is_pass]))
        np.testing.assert_allclose(total[is_pass], folded[is_pass] + direction, atol=1e-12)
        old, new = (p.argmax(axis=1) for p in probabilities)
        fb = (y == PASS[0]) | (y == PASS[1])
        lat = PASS[2]
        gains.append((total, folded, direction, (new == y).astype(float) - (old == y)))
        counts.append(dict(restored_from_lateral=int((fb & (old == lat) & (new == y)).sum()),
                           correct_fb_lost_to_lateral=int((fb & (old == y) & (new == lat)).sum()),
                           correct_lateral_lost_to_fb=int(((y == lat) & (old == lat) & np.isin(new, PASS[:2])).sum()),
                           fb_to_lateral_before=int((fb & (old == lat)).sum()),
                           fb_to_lateral_after=int((fb & (new == lat)).sum()),
                           fb_correct_before=int((fb & (old == y)).sum()),
                           fb_correct_after=int((fb & (new == y)).sum())))
    n_games = 67
    assert np.array_equal(np.unique(game), np.arange(n_games))
    draws = np.random.default_rng(20260715).integers(n_games, size=(10000, n_games))
    out = {"queries": len(y), "passes": int(is_pass.sum()), "forward_backward": int(fb.sum()),
           "mean_counts": {k: float(np.mean([m[k] for m in counts])) for k in counts[0]}}
    for name, arrays in zip(("nll13", "nll10", "direction_nll", "top1"), zip(*gains)):
        v = np.mean(arrays, axis=0)
        g = game[is_pass] if name == "direction_nll" else game
        draws_mean = np.bincount(g, weights=v)[draws].sum(1) / np.bincount(g)[draws].sum(1)
        out[name] = {"gain": float(v.mean()), "ci": np.quantile(draws_mean, [.025, .975]).tolist()}
    out["direction_contribution_all"] = out["direction_nll"]["gain"] * is_pass.mean()
    np.testing.assert_allclose(out["nll13"]["gain"], out["nll10"]["gain"] + out["direction_contribution_all"])
    return out


def historical_support(train, test):
    rows = {}
    for keys in [["person"], ["person", "zone"], ["person", "zone", "T"],
                 ["person", "zone", "T", "S"]]:
        counts = train.groupby(keys).agg(n=("direction", "size"), games=("game", "nunique"),
                                          directions=("direction", "nunique"))
        support = test[keys].join(counts, on=keys).fillna(0)
        rows["+".join(keys)] = dict(median=float(support.n.median()),
            zero=float((support.n == 0).mean()), ten=float((support.n >= 10).mean()),
            ten_two_dirs_three_games=float(((support.n >= 10) & (support.directions >= 2)
                                             & (support.games >= 3)).mean()))
    return rows


def index(frame, keys):
    return pd.MultiIndex.from_frame(frame[keys])


def conditional(train, data, keys, prior, outcome="direction"):
    table = (train.groupby([*keys, outcome]).size().unstack(fill_value=0)
             .reindex(columns=range(4), fill_value=0))
    lookup = data[keys[0]].to_numpy() if len(keys) == 1 else index(data, keys)
    counts = table.reindex(lookup, fill_value=0).to_numpy()
    return (counts + PSEUDO * prior) / (counts.sum(axis=1, keepdims=True) + PSEUDO)


def adjustment(train, data, keys, base, outcome="direction"):
    """Multiplicative per-direction deviations after accounting for expected choices."""
    pred = pd.DataFrame(base[:len(train)], columns=range(4))
    obs = pd.DataFrame(np.eye(4)[train[outcome]], columns=range(4))
    groups = [train[k].to_numpy() for k in keys]
    counts = obs.groupby(groups).sum()
    expected = pred.groupby(groups).sum()
    freq = expected.div(expected.sum(axis=1), axis=0)
    multiplier = (counts + PSEUDO * freq) / (expected + PSEUDO * freq)
    lookup = data[keys[0]].to_numpy() if len(keys) == 1 else index(data, keys)
    adjusted = base * multiplier.reindex(lookup, fill_value=1).to_numpy()
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def compare(p0, p1, y, game, draws):
    row = np.arange(len(y))
    gain = np.log(p1[row, y]) - np.log(p0[row, y])
    n = np.bincount(game)
    sampled = np.bincount(game, weights=gain)[draws].sum(1) / n[draws].sum(1)
    old, new = p0.argmax(axis=1), p1.argmax(axis=1)
    rescued = (y < 2) & (old == 2) & (new == y)
    lost = (y == 2) & (old == 2) & (new < 2)
    return dict(gain=float(gain.mean()), ci=np.quantile(sampled, [.025, .975]).tolist(),
                accuracy_delta=float((new == y).mean() - (old == y).mean()),
                fb_rescued=int(rescued.sum()), lateral_lost=int(lost.sum()))


def spatial_probe(train, data, rz, game, draws):
    # This diagnostic conditions on a pass and on its actor and nine-zone origin.
    # Target cell is used only for the labelled reference and for location scoring.
    test = data.iloc[len(train):]
    y, c = test.direction.to_numpy(), test.cell.to_numpy()
    known_cell = conditional(train, test, ["role", "zone", "cell"], rz[len(train):])
    means = np.stack([conditional(train, test.assign(cell=j), ["role", "zone", "cell"],
                                  rz[len(train):]) for j in range(4)], axis=1)
    np.testing.assert_allclose(known_cell, means[np.arange(len(test)), c])
    u = conditional(train, data, ["zone"], .25, "cell")
    role = conditional(train, data, ["role", "zone"], u, "cell")
    scene = conditional(train, data, ["role", "zone", "previous_team_cell"], role, "cell")
    candidate = conditional(train, data, ["role", "zone", "previous_team_cell", "previous_person_cell"], scene, "cell")
    team_role = adjustment(train, data, ["team", "role", "zone"], candidate, "cell")
    person = adjustment(train, data, ["person", "zone"], team_role, "cell")
    loc = {name: p[len(train):] for name, p in dict(role=role, scene=scene, candidate=candidate,
                                                     club_role=team_role, person=person).items()}
    directions = {name: np.einsum("bc,bcd->bd", p, means) for name, p in loc.items()}
    out = {"oracle_cell": compare(rz[len(train):], known_cell, y, game, draws),
           "query_team_cell_in_zone": float((test.previous_team_cell < 4).mean()),
           "query_person_cell_in_zone": float((test.previous_person_cell < 4).mean()),
           "location_nll_gain": {}, "direction_change": {}}
    for a, b in zip(loc, list(loc)[1:]):
        m = compare(loc[a], loc[b], c, game, draws)
        out["location_nll_gain"][a + "->" + b] = {k: m[k] for k in ("gain", "ci", "accuracy_delta")}
        out["direction_change"][a + "->" + b] = compare(directions[a], directions[b], y, game, draws)
    out["direction_change"]["role->person"] = compare(directions["role"], directions["person"], y, game, draws)
    # Within the same team and role, rotate the identity attached to the
    # long-run spatial adjustment. The current person's visible records stay fixed.
    swapped = adjustment(train, data.assign(person=data.peer), ["person", "zone"], team_role, "cell")[len(train):]
    support = train.groupby(["person", "zone"]).size()
    own_n = support.reindex(index(test, ["person", "zone"]), fill_value=0).to_numpy()
    peer_n = support.reindex(index(test.assign(person=test.peer), ["person", "zone"]), fill_value=0).to_numpy()
    eligible = (test.peer.to_numpy() > 0) & (own_n >= 10) & (peer_n >= 10)
    assert np.array_equal(np.unique(game[eligible]), np.unique(game))
    alt_direction = np.einsum("bc,bcd->bd", swapped, means)
    pick = compare(swapped[eligible], loc["person"][eligible], c[eligible], game[eligible], draws)
    out["matched_peer"] = dict(n=int(eligible.sum()), location={k: pick[k] for k in ("gain", "ci", "accuracy_delta")},
        direction=compare(alt_direction[eligible], directions["person"][eligible], y[eligible], game[eligible], draws))
    defensive_cb = test[(test.role == GROUPS.index("CB")) & (test.zone == 1)]
    out["cb_central_defensive_third"] = {
        name: np.bincount(part.direction, minlength=4).tolist()
        for name, part in [("own_goal_half", defensive_cb[defensive_cb.cell < 2]),
                           ("midfield_half", defensive_cb[defensive_cb.cell >= 2])]}
    return out


def probe(all_cases, folder, cut, end):
    keep = all_cases[(all_cases.game < end) & (all_cases.person > 0) & (all_cases.zone >= 0)].copy()
    with np.load(folder / f"bank{cut}.npz") as bank:
        group = bank["group"]
    keep["role"] = group[keep.person]
    roster = keep[ROSTER].to_numpy()
    who = keep.person.to_numpy()[:, None]
    peer = (roster > 0) & (roster != who) & (group[roster] == group[who]) & (group[who] < len(GROUPS))
    # Next higher ID, wrapping once, gives a fixed cyclic within-role permutation.
    after = np.where(peer & (roster > who), roster, len(group)).min(axis=1)
    first = np.where(peer, roster, len(group)).min(axis=1)
    keep["peer"] = np.where(after < len(group), after, np.where(first < len(group), first, 0))
    train = keep[keep.game < cut]
    test = keep[keep.game >= cut]
    assert len(train) + len(test) == len(keep) and keep.game.is_monotonic_increasing
    y, game = test.direction.to_numpy(), test.game.to_numpy() - cut
    assert np.array_equal(np.unique(game), np.arange(end - cut))
    draws = np.random.default_rng(20260715).integers(end - cut, size=(10000, end - cut))
    prior = (np.bincount(train.direction, minlength=4) + 1) / (len(train) + 4)
    z = conditional(train, keep, ["zone"], prior)
    rz = conditional(train, keep, ["role", "zone"], z)
    team = conditional(train, keep, ["role", "zone", "T"], rz)
    own = conditional(train, keep, ["role", "zone", "T", "S"], team)
    # Team and player effects are estimated after conditioning on role, zone and both
    # starts. Probabilities are kept strictly positive by the same 50-case shrinkage.
    club = adjustment(train, keep, ["team", "role"], own)
    player = adjustment(train, keep, ["person"], club)
    club_t = adjustment(train, keep, ["team", "role", "T"], player)
    player_t = adjustment(train, keep, ["person", "T"], club_t)
    models = dict(zone=z, role=rz, team_start=team, own_start=own, club_role=club,
                  player=player, club_role_T=club_t, player_T=player_t)
    summaries, paired = {}, {}
    for label, p in models.items():
        p = p[len(train):]
        assert (p > 0).all()
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-10)
        summaries[label] = dict(nll=float(-np.log(p[np.arange(len(y)), y]).mean()),
                                top1=float((p.argmax(1) == y).mean()))
    for a, b in zip(models, list(models)[1:]):
        paired[f"{a}->{b}"] = compare(models[a][len(train):], models[b][len(train):], y, game, draws)
    # Hold the case mix fixed when comparing the three categories of the candidate's last start.
    own_overlap = test[test.S < 3].groupby(["role", "zone", "T", "S"]).direction.size().unstack(fill_value=0)
    common = own_overlap.loc[(own_overlap.reindex(columns=[0, 1, 2], fill_value=0) >= 10).all(axis=1)]
    shared = test.join(common.sum(axis=1).rename("weight"), on=["role", "zone", "T"], how="inner")
    rates = {}
    for s in range(3):
        sub = shared[shared.S == s]
        group = ["role", "zone", "T"]
        w = sub.weight / sub.groupby(group).direction.transform("size")
        rates[str(s)] = (np.bincount(sub.direction, weights=w, minlength=4) / w.sum()).tolist()
    return dict(train=len(train), test=len(test), internal_pass_events=int(((all_cases.game >= cut)
                & (all_cases.game < end)).sum()), players=int(test.person.nunique()),
                S_known=float((test.S < 3).mean()), T_known=float((test["T"] < 3).mean()),
                support=historical_support(train, test), models=summaries, comparisons=paired,
                common_strata=len(common), common_cases=int(common.to_numpy().sum()), standardized_rates=rates,
                space=spatial_probe(train, keep, rz, game, draws))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("formal", "actions", "frozen", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    match_ids = np.load(args.formal / "main/matches.npy")[:266]
    assert len(np.unique(match_ids)) == 266
    views = {}
    for view in ("main", "lag"):
        folder = args.formal / view
        np.testing.assert_array_equal(match_ids, np.load(folder / "matches.npy")[:266])
        views[view] = pass_cases(folder, match_ids)
    main, lag = views["main"], views["lag"]
    fixed = ["game", "match_id", "event_id", "period", "sec", "team", "zone", "cell", "direction"]
    pd.testing.assert_frame_equal(main[fixed], lag[fixed])
    both = (main.person > 0) & (lag.person > 0)
    np.testing.assert_array_equal(main.person[both], lag.person[both])
    result = {"labels": label_audit(main, match_ids, args.actions, args.frozen),
              "different_actor_availability_internal": int(((main.person != lag.person) & (main.game >= 199)).sum())}
    for view, cases in views.items():
        folder = args.formal / view
        cases = cases.copy()
        cases.loc[~both, "person"] = 0
        result[view] = {f"{cut}_{end}": probe(cases, folder, cut, end) for cut, end in ((88, 199), (199, 266))}
        result[view]["frozen"] = frozen_comparison(args.frozen, view)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
