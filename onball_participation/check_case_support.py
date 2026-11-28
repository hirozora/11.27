"""Measure the training cases available for each prospective player and start zone."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build import ACTION13_NAMES
from evaluate import SEEDS


def summarize(counts, mass=None):
    """Count raw cases before smoothing. Each unit of mass is one query or branch."""
    counts = counts.reshape(-1, 13)
    mass = np.ones(len(counts)) if mass is None else mass.ravel()
    mass = mass / mass.sum()
    n = counts.sum(axis=1)
    distinct = (counts > 0).sum(axis=1)
    simple = counts[:, 0] + counts[:, 10:].sum(axis=1)
    coarse = (counts[:, 1:10] > 0).sum(axis=1) + (simple > 0)
    cdf = np.bincount(n, weights=mass).cumsum()
    return {
        "median_cases": int(np.searchsorted(cdf, 0.5)),
        "zero": float(mass[n == 0].sum()),
        "one_or_two": float(mass[(n >= 1) & (n <= 2)].sum()),
        "at_least_10": float(mass[n >= 10].sum()),
        "at_least_50": float(mass[n >= 50].sum()),
        "at_least_two_types13": float(mass[distinct >= 2].sum()),
        "at_least_two_folded_types": float(mass[coarse >= 2].sum()),
        "at_least_10_and_two_folded_types": float(mass[(n >= 10) & (coarse >= 2)].sum()),
    }


def check_view(data, runs, matches, view):
    with np.load(data / f"{view}.npz") as src:
        np.testing.assert_array_equal(src["action13_names"], ACTION13_NAMES)
        match, event, player, val, slot, zone, action = (
            src[name] for name in ("match", "event", "player", "val", "slot", "zone", "action13")
        )
        last = src["token"][:, -1]  # Visible raw subtype and own/opposing team, zero for empty.
    meta = matches.loc[match]
    day = meta.date.to_numpy()
    np.testing.assert_array_equal(meta.block == "model_validation", val)
    assert day[~val].max() < day[val].min()
    train = np.flatnonzero(~val & (slot >= 0))
    valid = np.flatnonzero(val & (slot >= 0))
    ids = np.unique(player)
    n_last = int(last.max()) + 1
    by_player = np.zeros((len(ids), 9, 13), dtype=np.int32)
    by_last = np.zeros((len(ids), 9, n_last, 13), dtype=np.int32)
    train_history = np.empty((len(train), 13), dtype=np.int32)
    train_last = np.empty_like(train_history)
    training_days = day[train]
    for date in np.unique(training_days):
        index = np.flatnonzero(training_days == date)
        rows = train[index]
        who = np.searchsorted(ids, player[rows, slot[rows]])
        z, t, y = zone[rows], last[rows], action[rows]
        train_history[index] = by_player[who, z]
        train_last[index] = by_last[who, z, t]
        np.add.at(by_player, (who, z, y), 1)
        np.add.at(by_last, (who, z, t, y), 1)
    np.testing.assert_array_equal(by_last.sum(axis=2), by_player)
    assert by_player.sum() == len(train)

    candidates = player[valid]
    pid = np.searchsorted(ids, candidates)
    keys = (pid[:, :, None] * 9 + np.arange(9)) * n_last + last[valid, None, None]
    mass = np.zeros(by_last.shape[:-1], dtype=np.float64)
    for seed in SEEDS:
        with np.load(runs / f"{view}_{seed}" / "participants.npz") as src:
            np.testing.assert_array_equal(src["match"], match[valid])
            np.testing.assert_array_equal(src["event"], event[valid])
            np.testing.assert_array_equal(src["player"], candidates)
            joint = src["joint"]
        np.testing.assert_allclose(joint.sum(axis=(1, 2)), 1, atol=1e-6)
        assert np.all(joint >= 0) and not np.any(joint[candidates == 0])
        mass += np.bincount(keys.ravel(), weights=joint.ravel(), minlength=mass.size).reshape(
            mass.shape
        )

    who = pid[np.arange(len(valid)), slot[valid]]
    z = zone[valid]
    available = np.unique(pid[candidates != 0])
    return {
        "training_matches": len(np.unique(match[train])),
        "training_cases": len(train),
        "validation_matches": len(np.unique(match[valid])),
        "validation_actions": len(valid),
        "unique_validation_player_zone_pairs": int(len(available) * 9),
        "player_zone": {
            "training_observed_prequery": summarize(train_history),
            "validation_unique_pairs": summarize(by_player[available]),
            "validation_predicted_mass": summarize(by_player, mass.sum(axis=2)),
            "validation_observed": summarize(by_player[who, z]),
        },
        "player_zone_and_last_visible_token": {
            "training_observed_prequery": summarize(train_last),
            "validation_predicted_mass": summarize(by_last, mass),
            "validation_observed": summarize(by_last[who, z, last[valid]]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "runs", "matches", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    matches = pd.read_parquet(args.matches).set_index("match_id")
    report = {"seeds": list(SEEDS)}
    for view in ("main", "lag"):
        report[view] = check_view(args.data, args.runs, matches, view)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
