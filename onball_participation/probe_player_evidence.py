"""Development-only probes of spatial reweighting and teammate-conditioned action counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build import ACTION13_NAMES, VOCAB
from evaluate import SEEDS, contrast
from evaluate_events import confusion
from score_direction import event_branches, event_losses
from train_events import action_profiles, swap_slots


COARSE = np.array([*range(10), 0, 0, 0])
ARMS = ("base", "spatial", "spatial_swap", "source_role", "source_player", "source_swap")


def observed_pairs(data, inputs, query, stream):
    """Use training labels for the count tables and pre-action fields for all query keys."""
    event = data["event"]
    np.testing.assert_array_equal(inputs["event"], event)
    prior = stream.reindex(inputs["previous"])
    metadata = query.loc[event]
    team = metadata.team_id.to_numpy()
    marker = inputs["marker"][:, -1]
    simple = 1 + VOCAB["sub_event_name"].index("Simple pass")
    known = (marker >= 0) & (data["token"][:, -1] == simple)
    known &= metadata.period.to_numpy() == prior.period.to_numpy()
    player, group = data["player"], data["group"]
    rows = np.arange(len(event))
    source = np.where(known, player[rows, marker], 0)
    source_role = np.where(known, group[rows, marker], -1)
    np.testing.assert_array_equal(source[known], prior.player_id.to_numpy()[known])
    np.testing.assert_array_equal(team[known], prior.team_id.to_numpy()[known])
    assert (prior.sub_event_name.to_numpy()[known] == "Simple pass").all()
    slot = data["slot"]
    observed = np.flatnonzero(known & (slot >= 0))
    frame = pd.DataFrame(
        {
            "team": team[observed],
            "src": source[observed],
            "src_role": source_role[observed],
            "dst": player[observed, slot[observed]],
            "zone": data["zone"][observed],
            "action": COARSE[data["action13"][observed]],
            "validation": data["val"][observed],
        }
    )
    changed = frame[frame.src != frame.dst]
    train, validation = changed[~changed.validation], changed[changed.validation]
    coverage = {"train_changed": len(train), "validation_changed": len(validation)}
    for cols in (["team", "src", "dst"], ["team", "src", "dst", "zone"]):
        counts = train.groupby(cols).action.agg(["size", "nunique"])
        history = counts.reindex(pd.MultiIndex.from_frame(validation[cols])).fillna(0)
        coverage["_".join(cols)] = {
            "median": float(history["size"].median()),
            "zero": int((history["size"] == 0).sum()),
            "at_least_10_and_two_coarse_types": int(
                ((history["size"] >= 10) & (history["nunique"] >= 2)).sum()
            ),
        }

    valid = data["val"] & (slot >= 0)
    players, groups = player[valid], group[valid]
    # Exchange the previous player's identity only. The actual source role and candidate stay fixed.
    source_perm = swap_slots(np.where(groups != 7, players, 0), groups)
    other = players[np.arange(len(players)), source_perm[np.arange(len(players)), marker[valid]]]
    visible = known[valid]
    selected = visible[:, None] & (players != 0) & (players != source[valid][:, None])
    row, col = np.where(selected)
    keys = pd.DataFrame(
        {
            "team": team[valid][row],
            "src": source[valid][row],
            "src_role": source_role[valid][row],
            "dst": players[row, col],
        }
    )

    pooled = np.bincount(train.action, minlength=10) + 1
    pooled = pooled / pooled.sum()

    def counts_at(cols, queries):
        table = train.groupby([*cols, "action"]).size().unstack("action", fill_value=0)
        table = table.reindex(columns=range(10), fill_value=0)
        return table.reindex(pd.MultiIndex.from_frame(queries[cols]), fill_value=0).to_numpy()

    def smooth(count, parent):
        return (count + 50 * parent) / (count.sum(1, keepdims=True) + 50)

    usual = smooth(counts_at(["team", "dst"], keys), pooled)
    role = smooth(counts_at(["team", "dst", "src_role"], keys), usual)
    cols = ["team", "dst", "src_role", "src"]
    personal = smooth(counts_at(cols, keys), role)
    swapped = smooth(counts_at(cols, keys.assign(src=other[row])), role)
    factors = {}
    for name, posterior in (
        ("source_role", role),
        ("source_player", personal),
        ("source_swap", swapped),
    ):
        ratio = np.ones((*players.shape, 10), np.float32)
        ratio[row, col] = posterior / usual
        factors[name] = ratio
    coverage["validation_visible_team_simple"] = int(known[valid].sum())
    coverage["validation_with_swappable_source"] = int(
        (known[valid] & (other != source[valid])).sum()
    )
    return factors, visible, coverage


def spatial_factors(features, players, groups):
    n, m = features[..., 36:37], features[..., 37:38]
    raw = features[..., 27:36]
    eligible = (players != 0) & (groups != 7) & (n[..., 0] > 0) & (m[..., 0] > 0)
    perm = swap_slots(np.where(eligible, players, 0), groups)
    return {
        "spatial": np.exp(raw * (n / (n + 10))),
        "spatial_swap": np.exp(raw[np.arange(len(players))[:, None], perm] * (n / (n + 10))),
    }


def score_view(root, view, matches, query, stream):
    features = root / "team_match_position" / f"features_{view}"
    with np.load(root / f"{view}.npz") as data, np.load(
        root / "direction/inputs" / f"{view}.npz"
    ) as inputs:
        np.testing.assert_array_equal(data["action13_names"], ACTION13_NAMES)
        pair, applicable, coverage = observed_pairs(data, inputs, query, stream)
        valid = data["val"] & (data["slot"] >= 0)
        with np.load(features / "keys.npz") as keys:
            for k in ("match", "event", "player"):
                np.testing.assert_array_equal(data[k], keys[k])
        match, event, players, groups, slot, y = (
            data[k][valid] for k in ("match", "event", "player", "group", "slot", "action13")
        )
        _, _, _, lookup, keys = action_profiles(
            matches,
            *[data[k] for k in ("match", "val", "slot", "zone", "action13", "player", "group")],
        )
        tables = (
            {k: torch.as_tensor(data[k][valid]) for k in ("token", "wzone", "age", "context")},
            torch.from_numpy(lookup),
            torch.tensor(keys[valid]).long(),
        )
    spatial = spatial_factors(
        np.load(features / "match.npy", mmap_mode="r")[valid], players, groups
    )
    losses = {arm: [] for arm in ARMS}
    f1 = {arm: [] for arm in ARMS}
    rows = np.arange(len(y))
    for seed in SEEDS:
        path = root / "direction/player" / f"{view}_{seed}" / "111"
        with np.load(path / "validation.npz") as inp, np.load(path / "events.npz") as old:
            for k, value in (("match", match), ("event", event), ("player", players)):
                np.testing.assert_array_equal(inp[k], value)
            np.testing.assert_array_equal(old["event"], event)
            joint, baseline = inp["joint"], old["predicted"]
        branch = event_branches(root, view, seed, tables)
        for arm in ARMS:
            weights = joint
            if arm in spatial:
                weights = joint * spatial[arm]
                weights *= joint.sum(1, keepdims=True) / weights.sum(1, keepdims=True)
                np.testing.assert_allclose(weights.sum(1), joint.sum(1), atol=4e-7)
                assert not weights[players == 0].any()
            if arm in pair:
                prediction = baseline.copy()
                active = np.flatnonzero(applicable)
                for start in range(0, len(active), 512):
                    b = active[start : start + 512]
                    adjusted = branch[b] * pair[arm][b][..., COARSE][:, :, None, :]
                    adjusted /= adjusted.sum(-1, keepdims=True)
                    prediction[b] = np.einsum("bpz,bpza->ba", weights[b], adjusted)
                np.testing.assert_array_equal(prediction[~applicable], baseline[~applicable])
            else:
                prediction = np.einsum("bpz,bpza->ba", weights, branch)
            if arm == "base":
                np.testing.assert_allclose(prediction, baseline, rtol=2e-5, atol=2e-6)
            loss = event_losses(prediction, y)
            loss["actor"] = -np.log(weights.sum(2)[rows, slot].astype(np.float64))
            loss["accuracy"] = (prediction.argmax(1) == y).astype(float)
            losses[arm].append(loss)
            f1[arm].append(float(confusion(y, prediction.argmax(1), 13)["macro_f1"]))
        del branch
    values = {a: {k: np.stack([s[k] for s in runs]) for k in runs[0]} for a, runs in losses.items()}
    means = {
        a: {**{k: float(v.mean()) for k, v in metrics.items()}, "macro_f1": float(np.mean(f1[a]))}
        for a, metrics in values.items()
    }
    pairs = (
        ("base", "spatial"),
        ("spatial_swap", "spatial"),
        ("base", "source_role"),
        ("base", "source_player"),
        ("source_role", "source_player"),
        ("source_swap", "source_player"),
    )
    effects = {}
    for left, right in pairs:
        diff = values[left]["nll13"] - values[right]["nll13"]
        effects[f"{left}_to_{right}"] = {
            "event13": contrast(diff, match, SEEDS[0]),
            "event13_visible_team_simple": contrast(
                diff[:, applicable], match[applicable], SEEDS[0]
            ),
            "accuracy": contrast(
                values[right]["accuracy"] - values[left]["accuracy"], match, SEEDS[0]
            ),
        }
    return {"coverage": coverage, "means": means, "effects": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    matches = pd.read_parquet(args.model / "matches.parquet")
    query = pd.read_parquet(
        args.model / "targets_meta.parquet", columns=["event_id", "team_id", "period"]
    )
    stream = pd.read_parquet(
        args.model / "events_in.parquet",
        columns=["event_id", "team_id", "period", "player_id", "sub_event_name"],
    )
    query = query.set_index("event_id", verify_integrity=True)
    stream = stream.set_index("event_id", verify_integrity=True)
    report = {view: score_view(args.runs, view, matches, query, stream) for view in ("main", "lag")}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
