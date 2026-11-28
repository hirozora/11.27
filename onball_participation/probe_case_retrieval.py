"""Replay frozen event heads with uniform or context-weighted training cases on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build import ACTION13_NAMES
from evaluate import SEEDS, contrast
from evaluate_events import PASS, confusion
from train_events import EventModel, center_log, role_prior


def load_model(path):
    model = EventModel(13)
    model.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))
    return model.eval()


def context_keys(model, features, train, valid):
    def encode(rows):
        return torch.cat(
            [model.encode_context(features, i) for i in torch.from_numpy(rows).split(512)]
        ).numpy()

    train_key, query = encode(train), encode(valid)
    mean = train_key.mean(axis=0, dtype=np.float64).astype(np.float32)
    for keys in (train_key, query):
        keys -= mean
        norms = np.linalg.norm(keys, axis=1, keepdims=True)
        assert (norms > 0).all()
        keys /= norms
    return train_key, query


def case_bank(entity, zone, action, keys, size):
    shape = (size, 9, 13)
    counts = np.zeros(shape, dtype=np.int64)
    key_sum = np.zeros((*shape, keys.shape[1]), dtype=np.float32)
    np.add.at(counts, (entity, zone, action), 1)
    np.add.at(key_sum, (entity, zone, action), keys)
    return counts, key_sum


def weight_cases(counts, key_sum, entity, query):
    # Sum of (1 + cosine) over each outcome's cases, exactly representable by two sums.
    base = counts[entity]
    weighted = base + np.einsum("bd,bizyd->bizy", query, key_sum[entity])
    assert (weighted >= 0).all()
    total = base.sum(axis=-1, keepdims=True)
    weighted_total = weighted.sum(axis=-1, keepdims=True)
    assert (weighted_total[total > 0] > 0).all()
    scale = np.divide(total, weighted_total, out=np.zeros_like(weighted_total), where=total > 0)
    return base, weighted * scale


def branch_predictions(model, logits, frequencies, joint, slot, zone):
    profile = torch.from_numpy(center_log(frequencies))
    branch = (logits[:, None, None, :] + model.area.weight + model.profile(profile)).softmax(-1)
    b = torch.arange(len(slot))
    actor_weights = joint[b, slot]
    return {
        "predicted": (joint.unsqueeze(-1) * branch).sum((1, 2)).numpy(),
        "known_actor": (
            (actor_weights / actor_weights.sum(1, keepdim=True)).unsqueeze(-1) * branch[b, slot]
        )
        .sum(1)
        .numpy(),
        "known_both": branch[b, slot, zone].numpy(),
    }


def probe_arm(arm, run, features, valid, bank, candidate, role, parent, query, joint, slot, zone):
    model = load_model(run / arm)
    output = {"uniform": {}, "weighted": {}}
    for j in torch.arange(len(valid)).split(256):
        ix = j.numpy()
        logits = model.context_logits(features, torch.from_numpy(valid[ix]))
        uniform, weighted = weight_cases(*bank, candidate[ix], query[ix])
        prior = parent[role[ix]] if arm == "personal" else parent
        denominator = uniform.sum(axis=-1, keepdims=True) + 50
        for mode, count in (("uniform", uniform), ("weighted", weighted)):
            frequencies = (count + 50 * prior) / denominator
            pred = branch_predictions(model, logits, frequencies, joint[j], slot[j], zone[j])
            for name, p in pred.items():
                output[mode].setdefault(name, []).append(p)
    return {
        mode: {k: np.concatenate(v) for k, v in probs.items()} for mode, probs in output.items()
    }


def score(probs, action):
    for p in probs.values():
        assert (p > 0).all()
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-6)
    rows = np.arange(len(action))
    losses = {k: -np.log(p[rows, action].astype(np.float64)) for k, p in probs.items()}
    p = probs["predicted"].astype(np.float64)
    simple = np.isin(action, PASS)
    coarse = np.where(simple, p[:, PASS].sum(axis=1), p[rows, action])
    losses["folded"] = -np.log(coarse)
    losses["direction"] = losses["predicted"][simple] - losses["folded"][simple]
    metrics = {key: float(value.mean()) for key, value in losses.items()}
    metrics["macro_f1"] = float(confusion(action, p.argmax(axis=1), 13)["macro_f1"])
    return losses, metrics


@torch.inference_mode()
def check_view(view, data, runs, matches):
    with np.load(data / f"{view}.npz") as src:
        np.testing.assert_array_equal(src["action13_names"], ACTION13_NAMES)
        match, event, player, group, val, slot, zone, action = (
            src[k] for k in ("match", "event", "player", "group", "val", "slot", "zone", "action13")
        )
        features = {k: torch.from_numpy(src[k]) for k in ("token", "age", "wzone", "context")}
    meta = matches.loc[match]
    np.testing.assert_array_equal(meta.block == "model_validation", val)
    assert meta.date[~val].max() < meta.date[val].min()
    train, valid = (np.flatnonzero((slot >= 0) & split) for split in (~val, val))
    ids = np.unique(player)
    train_player = np.searchsorted(ids, player[train, slot[train]])
    train_role = group[train, slot[train]]
    candidate = np.searchsorted(ids, player[valid])
    role = group[valid]
    y = action[valid]
    actual_slot = torch.from_numpy(slot[valid]).long()
    actual_zone = torch.from_numpy(zone[valid]).long()
    metrics, gains, uniform_error = {}, {}, {}
    for seed in SEEDS:
        run = runs / f"{view}_{seed}"
        train_key, query = context_keys(load_model(run / "context"), features, train, valid)
        with np.load(run / "participants.npz") as src:
            np.testing.assert_array_equal(src["match"], match[valid])
            np.testing.assert_array_equal(src["event"], event[valid])
            np.testing.assert_array_equal(src["player"], player[valid])
            joint = torch.from_numpy(src["joint"])
        role_bank = case_bank(train_role, zone[train], action[train], train_key, 8)
        pooled = role_bank[0].sum(axis=0) + 1
        parents = {
            "role": pooled / pooled.sum(axis=-1, keepdims=True),
            "personal": role_prior(role_bank[0]),
        }
        player_bank = case_bank(train_player, zone[train], action[train], train_key, len(ids))
        for arm, bank, entity in (("role", role_bank, role), ("personal", player_bank, candidate)):
            output = probe_arm(
                arm,
                run,
                features,
                valid,
                bank,
                entity,
                role,
                parents[arm],
                query,
                joint,
                actual_slot,
                actual_zone,
            )
            with np.load(run / arm / "validation.npz") as archived:
                np.testing.assert_array_equal(archived["event"], event[valid])
                np.testing.assert_array_equal(archived["match"], match[valid])
                for key, p in output["uniform"].items():
                    np.testing.assert_allclose(p, archived[key], atol=1e-6, rtol=1e-6)
                    uniform_error[arm] = max(
                        uniform_error.get(arm, 0.0), float(np.abs(p - archived[key]).max())
                    )
            losses = {}
            for mode, preds in output.items():
                losses[mode], summary = score(preds, y)
                metrics.setdefault(f"{arm}_{mode}", []).append(summary)
            for key in losses["uniform"]:
                change = losses["uniform"][key] - losses["weighted"][key]
                gains.setdefault(arm, {}).setdefault(key, []).append(change)
        print(f"{view} {seed}", flush=True)
    pairs = {arm: {k: np.stack(v) for k, v in values.items()} for arm, values in gains.items()}
    pairs["personal_minus_role_gain"] = {
        k: pairs["personal"][k] - pairs["role"][k] for k in pairs["role"]
    }
    contrasts = {
        arm: {
            k: contrast(
                v, match[valid][np.isin(y, PASS)] if k == "direction" else match[valid], SEEDS[0]
            )
            for k, v in values.items()
        }
        for arm, values in pairs.items()
    }
    return {
        "training_cases": len(train),
        "validation_actions": len(valid),
        "per_seed": metrics,
        "paired_gain": contrasts,
        "uniform_max_abs_error": uniform_error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "runs", "matches", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--view", choices=("main", "lag"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    matches = pd.read_parquet(args.matches).set_index("match_id")
    result = check_view(args.view, args.data, args.runs, matches)
    args.out.write_text(
        json.dumps({"view": args.view, "seeds": list(SEEDS), **result}, indent=2, allow_nan=False)
        + "\n"
    )
