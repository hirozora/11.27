"""Replay the planned history-marker contrast and separate actor and zone probabilities."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import SEEDS, contrast
from score_direction import checked_curve, dataset, event_branches, rank
from train_events import action_profiles


def score_view(data, runs, matches, view):
    x = dataset(data, runs, view)
    with np.load(data / f"{view}.npz") as src:
        valid = src["val"] & (src["slot"] >= 0)
        _, _, _, table, key = action_profiles(
            matches,
            *[src[k] for k in ("match", "val", "slot", "zone", "action13", "player", "group")],
        )
        tables = (
            {k: torch.as_tensor(src[k][valid]) for k in ("token", "wzone", "age", "context")},
            torch.tensor(table),
            torch.tensor(key[valid]).long(),
        )

    actor, zone, action = x["slot"], x["zone"], x["action13"]
    previous = x["last"].astype(int)
    b = np.arange(len(actor))
    pass_rows = b[x["delivered"] > 0]
    assert (previous[pass_rows] >= 0).all()
    repeat = previous[pass_rows] == actor[pass_rows]
    switch = pass_rows[~repeat]
    repeat_rows = pass_rows[repeat]
    axes = {
        "repeat_binary": pass_rows,
        "repeat_actor": repeat_rows,
        "switch_conditional": switch,
        "switch_top1": switch,
    }
    metrics = {}
    cross = {}
    movement = {"actor_tv": [], "event_tv_fixed_zone_head": []}
    for seed in SEEDS:
        branches = event_branches(data, view, seed, tables)
        truth = np.take_along_axis(branches, action[:, None, None, None], axis=3)[..., 0]
        paths = {"archived": data / "event13" / f"{view}_{seed}" / "participants.npz"}
        for arm in ("000", "100"):
            paths[arm] = runs / "player" / f"{view}_{seed}" / arm / "validation.npz"
        who, where = {}, {}
        for arm, path in paths.items():
            with np.load(path) as f:
                for name in ("match", "event", "player"):
                    np.testing.assert_array_equal(f[name], x[name])
                joint = f["joint"].astype(np.float64)
            np.testing.assert_allclose(joint.sum((1, 2)), 1, atol=2e-6)
            p = joint.sum(2)
            who[arm] = p
            where[arm] = np.divide(
                joint, p[:, :, None], out=np.zeros_like(joint), where=p[:, :, None] > 0
            )
            old_actor = p[pass_rows, previous[pass_rows]]
            alternatives = p[switch].copy()
            alternatives[np.arange(len(switch)), previous[switch]] = 0
            alternatives /= alternatives.sum(1, keepdims=True)
            actor_loss = -np.log(p[b, actor])
            event_prob = np.einsum("biz,biz->b", joint, truth)
            if arm == "archived":
                with np.load(path.parent / "personal" / "validation.npz") as ref:
                    np.testing.assert_array_equal(ref["event"], x["event"])
                    np.testing.assert_allclose(event_prob, ref["predicted"][b, action], atol=2e-6)
            else:
                assert abs(actor_loss.mean() - checked_curve(path.parent)) < 1e-5
            results = {
                "actor": actor_loss,
                "top1": rank(p, actor)[0],
                "zone_given_actor": -np.log(where[arm][b, actor, zone]),
                "repeat_binary": -np.log(np.where(repeat, old_actor, 1 - old_actor)),
                "repeat_actor": actor_loss[repeat_rows],
                "switch_conditional": -np.log(alternatives[np.arange(len(switch)), actor[switch]]),
                "switch_top1": rank(alternatives, actor[switch])[0],
                "event13": -np.log(event_prob),
            }
            for name, values in results.items():
                metrics.setdefault(arm, {}).setdefault(name, []).append(values)
        for label, actor_arm, zone_arm in (
            ("actor_only", "100", "000"),
            ("zone_only", "000", "100"),
        ):
            prob = np.einsum("bi,biz,biz->b", who[actor_arm], where[zone_arm], truth)
            cross.setdefault(label, []).append(-np.log(prob))
        # Keep the conditional zone predictor fixed when measuring the response to actor mass.
        candidate_actions = np.einsum("biz,bizy->biy", where["000"], branches)
        actor_shift = who["100"] - who["000"]
        event_shift = np.einsum("bi,biy->by", actor_shift, candidate_actions)
        old_true = np.exp(-metrics["000"]["event13"][-1])
        new_true = np.exp(-cross["actor_only"][-1])
        np.testing.assert_allclose(event_shift[b, action], new_true - old_true, atol=1e-12)
        actor_tv = np.abs(actor_shift).sum(1) / 2
        event_tv = np.abs(event_shift).sum(1) / 2
        assert (event_tv <= actor_tv + 1e-7).all()
        movement["actor_tv"].append(actor_tv)
        movement["event_tv_fixed_zone_head"].append(event_tv)
        del branches, candidate_actions

    scores = {a: {k: np.stack(vals) for k, vals in m.items()} for a, m in metrics.items()}
    n00 = scores["000"]["event13"]
    n11 = scores["100"]["event13"]
    n10, n01 = np.stack(cross["actor_only"]), np.stack(cross["zone_only"])
    paired = {}
    for left, right in (("000", "100"), ("archived", "100")):
        effects = {}
        for name, base in scores[left].items():
            delta = base - scores[right][name]
            if name in ("top1", "switch_top1"):
                delta = -delta
            effects[name] = contrast(delta, x["match"][axes.get(name, b)], SEEDS[0])
        paired[f"{left}_to_{right}"] = effects
    attribution = {
        "actor_only": n00 - n10,
        "zone_only": n00 - n01,
        "actor_average_over_orders": ((n00 - n10) + (n01 - n11)) / 2,
        "zone_average_over_orders": ((n00 - n01) + (n10 - n11)) / 2,
    }
    np.testing.assert_allclose(
        attribution["actor_average_over_orders"] + attribution["zone_average_over_orders"],
        n00 - n11,
        atol=1e-12,
    )
    return {
        "actions": len(b),
        "matches": len(np.unique(x["match"])),
        "pass_actions": len(pass_rows),
        "repeat": len(repeat_rows),
        "switched": len(switch),
        "means": {a: {k: float(v.mean()) for k, v in m.items()} for a, m in scores.items()},
        "paired": paired,
        "event13_attribution": {
            k: contrast(v, x["match"], SEEDS[0]) for k, v in attribution.items()
        },
        "probability_movement": {
            k: contrast(np.stack(v), x["match"], SEEDS[0]) for k, v in movement.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "runs", "matches", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    matches = pd.read_parquet(args.matches)
    report = {view: score_view(args.data, args.runs, matches, view) for view in ("main", "lag")}
    args.out.write_text(
        json.dumps({"seeds": list(SEEDS), **report}, indent=2, allow_nan=False) + "\n"
    )
