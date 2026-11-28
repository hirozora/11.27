"""Compare two sets of three aligned development forecasts, paired by seed and match."""

import argparse
import json
from pathlib import Path

import numpy as np

from build import ACTION13_NAMES
from evaluate import SEEDS, contrast
from evaluate_events import PASS
from probe_case_retrieval import score


def read_forecasts(paths, key, event, match, action):
    if len(set(paths)) != len(paths):
        raise ValueError("Supply a separate forecast archive for each of the three seeds")
    losses, metrics = [], []
    for path in paths:
        with np.load(path) as f:
            np.testing.assert_array_equal(f["event"], event)
            np.testing.assert_array_equal(f["match"], match)
            p = f[key]
        if p.shape != (len(action), 13):
            raise ValueError(f"{path}: expected one 13-class forecast per target")
        per_action, averages = score({"predicted": p}, action)
        losses.append(per_action)
        metrics.append(averages)
    mean = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    return {k: np.stack([s[k] for s in losses]) for k in losses[0]}, dict(mean=mean, by_seed=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    for side in ("reference", "candidate"):
        parser.add_argument("--" + side, nargs=len(SEEDS), type=Path, required=True,
                            help="One validation archive per seed, in the order " + str(SEEDS))
        parser.add_argument("--" + side + "-key", default="predicted")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.data) as f:
        np.testing.assert_array_equal(f["action13_names"], ACTION13_NAMES)
        valid = f["val"] & (f["slot"] >= 0)
        event, match, action = (f[k][valid] for k in ("event", "match", "action13"))
    ref, ref_metrics = read_forecasts(args.reference, args.reference_key, event, match, action)
    cand, cand_metrics = read_forecasts(args.candidate, args.candidate_key, event, match, action)
    simple = np.isin(action, PASS)
    gains = {
        k: contrast(ref[k] - cand[k], match[simple] if k == "direction" else match, SEEDS[0])
        for k in ref
    }
    result = dict(
        seeds=SEEDS, data=str(args.data),
        reference=dict(files=list(map(str, args.reference)), key=args.reference_key, metrics=ref_metrics),
        candidate=dict(files=list(map(str, args.candidate)), key=args.candidate_key, metrics=cand_metrics),
        nll_gain=gains,
    )
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"13-class NLL gain {gains['predicted']['gain']:+.6f}, 95% CI {gains['predicted']['interval']}")


if __name__ == "__main__":
    main()
