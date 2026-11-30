"""Paired whole-match inference with model and metric selection confined to development."""

import argparse
import json
from pathlib import Path
import numpy as np
from formal_data import SEEDS
from formal_model import OUR_ARMS
from formal_baselines import EXTERNAL

ARMS = ("player", *EXTERNAL, *OUR_ARMS[1:])
TRACKS = ("native", "equal")
VIEWS = ("main", "lag")
METRICS = ("nll", "top1", "macro")


def counts(path, ref):
    with np.load(path) as f:
        keys = np.column_stack(
            [f[k] for k in ("match", "team", "period", "sec", "target_id", "action")]
        )
        if ref is not None:
            np.testing.assert_array_equal(keys, ref)
        match, y = f["match"], f["action"]
        ids, m = np.unique(match, return_inverse=True)
        assert len(ids) == 57 and len(np.unique(keys[:, :4], axis=0)) == len(y)
        lp = f["logp"]
        assert np.isfinite(lp).all() and np.allclose(
            np.exp(lp).sum(1), 1, atol=2e-6, rtol=0
        )
        loss = np.bincount(m, weights=-lp[np.arange(len(y)), y], minlength=len(ids))
        cm = np.bincount(
            m * 169 + y * 13 + lp.argmax(1), minlength=len(ids) * 169
        ).reshape(len(ids), 169)
        return np.column_stack([loss, cm]), keys


def bootstrap_stats(stats, weights):
    # Recompute the pooled confusion matrix and Macro-F1 for each resample and seed.
    total = np.zeros((len(weights), 3))
    for s in stats:
        for j in range(0, len(weights), 256):
            v = weights[j : j + 256] @ s
            cm = v[:, 1:].reshape(-1, 13, 13)
            tp = cm.diagonal(axis1=1, axis2=2)
            n = cm.sum((1, 2))
            total[j : j + len(v)] += np.column_stack(
                (
                    v[:, 0] / n,
                    tp.sum(1) / n,
                    (2 * tp / (cm.sum(1) + cm.sum(2)).clip(min=1)).mean(1),
                )
            )
    return total / len(stats)


def score(a):
    if a.split == "test":
        decision = json.loads((a.root / "development.json").read_text())
        if not decision["unlock_test"]:
            raise ValueError("development gate closed")
        candidates = [decision["metric"]]
    else:
        candidates = ["top1", "macro"]
    rng = np.random.default_rng(20260715)
    w = rng.multinomial(57, np.ones(57) / 57, size=10000).astype(float)
    weights = np.vstack((np.ones(57), w))
    result = {}
    reference = None
    for metric in candidates:
        reports = {}
        gains = {}
        standardized = []
        for track in TRACKS:
            for view in VIEWS:
                key = track + "_" + view
                models = {}
                scores = {}
                for arm in ARMS:
                    arrays = []
                    for seed in SEEDS:
                        location = a.root / "runs" / track / view / f"{arm}_{seed}"
                        stat, reference = counts(
                            location / f"{a.split}_{metric}.npz", reference
                        )
                        arrays.append(stat)
                    estimate = bootstrap_stats(arrays, weights)
                    scores[arm] = estimate
                    cm = np.array(arrays)[:, :, 1:].sum(1).reshape(3, 13, 13)
                    f1 = (
                        2
                        * cm.diagonal(axis1=1, axis2=2)
                        / (cm.sum(1) + cm.sum(2)).clip(min=1)
                    )
                    models[arm] = dict(
                        zip(METRICS, estimate[0].tolist()),
                        f1_by_class=f1.mean(0).tolist(),
                        support_by_class=cm[0].sum(1).astype(int).tolist(),
                    )
                reports[key] = models
                for baseline in ARMS[1:]:
                    diff = (scores["player"] - scores[baseline]) * [-1, 1, 1]
                    gains[key, baseline] = diff
                    if view == "main" and baseline in EXTERNAL:
                        col = METRICS.index(metric)
                        sd = diff[1:, col].std(ddof=1)
                        standardized.append(diff[0, col] / max(sd, 1e-12))
        # One simultaneous family includes both metrics, six external rivals, both histories and views.
        family = [
            (key, b, col)
            for (key, b) in gains
            if b in EXTERNAL
            for col in (0, METRICS.index(metric))
        ]
        d = np.column_stack([gains[k, b][:, col] for k, b, col in family])
        sd = d[1:].std(0, ddof=1)
        critical = float(
            np.quantile(np.max(np.abs(d[1:] - d[0]) / sd.clip(min=1e-12), axis=1), 0.95)
        )
        lower = d[0] - critical * sd
        upper = d[0] + critical * sd
        comparisons = {key: {} for key in reports}
        for (key, b), diff in gains.items():
            comparisons[key][b] = {
                m: dict(
                    gain=float(diff[0, j]),
                    paired95=np.quantile(diff[1:, j], [0.025, 0.975]).tolist(),
                )
                for j, m in enumerate(METRICS)
            }
        for ix, (key, b, col) in enumerate(family):
            comparisons[key][b][METRICS[col]]["simultaneous95"] = [
                float(lower[ix]),
                float(upper[ix]),
            ]
        result[metric] = dict(
            scores=reports,
            comparisons=comparisons,
            worst_standardized_gain=min(standardized),
            critical=critical,
            positive_main=all(
                d[0, i] > 0
                for i, (key, _, _) in enumerate(family)
                if key.endswith("main")
            ),
            positive_lag=all(
                d[0, i] > 0
                for i, (key, _, _) in enumerate(family)
                if key.endswith("lag")
            ),
            clears_main_bounds=all(
                lower[i] > 0
                for i, (key, _, _) in enumerate(family)
                if key.endswith("main")
            ),
        )
    choice = max(candidates, key=lambda m: result[m]["worst_standardized_gain"])
    r = result[choice]
    report = dict(metric=choice, results=result)
    if a.split == "dev":
        report["unlock_test"] = bool(r["positive_main"] and r["positive_lag"])
    else:
        report["confirmed"] = bool(r["clears_main_bounds"] and r["positive_lag"])
    path = a.root / ("development.json" if a.split == "dev" else "sealed_score.json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(path, choice, report.get("unlock_test", report.get("confirmed")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    score(p.parse_args())
