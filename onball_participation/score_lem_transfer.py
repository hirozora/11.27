"""Score aligned LEM probabilities on both cohorts; bootstrap complete matches."""

import argparse
import json
from pathlib import Path
import numpy as np
from evaluate import SEEDS, contrast
from evaluate_events import PASS, confusion


def measures(p, y):
    np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=2e-6)
    assert np.isfinite(p).all() and p.min() > 0
    i = np.arange(len(y))
    mass = p[:, PASS].sum(1)
    ordinary = np.isin(y, PASS)
    nll = -np.log(p[i, y])
    coarse = -np.log(np.where(ordinary, mass, p[i, y]))
    direction = nll[ordinary] - coarse[ordinary]
    hit = (p.argmax(1) == y).astype(float)
    return dict(nll=nll, folded=coarse, direction=direction, hit=hit), confusion(
        y, p.argmax(1), 13
    )


def score(out):
    summary = {}
    lines = [
        "# Unified-LEM 十三类开发结果",
        "",
        "降幅取前一组 NLL 减去后一组 NLL。主比较为 C 对 D。",
    ]
    for view in ("main", "lag"):
        records = {}
        reference = None
        for seed in SEEDS:
            for arm in "ABCD":
                with np.load(out / f"{view}_{seed}" / f"{arm}.npz") as f:
                    keys = [f[k] for k in ("event", "match", "action", "reachable")]
                    if reference is None:
                        reference = keys
                    for actual, expected in zip(keys, reference):
                        np.testing.assert_array_equal(actual, expected)
                    for version in ("raw", "predicted") + (
                        ("swap",) if arm in "CD" else ()
                    ):
                        records.setdefault((arm, version), []).append(f[version])
        event, match, y, reachable = reference
        assert len(np.unique(event)) == len(y) == 65133 and len(np.unique(match)) == 57
        assert reachable.sum() == {"main": 64975, "lag": 64966}[view]
        summary[view] = {}
        for cohort, mask in (("all", np.ones(len(y), bool)), ("reachable", reachable)):
            target = y[mask]
            mid = match[mask]
            means = {}
            losses = {}
            by_match = {}
            for (arm, ver), arrays in records.items():
                name = f"{arm}_{ver}"
                means[name] = []
                losses[name] = []
                by_match[name] = []
                for p in arrays:
                    prob = p[mask]
                    m, c = measures(prob, target)
                    means[name].append(
                        {k: float(v.mean()) for k, v in m.items()}
                        | dict(macro_f1=float(c["macro_f1"]))
                    )
                    losses[name].append(m)
                    by_match[name].append(
                        {
                            int(game): dict(
                                n=int(inside.sum()),
                                nll_sum=float(m["nll"][inside].sum()),
                                correct=int(m["hit"][inside].sum()),
                                confusion=confusion(
                                    target[inside], prob[inside].argmax(1), 13
                                )["matrix"],
                            )
                            for game in np.unique(mid)
                            for inside in [mid == game]
                        }
                    )
            effects = {}
            pairs = [
                (l + "_predicted", r + "_predicted")
                for l, r in ("AB", "BC", "CD", "AD")
            ]
            pairs += [(a + "_swap", a + "_predicted") for a in "CD"]
            for l, r in pairs:
                effects[l + "__" + r] = {}
                for metric in ("nll", "hit", "folded", "direction"):
                    delta = np.stack(
                        [a[metric] - b[metric] for a, b in zip(losses[l], losses[r])]
                    )
                    if metric == "hit":
                        delta = -delta
                    games = mid[np.isin(target, PASS)] if metric == "direction" else mid
                    effects[l + "__" + r][metric] = contrast(delta, games, SEEDS[0])
            (out / f"matches_{view}_{cohort}.json").write_text(
                json.dumps(by_match) + "\n"
            )
            summary[view][cohort] = dict(
                events=len(target), per_seed=means, effects=effects
            )
            lines += [
                "",
                f"## {view} · {cohort} · {len(target):,} 个动作",
                "",
                "| 模型 | 十三类 NLL | Top-1 | Macro-F1 | 十类 NLL | 普通传球方向 NLL |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for arm in "ABCD":
                ms = means[arm + "_predicted"]
                lines.append(
                    "| "
                    + arm
                    + " | "
                    + " | ".join(
                        f"{np.mean([s[k] for s in ms]):.5f}"
                        for k in ("nll", "hit", "macro_f1", "folded", "direction")
                    )
                    + " |"
                )
            lines += ["", "| 对照 | NLL 降幅 | 比赛配对 95% 区间 |", "|---|---:|---:|"]
            for key, v in effects.items():
                d = v["nll"]
                lo, hi = d["interval"]
                lines.append(f"| {key} | {d['gain']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    main = summary["main"]["all"]["effects"]["C_predicted__D_predicted"]["nll"]
    lag = summary["lag"]["all"]["effects"]["C_predicted__D_predicted"]["nll"]
    passed = main["interval"][0] > 0 and lag["gain"] > 0
    summary["primary_supported"] = passed
    lines += [
        "",
        (
            "开发集支持预设的候选汇总增益判据。"
            if passed
            else "开发集未达到预设的候选汇总增益判据。"
        ),
    ]
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    score(p.parse_args().out)
