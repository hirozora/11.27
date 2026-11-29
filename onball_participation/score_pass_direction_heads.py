"""Score the two direction heads on every eligible development action."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import SEEDS, contrast
from evaluate_events import PASS, confusion
from score_ownership import measures

ARMS = ("shared", "role", "personal")
PAIRS = [("shared", "personal"), ("role", "personal"), ("shared", "role")]


def score_view(root, view):
    keys = None
    metrics, losses, matches = {}, {}, {}
    for seed in SEEDS:
        folder = root / f"{view}_{seed}"
        for arm in ARMS:
            with np.load(folder / f"{arm}.npz") as data:
                ids = tuple(data[k] for k in ("match", "event", "action"))
                if keys is None:
                    keys = ids
                    assert len(set(zip(*ids[:2]))) == len(ids[0])
                for actual, expected in zip(ids, keys):
                    np.testing.assert_array_equal(actual, expected)
                match, _, y = ids
                passed = np.isin(y, PASS)
                truth = np.searchsorted(PASS, y[passed])
                oracle = data["oracle"][passed]
                for variant in ("raw", "predicted"):
                    p = data[variant]
                    arrays, info = measures(p, y)
                    dirs = p[passed][:, PASS].argmax(1)
                    table = confusion(truth, dirs, 4)
                    stats = {k: float(v.mean()) for k, v in arrays.items()}
                    stats.update(
                        macro_f1=info["macro_f1"],
                        direction_confusion=table["matrix"],
                        direction_support=table["support"],
                        lateral_first=float((dirs == 2).mean()),
                    )
                    if variant == "predicted":
                        stats["oracle_direction_nll"] = float(
                            -np.log(
                                oracle[np.arange(len(truth)), truth].astype(float)
                            ).mean()
                        )
                    tag = f"{arm}_{variant}"
                    metrics.setdefault(tag, []).append(stats)
                    losses.setdefault(tag, []).append(arrays)
                    if variant == "predicted":
                        by_game = []
                        for mid in np.unique(match):
                            ix = match == mid
                            ip = ix[passed]
                            counts = confusion(truth[ip], dirs[ip], 4)
                            by_game.append(
                                dict(
                                    match=int(mid),
                                    actions=int(ix.sum()),
                                    passes=int(ip.sum()),
                                    direction_confusion=counts["matrix"],
                                    confusion=confusion(y[ix], p[ix].argmax(1), 13)[
                                        "matrix"
                                    ],
                                    sums={
                                        k: float(
                                            v[ip if k == "direction" else ix].sum()
                                        )
                                        for k, v in arrays.items()
                                    },
                                )
                            )
                        matches[f"{arm}_{seed}"] = by_game
    effects = {}
    for before, after in PAIRS:
        for variant in ("raw", "predicted"):
            a = losses[f"{before}_{variant}"]
            b = losses[f"{after}_{variant}"]
            deltas = {}
            for metric in ("nll13", "folded", "direction", "accuracy"):
                delta = np.stack([x[metric] - y[metric] for x, y in zip(a, b)])
                deltas[metric] = delta if metric != "accuracy" else -delta
            np.testing.assert_allclose(
                deltas["nll13"].mean(1),
                passed.mean() * deltas["direction"].mean(1),
                atol=2e-6,
                rtol=0,
            )
            effects[f"{before}_{after}_{variant}"] = {
                k: contrast(v, match[passed] if k == "direction" else match, SEEDS[0])
                for k, v in deltas.items()
            }
            if variant == "predicted":
                games = []
                for mid in np.unique(match):
                    ix = match == mid
                    games.append(
                        dict(
                            match=int(mid),
                            actions=int(ix.sum()),
                            passes=int((ix & passed).sum()),
                            gains={
                                k: v[:, ix[passed] if k == "direction" else ix]
                                .mean(1)
                                .tolist()
                                for k, v in deltas.items()
                            },
                        )
                    )
                matches[f"{before}_to_{after}"] = games
    return dict(per_seed=metrics, effects=effects), matches


def main(root):
    summary = {}
    report = [
        "# 普通传球方向头的十三类开发结果",
        "",
        "真实执行者和起点用于训练及 oracle 诊断。正式指标覆盖所有可达动作，按三个种子等权平均。",
    ]
    for view in ("main", "lag"):
        result, matches = score_view(root, view)
        summary[view] = result
        (root / f"matches_{view}.json").write_text(json.dumps(matches, allow_nan=False))
        report += [
            "",
            f"## {view}",
            "",
            "| 模型 | 十三类 NLL | Top-1 | Macro-F1 | 方向 NLL | 已知人与区的方向 NLL |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            for var in ("raw", "predicted"):
                stats = result["per_seed"][f"{arm}_{var}"]
                columns = ["nll13", "accuracy", "macro_f1", "direction"]
                vals = [np.mean([s[k] for s in stats]) for k in columns]
                oracle = (
                    "—"
                    if var == "raw"
                    else f"{np.mean([s['oracle_direction_nll'] for s in stats]):.6f}"
                )
                report.append(
                    f"| {arm} {var} | {vals[0]:.6f} | {vals[1]:.2%} | {vals[2]:.2%} | {vals[3]:.6f} | {oracle} |"
                )
        report += [
            "",
            "| 配对比较 | 十三类 NLL 降幅 [95%] | Top-1 增益，百分点 [95%] |",
            "|---|---:|---:|",
        ]
        for a, b in PAIRS:
            eff = result["effects"][f"{a}_{b}_predicted"]
            cells = []
            for k, scale in [("nll13", 1), ("accuracy", 100)]:
                v = eff[k]
                lo, hi = v["interval"]
                cells.append(
                    f"{scale*v['gain']:+.6f} [{scale*lo:+.6f}, {scale*hi:+.6f}]"
                )
            report.append("| " + " | ".join([f"{a} → {b}", *cells]) + " |")
        report += [
            "",
            "| 模型 | 实际方向 | 样本数 | 判前 | 判回 | 判横 | 判原地 | 召回率 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            cm = np.mean(
                [
                    s["direction_confusion"]
                    for s in result["per_seed"][f"{arm}_predicted"]
                ],
                axis=0,
            )
            for i, name in enumerate(("前", "回", "横", "原地")):
                row = cm[i]
                report.append(
                    "| "
                    + " | ".join(
                        [
                            arm,
                            name,
                            str(round(row.sum())),
                            *[f"{c:.1f}" for c in row],
                            f"{row[i]/row.sum():.2%}",
                        ]
                    )
                    + " |"
                )

    def wins(a, b, k):
        key = f"{a}_{b}_predicted"
        return (
            summary["main"]["effects"][key][k]["interval"][0] > 0
            and summary["lag"]["effects"][key][k]["gain"] > 0
        )

    chosen = (
        "personal"
        if wins("shared", "personal", "nll13") and wins("role", "personal", "nll13")
        else "role" if wins("shared", "role", "nll13") else "shared"
    )
    report += ["", "## 预定判据", "", f"按十三类 NLL 判据，下一轮采用 {chosen}。"]
    for a, b in PAIRS:
        report.append(
            f"{a} → {b} 的准确率提升判据{'成立' if wins(a,b,'accuracy') else '未达到'}。"
        )
    (root / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    (root / "RESULTS.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
