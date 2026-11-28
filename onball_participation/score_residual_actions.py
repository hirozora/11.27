"""Report paired development comparisons of the three residual-action arms."""

import argparse
import json
from pathlib import Path
import numpy as np
from evaluate import contrast, SEEDS
from probe_case_retrieval import score
from evaluate_events import PASS


def summarize(root, view):
    metrics = {}
    scales = []
    run_rows = []
    archive = None
    for seed in SEEDS:
        path = root / f"{view}_{seed}"
        run = json.loads((path / "run.json").read_text())
        assert (run["view"], run["seed"]) == (view, seed)
        scales.append({k: run["scales"][k][0] for k in ("B", "C")})
        with np.load(path / "validation.npz") as f:
            columns = tuple(f[k] for k in ("event", "match", "action"))
            if archive is None:
                archive = columns
            else:
                for x, y in zip(archive, columns):
                    np.testing.assert_array_equal(x, y)
            event, match, y = columns
            assert len(y) == {"main": 64975, "lag": 64966}[view]
            row = {}
            for arm in ("A", "B", "C", "swap"):
                probs = {
                    k: f[arm + s]
                    for k, s in (
                        ("predicted", ""),
                        ("known_actor", "_actor"),
                        ("known_both", "_both"),
                    )
                }
                losses, row[arm] = score(probs, y)
                for k, v in losses.items():
                    metrics.setdefault(arm, {}).setdefault(k, []).append(v)
            run_rows.append(row)
    summary = {
        a: {k: float(np.mean([row[a][k] for row in run_rows])) for k in run_rows[0][a]}
        for a in metrics
    }
    pairs = {}
    for left, right in (("A", "C"), ("B", "C"), ("swap", "C"), ("A", "B")):
        pairs[left + "-" + right] = {
            k: contrast(
                np.stack(v) - np.stack(metrics[right][k]),
                match[np.isin(y, PASS)] if k == "direction" else match,
                SEEDS[0],
            )
            for k, v in metrics[left].items()
        }
    return dict(
        actions=len(event),
        seeds=list(SEEDS),
        scales=scales,
        means=summary,
        per_seed=run_rows,
        gains=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    root = p.parse_args().runs
    result = {v: summarize(root, v) for v in ("main", "lag")}
    lines = [
        "# 角色与个人动作偏差的开发集对照",
        "",
        "A 为原模型，B 为角色修正，C 为个人修正。swap 交换同队同角色球员的偏差方向。",
    ]
    for view, s in result.items():
        lines.extend(
            [
                "",
                f"## {view}",
                "",
                f"三个种子的角色修正系数依次为 {[v['B'] for v in s['scales']]}，个人修正系数为 {[v['C'] for v in s['scales']]}。",
                "",
                "| 组别 | 十三类 NLL | 折叠十类 NLL | 普通传球方向 NLL | 给定执行者 | 给定执行者和区域 | Macro-F1 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a, m in s["means"].items():
            lines.append(
                f"| {a} | {m['predicted']:.6f} | {m['folded']:.6f} | {m['direction']:.6f} | {m['known_actor']:.6f} | {m['known_both']:.6f} | {m['macro_f1']:.2%} |"
            )
        for pair, metrics in s["gains"].items():
            d = metrics["predicted"]
            lines.extend(
                [
                    "",
                    f"{pair} 的 NLL 配对差为 {d['gain']:+.6f}，95% 区间为 [{d['interval'][0]:+.6f}, {d['interval'][1]:+.6f}]。",
                ]
            )
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")
