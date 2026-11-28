"""Report action-weighted paired effects for the four predeclared configurations."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import SEEDS, contrast
from evaluate_events import PASS, confusion
from score_direction import event_losses


def measures(p, y):
    loss = event_losses(p, y)
    loss["accuracy"] = (p.argmax(1) == y).astype(float)
    folded = p[:, :10].copy()
    folded[:, 0] = p[:, PASS].sum(1)
    prediction = folded.argmax(1)
    simple = np.isin(y, PASS)
    touch = y == 9
    return loss, dict(
        macro_f1=float(confusion(y, p.argmax(1), 13)["macro_f1"]),
        touch_to_simple=float((prediction[touch] == 0).mean()),
        simple_to_touch=float((prediction[simple] == 9).mean()),
    )


def summarize(root, runs, view):
    records = []
    for seed in SEEDS:
        name = f"{view}_{seed}"
        arrays = {}
        known = {}
        with np.load(
            runs / "team_match_position/study" / f"match_{name}_C" / "validation.npz"
        ) as f:
            arrays["C"] = f["action_event"]
            match, event, y = f["match"], f["event"], f["action"]
        with np.load(runs / "direction/player" / name / "111/events.npz") as f:
            np.testing.assert_array_equal(f["event"], event)
            arrays["personal"] = f["predicted"]
        for arm in ("R1", "R2", "P1", "P2"):
            with np.load(root / name / arm / "validation.npz") as f:
                for k, ref in (("match", match), ("event", event), ("action", y)):
                    np.testing.assert_array_equal(f[k], ref)
                arrays[arm] = f["predicted"]
                known[arm] = event_losses(f["known_actor"], y)["nll13"]
                if arm == "P2":
                    arrays["swap"] = f["swap"]
                    eligible = f["exchangeable"]
        keys = (match, event, y, eligible)
        if records:
            for old, new in zip(alignment, keys):
                np.testing.assert_array_equal(old, new)
        alignment = keys
        rows = {}
        for arm, p in arrays.items():
            scores, other = measures(p, y)
            if arm in known:
                scores["known_actor"] = known[arm]
            rows[arm] = (scores, other)
        records.append(rows)
    means = {}
    values = {}
    for arm in arrays:
        values[arm] = {k: np.stack([rec[arm][0][k] for rec in records]) for k in records[0][arm][0]}
        means[arm] = {k: float(v.mean()) for k, v in values[arm].items()}
        means[arm].update(
            {k: float(np.mean([rec[arm][1][k] for rec in records])) for k in records[0][arm][1]}
        )
    comparisons = {}
    pairs = (
        ("R2", "P2"),
        ("R1", "P1"),
        ("R1", "R2"),
        ("P1", "P2"),
        ("C", "P2"),
        ("personal", "P2"),
        ("swap", "P2"),
    )
    for before, after in pairs:
        effects = {}
        for k in values[before].keys() & values[after].keys():
            d = values[before][k] - values[after][k]
            effects[k] = contrast(
                -d if k == "accuracy" else d,
                match[np.isin(y, PASS)] if k == "direction" else match,
                SEEDS[0],
            )
        comparisons[before + "_to_" + after] = effects
    for k in ("nll13", "accuracy"):
        d = values["swap"][k] - values["P2"][k]
        comparisons.setdefault("swap_to_P2_exchangeable", {})[k] = contrast(
            (-d if k == "accuracy" else d)[:, eligible], match[eligible], SEEDS[0]
        )
    d = (values["R2"]["nll13"] - values["P2"]["nll13"]) - (
        values["R1"]["nll13"] - values["P1"]["nll13"]
    )
    comparisons["interaction"] = {"nll13": contrast(d, match, SEEDS[0])}
    return dict(
        matches=len(np.unique(match)),
        actions=len(y),
        exchangeable=int(eligible.sum()),
        means=means,
        comparisons=comparisons,
    )


def write_report(root, report):
    lines = [
        "# 候选球员历史归属与事件预测",
        "",
        "正的 NLL 降幅表示后组更好。区间按比赛配对重抽 10,000 次，三个种子分别评分后取平均。",
    ]
    for view, data in report.items():
        lines += [
            "",
            f"## {view}",
            "",
            f"{data['matches']} 场，{data['actions']:,} 个动作，其中 {data['exchangeable']:,} 个动作可交换历史。",
            "",
            "| 模型 | 十三类 NLL | 十类 NLL | 普通传球方向 NLL | 准确率 | Macro-F1 | Touch 判普通 | 普通判 Touch |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a, v in data["means"].items():
            lines.append(
                f"| {a} | {v['nll13']:.6f} | {v['folded']:.6f} | {v['direction']:.6f} | {v['accuracy']:.3%} | {v['macro_f1']:.3%} | {v['touch_to_simple']:.2%} | {v['simple_to_touch']:.2%} |"
            )
        lines += ["", "| 对照 | NLL 降幅 | 比赛配对 95% 区间 |", "|---|---:|---:|"]
        for name, metrics in data["comparisons"].items():
            c = metrics["nll13"]
            lines.append(
                f"| {name} | {c['gain']:+.6f} | [{c['interval'][0]:+.6f}, {c['interval'][1]:+.6f}] |"
            )
    c = report["main"]["comparisons"]
    ownership = c["R2_to_P2"]["nll13"]["interval"][0] > 0 and c["swap_to_P2"]["nll13"]["gain"] > 0
    performance = c["C_to_P2"]["nll13"]["interval"][0] > 0
    lines += [
        "",
        "主视图的预设动作归属判据" + ("成立。" if ownership else "尚未满足。"),
        "P2 相对冻结 C 的事件 NLL " + ("有稳定改善。" if performance else "尚未显示稳定改善。"),
        "准确率差及逐种子配对分数见同目录 summary.json。",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "runs"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    report = {v: summarize(a.out, a.runs, v) for v in ("main", "lag")}
    (a.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_report(a.out, report)
