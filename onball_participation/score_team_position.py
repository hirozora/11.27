"""Score paired forecasts after all configurations finish."""

import argparse
import json
from pathlib import Path
import numpy as np
from evaluate import SEEDS, contrast
from evaluate_events import confusion


def losses(f, suffix):
    row = np.arange(len(f["event"]))
    action, zone = f["action"], f["zone"]
    result = {}
    for name, target in [
        ("region_conditional", zone),
        ("region_event", action),
        ("action_conditional", action),
        ("action_event", action),
    ]:
        p = f[name + suffix]
        np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0)
        result[name] = -np.log(p[row, target].astype("float64"))
    result["region_joint"] = -np.log(f["region_joint_true" + suffix].astype("float64"))
    assert all(np.isfinite(x).all() for x in result.values())
    f1 = {
        k: confusion(action, f[k + suffix].argmax(1), 13)["macro_f1"]
        for k in ("region_event", "action_event")
    }
    return result, f1


def summarize(root, window, view):
    arms = "ABCD" if window == "match" else "CD"
    metrics = {}
    scores = {}
    alignment = None
    for arm in arms:
        for seed in SEEDS:
            run = root / f"{window}_{view}_{seed}_{arm}"
            with np.load(run / "validation.npz") as f:
                cols = tuple(
                    f[k]
                    for k in (
                        "match",
                        "event",
                        "slot",
                        "zone",
                        "action",
                        "player",
                        "counts",
                        "exchangeable",
                    )
                )
                if alignment is None:
                    alignment = cols
                else:
                    for x, y in zip(cols, alignment):
                        np.testing.assert_array_equal(x, y)
                for suffix in ["", "_swap"] if arm == "D" else [""]:
                    loss, f1 = losses(f, suffix)
                    if not suffix:
                        for task, key in [
                            ("action", "action_event"),
                            ("region", "region_conditional"),
                        ]:
                            curve = json.loads(
                                (run / (task + "_curve.json")).read_text()
                            )
                            assert [x[0] for x in curve] == list(range(4, 121, 4))
                            assert (
                                abs(loss[key].mean() - min(x[1] for x in curve)) < 2e-6
                            )
                    k = arm + suffix
                    scores.setdefault(k, []).append(loss)
                    metrics.setdefault(k, []).append(
                        {
                            **{m: float(v.mean()) for m, v in loss.items()},
                            **{m + "_f1": float(v) for m, v in f1.items()},
                        }
                    )
    match = alignment[0]
    eligible = alignment[-1]
    assert (
        len(match) == {"main": 64975, "lag": 64966}[view]
        and len(np.unique(match)) == 57
    )
    gains = {}
    pairs = list(zip(arms[:-1], arms[1:])) + [("D_swap", "D")]
    for a, b in pairs:
        diff = {
            m: np.stack([l[m] - r[m] for l, r in zip(scores[a], scores[b])])
            for m in scores[a][0]
        }
        gains[a + "-" + b] = {m: contrast(x, match, SEEDS[0]) for m, x in diff.items()}
        if a == "D_swap":
            gains["swap_eligible"] = {
                m: contrast(x[:, eligible], match[eligible], SEEDS[0])
                for m, x in diff.items()
            }
    means = {
        k: {m: float(np.mean([v[m] for v in rows])) for m in rows[0]}
        for k, rows in metrics.items()
    }
    selected = {
        k: {
            m: float(np.mean([v[m][eligible].mean() for v in scores[k]]))
            for m in scores[k][0]
        }
        for k in ("D", "D_swap")
    }
    return dict(
        means=means,
        per_seed=metrics,
        gains=gains,
        targets=len(match),
        exchangeable=int(eligible.sum()),
        exchangeable_means=selected,
    )


def decision(report):
    main = report["match_main"]["gains"]
    lag = report["match_lag"]["gains"]

    def supported(pair, key):
        return main[pair][key]["interval"][0] > 0 and lag[pair][key]["gain"] > 0

    def personal(key):
        return supported("C-D", key) and main["swap_eligible"][key]["gain"] > 0

    findings = []
    if personal("region_conditional"):
        findings.append("个人变化改善有球区域预测，下一阶段优先学习个人参与区域。")
    if personal("action_conditional"):
        findings.append(
            "给定执行者和区域时，本人变化有助于动作选择，下一阶段检验对长期动作档案的本场修正。"
        )
    if not findings:
        if any(
            supported("B-C", k) for k in ("region_conditional", "action_conditional")
        ):
            findings.append(
                "队友变化提供了较稳定的收益，下一阶段优先使用球队局面表示。个人增量仍待确定。"
            )
        else:
            findings.append("当前配对结果尚不足以选定新的个人表示，保留已有长期档案。")
    for k, label in [
        ("region_event", "只替换区域预测"),
        ("action_event", "只替换动作头"),
    ]:
        c = main["C-D"][k]
        findings.append(
            f"{label}时，正式十三类 NLL 的个人增益为 {c['gain']:+.6f}，95% 区间 [{c['interval'][0]:+.6f}, {c['interval'][1]:+.6f}]。"
        )
    return " ".join(findings)


def report_results(root):
    report = {
        w + "_" + v: summarize(root, w, v)
        for w in ("match", "recent")
        for v in ("main", "lag")
    }
    lines = ["# 球队和本场个人有球位置的开发集结果", ""]
    for w, title in [("match", "本场累计"), ("recent", "最近十五分钟")]:
        lines += [
            "## " + title,
            "",
            "|视图|组别|条件区域 NLL|联合 NLL|经区域的事件 NLL|同区域动作 NLL|经动作头的事件 NLL|动作头 Macro-F1|",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for v in ("main", "lag"):
            s = report[w + "_" + v]
            for arm, m in s["means"].items():
                values = [
                    m[k]
                    for k in (
                        "region_conditional",
                        "region_joint",
                        "region_event",
                        "action_conditional",
                        "action_event",
                    )
                ]
                lines.append(
                    f"|{v}|{arm}|"
                    + "|".join(f"{x:.6f}" for x in values)
                    + f"|{m['action_event_f1']:.2%}|"
                )
        lines.append("")
        for v in ("main", "lag"):
            s = report[w + "_" + v]
            lines.append(f"{v} 有 {s['exchangeable']:,} 个动作可交换同角色队友。")
            for pair, m in s["gains"].items():
                parts = []
                for k, label in [
                    ("region_conditional", "区域"),
                    ("action_conditional", "同区域动作"),
                    ("action_event", "正式动作"),
                ]:
                    g = m[k]
                    lo, hi = g["interval"]
                    parts.append(f"{label} {g['gain']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
                lines.append(f"- {pair} " + "，".join(parts))
            lines.append("")
    conclusion = decision(report)
    lines += [
        "## 下一阶段",
        "",
        conclusion,
        "",
        "所有分数来自开发集。区间按比赛配对重抽，正增益表示后组损失更低。",
    ]
    (root / "summary.json").write_text(
        json.dumps(
            dict(seeds=SEEDS, results=report, decision=conclusion),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    report_results(p.parse_args().runs)
