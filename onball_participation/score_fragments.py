"""Score unknown-actor forecasts and the predefined two-pass diagnostic on matched events."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import SEEDS, contrast
from evaluate_events import PASS
from score_ownership import measures


def summarize(runs, root, view):
    metrics, losses, selections, diagnostic = {}, {}, {}, {}
    for seed in SEEDS:
        label = f"{view}_{seed}"
        folder = root / label
        with np.load(folder / "reference.npz") as f:
            keys = [f[k] for k in ("match", "event", "action", "category")]
            known = {"C": f["known_actor"]}
        if seed == SEEDS[0]:
            aligned = keys
        else:
            for x, y in zip(keys, aligned):
                np.testing.assert_array_equal(x, y)
        match, event, y, category = keys
        prob = {}
        for arm, window in [("C", "match"), ("D", "recent")]:
            path = (
                runs
                / "team_match_position/study"
                / f"{window}_{label}_{arm}"
                / "validation.npz"
            )
            with np.load(path) as f:
                for k, v in zip(("match", "event", "action"), keys[:3]):
                    np.testing.assert_array_equal(f[k], v)
                prob[arm] = f["action_event"]
        for arm in ("role", "personal"):
            with np.load(folder / arm / "validation.npz") as f:
                for k, v in zip(("match", "event", "action"), keys[:3]):
                    np.testing.assert_array_equal(f[k], v)
                prob[arm], prob[arm + "_raw"], known[arm] = (
                    f["predicted"],
                    f["raw"],
                    f["known_actor"],
                )
            selection = json.loads((folder / arm / "selection.json").read_text())
            selections.setdefault(arm, []).append(
                {k: selection[k] for k in ("epoch", "weight")}
            )
        for arm, p in prob.items():
            per_event, other = measures(p, y)
            if arm in known:
                per_event["known_actor"] = -np.log(
                    known[arm][np.arange(len(y)), y].astype(np.float64)
                )
            metrics.setdefault(arm, []).append(
                {**{k: float(v.mean()) for k, v in per_event.items()}, **other}
            )
            losses.setdefault(arm, []).append(per_event)
        for arm, p in known.items():
            stats = {}
            for idx, name in enumerate(("A", "B", "third")):
                mask = category == idx
                stats[name] = dict(
                    n=int(mask.sum()),
                    actual=float((y[mask] == 9).mean()),
                    conditional=float(p[mask, 9].mean()),
                    formal=float(prob[arm][mask, 9].mean()),
                )
            diagnostic.setdefault(arm, []).append(stats)
    pairs = {}
    for before, after in [
        ("C", "personal"),
        ("role", "personal"),
        ("D", "personal"),
        ("C", "role"),
        ("D", "role"),
        ("C", "personal_raw"),
        ("role_raw", "personal_raw"),
    ]:
        effects = {}
        for k in losses[before][0].keys() & losses[after][0].keys():
            diff = np.stack(
                [a[k] - b[k] for a, b in zip(losses[before], losses[after])]
            )
            effects[k] = contrast(
                -diff if k == "accuracy" else diff,
                match[np.isin(y, PASS)] if k == "direction" else match,
                SEEDS[0],
            )
        pairs[before + "_" + after] = effects
    return dict(
        n=len(event),
        matches=len(np.unique(match)),
        selections=selections,
        per_seed=metrics,
        means={
            arm: {k: np.mean([m[k] for m in rows]) for k in rows[0]}
            for arm, rows in metrics.items()
        },
        effects=pairs,
        touch=diagnostic,
    )


def report(root, runs):
    result = {v: summarize(runs, root, v) for v in ("main", "lag")}
    lines = [
        "# 近期动作片段与十三类事件预测",
        "",
        "NLL 越低越好。降幅用参照模型减新模型计算，准确率差用新模型减参照模型计算。",
    ]
    for view, r in result.items():
        lines += [
            "",
            f"## {view}",
            "",
            f"{r['matches']} 场，{r['n']} 个可达动作。",
            "",
            "| 模型 | 十三类 NLL | 准确率 | Macro-F1 | 十类 NLL | 普通传球方向 NLL | Touch 判普通 | 普通判 Touch |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, m in r["means"].items():
            lines.append(
                f"| {arm} | {m['nll13']:.6f} | {m['accuracy']:.3%} | {m['macro_f1']:.3%} | {m['folded']:.6f} | {m['direction']:.6f} | {m['touch_to_simple']:.2%} | {m['simple_to_touch']:.2%} |"
            )
        lines += [
            "",
            "| 对照 | 十三类 NLL 降幅及比赛配对 95% 区间 | 准确率差及比赛配对 95% 区间（百分点） |",
            "|---|---:|---:|",
        ]
        for pair, e in r["effects"].items():

            def interval(k, scale):
                v = e[k]
                return f"{scale*v['gain']:+.6f} [{scale*v['interval'][0]:+.6f}, {scale*v['interval'][1]:+.6f}]"

            lines.append(
                f"| {pair} | {interval('nll13',1)} | {interval('accuracy',100)} |"
            )
        lines += [
            "",
            "最后两条记录为不同本队球员的普通传球时，按实际执行者分组。正式概率已对执行者和区域求和。条件概率给定执行者，区域仍未知。",
            "",
            "| 模型 | 执行者 | 动作数 | 实际 Touch | 正式 Touch | 条件 Touch |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for arm, rows in r["touch"].items():
            for g, d in rows[0].items():
                formal = np.mean([v[g]["formal"] for v in rows])
                cond = np.mean([v[g]["conditional"] for v in rows])
                lines.append(
                    f"| {arm} | {g} | {d['n']} | {d['actual']:.2%} | {formal:.2%} | {cond:.2%} |"
                )
    main = result["main"]["effects"]
    gain = main["C_personal"]["nll13"]["interval"][0] > 0
    ownership = (
        main["role_personal"]["nll13"]["interval"][0] > 0
        and result["lag"]["effects"]["role_personal"]["nll13"]["gain"] > 0
    )
    best = main["D_personal"]["nll13"]["interval"][0] > 0
    acc = main["C_personal"]["accuracy"]["interval"][0] > 0
    decision = {
        "event_gain_vs_C": bool(gain),
        "individual_gain_vs_role": bool(ownership),
        "gain_vs_recent_D": bool(best),
        "accuracy_gain_vs_C": bool(acc),
    }
    result["decision"] = decision
    lines += ["", "## 开发集结论", ""]
    for name, value in zip(
        (
            "本人版相对 C 的概率收益",
            "本人归属的额外价值",
            "本人版相对十五分钟 D 的概率收益",
            "本人版相对 C 的准确率收益",
        ),
        decision.values(),
    ):
        lines.append(f"- {name}的预定判据{'成立' if value else '未达到'}。")
    if gain and ownership:
        next_step = "将按本人读取的片段表示移植到 Seq2Event，评估跨模型的事件收益。"
    elif main["C_role"]["nll13"]["interval"][0] > 0:
        next_step = "将按位置组共享的片段表示移植到 Seq2Event，评估比赛局面信息的收益。"
    elif main["C_personal"]["known_actor"]["interval"][0] > 0 and not gain:
        next_step = "围绕执行者不确定性开展文献复盘，研究条件预测的收益如何传到全部候选人的混合分布。"
    else:
        next_step = "结合逐种子差值和 Touch 分组误差开展文献复盘，再确定下一项实验。"
    lines += ["", next_step]
    lines += [
        "",
        "逐种子指标、选中轮次、混合权重及配对差值见 [summary.json](summary.json)。",
    ]
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    report(a.out, a.runs)
