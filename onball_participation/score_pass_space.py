"""Paired, match-level scoring for the frozen pass-space replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from replay_pass_space import ARMS, PASS, SEEDS

METRICS = ("nll13", "top1", "macro_f1", "direction_nll", "folded_nll")
FLOW = (
    "actual",
    "correct_old",
    "correct_new",
    "as_lateral_old",
    "as_lateral_new",
    "lateral_to_correct",
    "lateral_to_other_wrong",
    "correct_to_lateral",
    "true_lateral_lost_to_direction",
)
PAIRS = (("baseline", "personal"), ("direct_role", "direct_personal"))


def sufficient(y, p, game):
    cm = np.bincount((game * 13 + y) * 13 + p.argmax(1), minlength=67 * 169).reshape(
        67, 169
    )
    loss = -np.log(p[np.arange(len(y)), y])
    simple = np.isin(y, PASS)
    folded = np.where(simple, -np.log(p[:, PASS].sum(1)), loss)
    return np.column_stack(
        [
            cm,
            *[
                np.bincount(game, weights=v, minlength=67)
                for v in (loss, folded, loss - folded, simple)
            ],
        ]
    )


def metrics(stats, draws):
    s = draws @ stats
    cm = s[:, :169].reshape(-1, 13, 13)
    tp = cm.diagonal(axis1=1, axis2=2)
    n = cm.sum((1, 2))
    return np.column_stack(
        (
            s[:, 169] / n,
            tp.sum(1) / n,
            (2 * tp / (cm.sum(1) + cm.sum(2)).clip(min=1)).mean(1),
            s[:, 171] / s[:, 172],
            s[:, 170] / n,
        )
    )


def flows(y, old, new, game):
    rows = []
    for d in PASS[:2]:
        m = y == d
        tests = [
            m,
            m & (old == d),
            m & (new == d),
            m & (old == 11),
            m & (new == 11),
            m & (old == 11) & (new == d),
            m & (old == 11) & (new != 11) & (new != d),
            m & (old == d) & (new == 11),
            (y == 11) & (old == 11) & (new == d),
        ]
        rows.append(
            np.column_stack([np.bincount(game, weights=t, minlength=67) for t in tests])
        )
    return np.stack(rows, axis=1)


def interval(v):
    return dict(value=float(v[0]), ci=np.quantile(v[1:], [0.025, 0.975]).tolist())


def score(root):
    draws = np.vstack(
        (
            np.ones(67),
            np.random.default_rng(20260715).multinomial(67, np.ones(67) / 67, 10000),
        )
    )
    results, by_game = {}, {}
    identity = None
    for view in ("main", "lag"):
        stats = {a: [] for a in ARMS}
        movements = {pair: [] for pair in PAIRS}
        for seed in SEEDS:
            with np.load(root / f"{view}_{seed}.npz") as f:
                keys = np.column_stack(
                    [
                        f[k]
                        for k in (
                            "match",
                            "team",
                            "period",
                            "sec",
                            "target_id",
                            "action",
                        )
                    ]
                )
                if identity is None:
                    identity = keys
                np.testing.assert_array_equal(keys, identity)
                valid = f["action"] >= 0
                y, game = f["action"][valid], f["match"][valid] - 199
                assert (len(y), np.isin(y, PASS).sum()) == (72232, 40607)
                preds = {}
                for arm in ARMS:
                    p = f[arm][valid]
                    assert (p > 0).all()
                    np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0)
                    stats[arm].append(sufficient(y, p, game))
                    preds[arm] = p.argmax(1)
                for pair in PAIRS:
                    a, b = pair
                    movements[pair].append(flows(y, preds[a], preds[b], game))
        scores, comparisons = {}, {}
        sampled = {}
        for a in ARMS:
            by_game[view + "/" + a] = np.stack(stats[a])
            per_seed = [metrics(s, draws) for s in stats[a]]
            sampled[a] = np.mean(per_seed, axis=0)
            scores[a] = dict(zip(METRICS, sampled[a][0]))
        for a, b in PAIRS:
            key = b + "-" + a
            delta = (sampled[b] - sampled[a]) * [-1, 1, 1, -1, -1]
            np.testing.assert_allclose(delta[:, 4], 0, atol=1e-12)
            prob_fraction = (draws @ stats[a][0][:, 172]) / (
                draws @ stats[a][0][:, :169].sum(1)
            )
            np.testing.assert_allclose(
                delta[:, 0], prob_fraction * delta[:, 3], atol=1e-12
            )
            by_game[view + "/" + key] = np.stack(movements[a, b])
            counts = np.mean(movements[a, b], axis=0)
            totals = counts.sum(0)
            summed = counts.sum(1)

            def rate_interval(col_positive, col_negative):
                return interval(
                    (draws @ (summed[:, col_positive] - summed[:, col_negative]))
                    / (draws @ summed[:, 0])
                )

            comparisons[key] = dict(
                metrics={k: interval(v) for k, v in zip(METRICS, delta.T)},
                net_correct_all=float(delta[0, 1] * len(y)),
                flow={
                    d: dict(zip(FLOW, v))
                    for d, v in zip(("forward", "backward"), totals)
                },
                fb_confusion_reduction=rate_interval(3, 4),
                fb_exact_gain=rate_interval(2, 1),
                fb_lateral_net_recovery=rate_interval(5, 7),
            )
        results[view] = dict(scores=scores, comparisons=comparisons)
    np.savez_compressed(root / "by_match.npz", **by_game)
    (root / "summary.json").write_text(
        json.dumps(
            dict(metrics=METRICS, flow_columns=FLOW, results=results),
            indent=2,
            allow_nan=False,
        )
    )
    return results


def render(root, results):
    lines = [
        "# 个人空间档案的冻结回放",
        "",
        "内部 67 场，每个视图和种子预测 72,631 条查询，评分 72,232 条。历史表以早期 199 场的 96,941 脚普通传球拟合。三个种子分别计分后平均，95% 区间按整场配对重抽 10,000 次。档案仅重分配普通传球内部方向概率。",
        "",
    ]
    checks = json.loads((root / "audit.json").read_text())
    for view, res in results.items():
        lines += [
            "## " + view,
            "",
            f"已知人区的归档复核使用 31,695 脚，方向 NLL 降幅 {checks[view]:.8f}。正式成绩如下。",
            "",
            "| 预测 | 十三类 NLL | Top-1 | Macro-F1 | 方向 NLL | 折叠十类 NLL |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arm, s in res["scores"].items():
            lines.append(
                f"| {arm} | {s['nll13']:.7f} | {s['top1']:.5%} | {s['macro_f1']:.5%} | {s['direction_nll']:.7f} | {s['folded_nll']:.7f} |"
            )
        for key, comp in res["comparisons"].items():
            lines += [
                "",
                "### " + key,
                "",
                "正值表示改善。",
                "",
                "| 指标 | 差值 | 配对 95% 区间 |",
                "|---|---:|---:|",
            ]
            display = [
                (k, comp["metrics"][k], scale)
                for k, scale in zip(METRICS[:4], (1, 100, 100, 1))
            ]
            display.extend(
                (k, comp[k], 100)
                for k in (
                    "fb_confusion_reduction",
                    "fb_exact_gain",
                    "fb_lateral_net_recovery",
                )
            )
            for k, v, scale in display:
                lo, hi = v["ci"]
                unit = "（百分点）" if scale == 100 else ""
                lines.append(
                    f"| {k}{unit} | {scale*v['value']:+.7f} | [{scale*lo:+.7f}, {scale*hi:+.7f}] |"
                )
            lines += [
                "",
                f"全部查询净多判对 {comp['net_correct_all']:+.2f} 条。以下计数为三个种子的平均值。",
                "",
                "| 真实方向 | 条数 | 判对 旧→新 | 误判横传 旧→新 | 横→判对 | 横→其他错 | 判对→横 | 真实横传由对改判为该方向 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for d, v in comp["flow"].items():
                vals = list(v.values())
                lines.append(
                    (
                        "| {} | {:.0f} | {:.1f} → {:.1f} | {:.1f} → {:.1f} | {:.1f} | {:.1f} | {:.1f} | {:.1f} |"
                    ).format(d, *vals)
                )
        lines.append("")
    lines += [
        "baseline 为原样 both，personal 以本人和角色空间方向分布之比修正模型原有判断。direct_role 和 direct_personal 共用格内方向表，直接比较档案。所有组均按预测的等待档、候选人和九区求和。",
        "",
        "逐查询归档含全部查询标识和四组概率。by_match.npz 依次存每种子的 67 场充分统计量，前 169 列是混淆矩阵，后四列为十三类损失和、折叠损失和、方向损失和、普通传球数。方向流量列名和逐项区间见 summary.json。",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    root = parser.parse_args().out
    render(root, score(root))
