"""Paired internal scores for the 12-metre and possession-phase replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from pass_phase_length import ARMS, MOVING, PHASES
from formal_data import SEEDS
from score_pass_space import FLOW, METRICS, flows, interval, metrics, sufficient

PAIRS = ((1, 0), (2, 1), (3, 2), (3, 1), (3, 0), (5, 4), (1, 4), (3, 5))
LABELS = (
    "原模型",
    "角色",
    "个人长短",
    "完整个人",
    "角色直接预测方向",
    "个人直接预测方向",
)


def summarize(root):
    draws = np.vstack(
        (
            np.ones(67),
            np.random.default_rng(20260715).multinomial(67, np.ones(67) / 67, 10000),
        )
    )
    result, archive = {}, {}
    identity = None
    for view in ("main", "lag"):
        scores, transitions = {}, {}
        for seed in SEEDS:
            with np.load(root / f"{view}_{seed}.npz") as f:
                keys = np.column_stack(
                    [f[k] for k in ("game", "team", "period", "sec", "target", "y")]
                )
                if identity is None:
                    identity = keys
                np.testing.assert_array_equal(keys, identity)
                p, y, game, phase = (f[k] for k in ("p", "y", "game", "phase"))
            np.testing.assert_allclose(p.sum(-1), 1, atol=2e-6, rtol=0)
            fixed = [i for i in range(13) if i not in MOVING]
            np.testing.assert_array_equal(
                p[1:, :, fixed],
                np.broadcast_to(p[0, :, fixed].T, p[1:, :, fixed].shape),
            )
            np.testing.assert_allclose(
                p[:, phase == 0],
                np.broadcast_to(p[:1, phase == 0], p[:, phase == 0].shape),
                atol=1e-14,
                rtol=0,
            )
            for phase_name, mask in [("all", np.ones(len(y), bool))] + [
                (s, phase == j) for j, s in enumerate(PHASES)
            ]:
                for i, name in enumerate(ARMS):
                    key = (phase_name, name)
                    stats = sufficient(y[mask], p[i, mask], game[mask])
                    scores.setdefault(key, []).append(metrics(stats, draws))
                    archive[f"{view}/{seed}/{phase_name}/{name}"] = stats
                for i, j in PAIRS:
                    m = flows(
                        y[mask], p[j, mask].argmax(1), p[i, mask].argmax(1), game[mask]
                    )
                    transitions.setdefault((phase_name, i, j), []).append(m)
                    archive[f"{view}/{seed}/{phase_name}/{i}-{j}"] = m
        result[view] = {}
        for phase_name in ("all", *PHASES):
            ms = np.array([np.mean(scores[phase_name, name], axis=0) for name in ARMS])
            pairs = {}
            for i, j in PAIRS:
                diff = (ms[i] - ms[j]) * [-1, 1, 1, -1, -1]
                np.testing.assert_allclose(diff[:, -1], 0, atol=1e-12)
                flow = np.mean(transitions[phase_name, i, j], axis=0)
                pooled = draws @ flow.sum(1)
                ratios = {
                    name: interval((pooled[:, pos] - pooled[:, neg]) / pooled[:, 0])
                    for name, pos, neg in (
                        ("fb_lateral_reduction", 3, 4),
                        ("fb_net_rescue", 5, 7),
                        ("fb_exact_gain", 2, 1),
                    )
                }
                pairs[ARMS[i] + "-" + ARMS[j]] = dict(
                    metrics=dict(zip(METRICS, map(interval, diff.T))),
                    **ratios,
                    flow=[dict(zip(FLOW, row)) for row in flow.sum(0)],
                )
            result[view][phase_name] = dict(
                scores=dict(zip(ARMS, ms[:, 0].tolist())), pairs=pairs
            )
    np.savez_compressed(root / "by_match.npz", **archive)
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def report(root, summary):
    lines = [
        "# 球权局面、个人长短偏好与十三类预测",
        "",
        "199 场建档，内部 67 场评分。真实长短限于建档和事后分层。按原时间窗重建两个视图，最后相关记录严格早于查询两秒才使用其拦截标记。局面不确定时使用原模型。训练档案以每脚球最早的合格查询计一次，采用 50 个伪观测。两个距离档内均预测前、回、横，原地概率固定。",
        "",
    ]
    for view, s in summary.items():
        desc = json.loads((root / f"{view}_distribution.json").read_text())
        lines += [
            f"## {view}",
            "",
            "### 实际发生的普通传球",
            "",
            "| 局面 | 长度 | 比赛数 | 脚数 | 局面内占比 | 前 / 回 / 横 / 原地（脚） | 角色与九区共同覆盖（脚） | 标准化前 / 回 / 横 / 原地 |",
            "|---|---|---:|---:|---:|---|---:|---|",
        ]
        for row in desc["cells"]:
            adjusted = (
                " / ".join(f"{v:.1%}" for v in row.get("standardized", [])) or "—"
            )
            lines.append(
                f"| {row['phase']} | {['≤12米','>12米'][row['length']]} | {row['games']} | {row['n']} | {row['share_within_phase']:.1%} | {' / '.join(map(str,row['counts']))} | {row.get('covered','—')} | {adjusted} |"
            )
        lines += [
            "",
            f"前 199 场有 {desc['train_players_in_both']} 名可识别球员在两个明确局面下都有普通传球。regain 为末条可见本方开放动作带拦截，sequence 为连续两条本方传球，unknown 为其余。标准化权重取自前 199 场同长度的角色与九区分布。",
            "",
            "### 全部查询",
            "",
            "| 预测 | 十三类 NLL | Top-1 | Macro-F1 | 方向 NLL |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, label in zip(ARMS, LABELS):
            nll, acc, f1, d, _ = s["all"]["scores"][name]
            lines.append(f"| {label} | {nll:.7f} | {acc:.5%} | {f1:.5%} | {d:.7f} |")
        lines += [
            "",
            "| 配对比较 | 十三类 NLL 改善 [95% 区间] | 前回传净翻对率变化（百分点）[95% 区间] |",
            "|---|---:|---:|",
        ]
        for i, j in PAIRS:
            pair = s["all"]["pairs"][ARMS[i] + "-" + ARMS[j]]

            def fmt(d, scale=1):
                return f"{d['value']*scale:+.6f} [{d['ci'][0]*scale:+.6f}, {d['ci'][1]*scale:+.6f}]"

            lines.append(
                f"| {LABELS[i]} − {LABELS[j]} | {fmt(pair['metrics']['nll13'])} | {fmt(pair['fb_net_rescue'],100)} |"
            )
        lines += [
            "",
            "### 完整个人对角色的逐类变化",
            "",
            "| 局面 | 真实方向 | 查询 | 横→正确 | 正确→横 | 横→另一错误 | 真实横由对判成该方向 | 该方向总判对变化 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for phase_name, data in s.items():
            for direction, row in zip(
                ("前", "回"), data["pairs"]["personal-role"]["flow"]
            ):
                keys = [
                    "actual",
                    "lateral_to_correct",
                    "correct_to_lateral",
                    "lateral_to_other_wrong",
                    "true_lateral_lost_to_direction",
                ]
                vals = [row[k] for k in keys] + [
                    row["correct_new"] - row["correct_old"]
                ]
                lines.append(
                    "| "
                    + " | ".join([phase_name, direction] + [f"{v:.2f}" for v in vals])
                    + " |"
                )
        lines += [""]
    lines += [
        "表中正式评分使用全部 72,232 条可评分查询。各个种子分别评分后取平均，转移数因此可以是小数。区间按整场比赛配对重抽 10,000 次。净翻对率以真实前传和回传查询为分母。summary.json 含各局面的同口径比较。"
    ]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    root = p.parse_args().out
    report(root, summarize(root))
