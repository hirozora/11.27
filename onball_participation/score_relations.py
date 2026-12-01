"""Score the four spatial readouts on paired internal matches and select a candidate."""

import argparse
import json
from pathlib import Path

import numpy as np

from build import ACTION13_NAMES
from formal_data import SEEDS
from score_spatial import interval
from spatial_relation import MODES
from structured_report import statistics
from train_relations import VIEWS

NAMES = ("anchor", *MODES)
COLUMNS = (
    "nll",
    "top1",
    "macro_f1",
    "zone_nll",
    "folded10_nll",
    "direction_nll",
    "weighted_direction_nll",
)
PASS = [
    ACTION13_NAMES.index("simple_pass_" + s)
    for s in ("forward", "backward", "lateral", "stationary")
]


def points(stats, weights):
    rows = weights @ stats
    cm = rows[:, 1:170].reshape(-1, 13, 13)
    tp = cm.diagonal(axis1=1, axis2=2)
    n = cm.sum((1, 2))
    f1 = 2 * tp / (cm.sum(1) + cm.sum(2)).clip(min=1)
    return np.column_stack(
        (
            rows[:, 0] / n,
            tp.sum(1) / n,
            f1.mean(1),
            rows[:, 170] / rows[:, 171],
            rows[:, 172] / n,
            rows[:, 173] / rows[:, 174],
            rows[:, 173] / n,
        )
    )


def per_game(lp, zone_prob, y, z, game):
    np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=2e-6, rtol=0)
    np.testing.assert_allclose(zone_prob.sum(1), 1, atol=2e-6, rtol=0)
    assert np.isfinite(lp).all() and (zone_prob >= 0).all()
    mark_loss = -lp[np.arange(len(y)), y].astype(float)
    pass_loss = -np.logaddexp.reduce(lp[:, PASS].astype(float), axis=1)
    simple = np.isin(y, PASS)
    folded = np.where(simple, pass_loss, mark_loss)
    direction = mark_loss - folded
    valid = z >= 0
    zone_loss = np.where(
        valid, -np.log(zone_prob[np.arange(len(y)), z.clip(min=0)].clip(min=1e-30)), 0
    )
    extra = [
        np.bincount(game, weights=x, minlength=67)
        for x in (zone_loss, valid, folded, direction, simple)
    ]
    return np.column_stack((statistics(lp, y, game), *extra))


def switches(old, new, y, game):
    a, b = old.argmax(1), new.argmax(1)
    forward, back, lateral, _ = PASS
    cols = [((a != y) & (b == y)), ((a == y) & (b != y))]
    for actual, guess in (
        (forward, lateral),
        (back, lateral),
        (lateral, forward),
        (lateral, back),
    ):
        cols.append((y == actual) & (b == guess))
    return np.column_stack([np.bincount(game, weights=x, minlength=67) for x in cols])


def compare(out):
    rng = np.random.default_rng(20260715)
    w = np.vstack((np.ones(67), rng.multinomial(67, np.full(67, 1 / 67), 10000)))
    saved, views, draws = {}, {}, {}
    reference = None
    for view in VIEWS:
        pooled = {name: [] for name in NAMES}
        matches = {}
        paths = {}
        fit_stats = {name: [] for name in MODES}
        for seed in SEEDS:
            root = out / view / str(seed)
            with np.load(root / "internal.npz") as f:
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
                            "zone",
                        )
                    ]
                )
                if reference is None:
                    reference = keys
                    assert len(keys) == len(np.unique(keys[:, :4], axis=0)) == 72232
                np.testing.assert_array_equal(keys, reference)
                y, z, game = f["action"], f["zone"], f["match"] - 199
                np.testing.assert_array_equal(np.unique(game), np.arange(67))
                lp = {name: f[name] for name in NAMES}
                for name in NAMES:
                    pooled[name].append(
                        per_game(lp[name], f[name + "_zone"], y, z, game)
                    )
                    if name != "anchor":
                        fit_stats[name].append(
                            json.loads((root / name / "fit.json").read_text())
                        )
                    matches.setdefault(name, []).append(
                        switches(lp["anchor"], lp[name], y, game)
                    )
                for ref in ("anchor", "center"):
                    names = (ref, ref + "_w_both", "both_w_" + ref, "both")
                    probs = [lp[ref], f[names[1]], f[names[2]], lp["both"]]
                    loss = [-p[np.arange(len(y)), y].astype(float) for p in probs]
                    actions = ((loss[0] - loss[1]) + (loss[2] - loss[3])) / 2
                    participation = ((loss[0] - loss[2]) + (loss[1] - loss[3])) / 2
                    np.testing.assert_allclose(
                        actions + participation, loss[0] - loss[3], atol=1e-10
                    )
                    paths.setdefault(ref, []).append(
                        np.column_stack(
                            [
                                np.bincount(game, weights=x, minlength=67)
                                for x in (actions, participation)
                            ]
                        )
                    )
                    for name, p in zip(names[1:], probs[1:3]):
                        matches.setdefault(name, []).append(
                            switches(lp[ref], p, y, game)
                        )
        scores = {}
        estimates = {}
        gains = {}
        replay = {}
        for name, stats in pooled.items():
            saved[view + "/" + name] = np.stack(stats)
            est = np.mean([points(s, w) for s in stats], axis=0)
            np.testing.assert_allclose(est[:, 0], est[:, 4] + est[:, 6], atol=1e-9)
            estimates[name] = est
            cm = np.stack(stats)[:, :, 1:170].sum(1).reshape(3, 13, 13)
            tp = cm.diagonal(axis1=1, axis2=2)
            f1 = 2 * tp / (cm.sum(1) + cm.sum(2)).clip(min=1)
            scores[name] = dict(
                zip(COLUMNS, est[0].tolist()),
                per_class={
                    k: dict(
                        support=int(cm[0, i].sum()),
                        correct=float(tp[:, i].mean()),
                        f1=float(f1[:, i].mean()),
                    )
                    for i, k in enumerate(ACTION13_NAMES)
                },
            )
        for name, ref in ((n, r) for i, n in enumerate(NAMES) for r in NAMES[:i]):
            diff = (estimates[name] - estimates[ref]) * [-1, 1, 1, -1, -1, -1, -1]
            gains[name + "-" + ref] = {
                k: interval(diff[:, i]) for i, k in enumerate(COLUMNS)
            }
        totals = {}
        for name, items in matches.items():
            saved[view + "/switches/" + name] = np.stack(items)
            totals[name] = np.mean(items, axis=0).sum(0).tolist()
        for ref, items in paths.items():
            saved[view + "/replay/" + ref] = np.stack(items)
            sums = w @ np.mean(items, axis=0)
            effects = sums / (w @ np.bincount(game))[:, None]
            np.testing.assert_allclose(
                effects.sum(1),
                estimates[ref][:, 0] - estimates["both"][:, 0],
                atol=2e-7,
            )
            replay[ref] = {
                k: interval(effects[:, i])
                for i, k in enumerate(("actions", "participation"))
            }
        views[view] = dict(
            scores=scores,
            gains=gains,
            replay=replay,
            switches=totals,
            training=fit_stats,
        )
        draws[view] = estimates
    main = views["main"]["gains"]
    eligible = [
        n
        for n in MODES
        if all(views[v]["gains"][n + "-anchor"]["nll"]["estimate"] > 0 for v in VIEWS)
        and main[n + "-anchor"]["top1"]["estimate"]
        >= -main[n + "-anchor"]["top1"]["se"]
    ]
    chosen = "anchor"
    if eligible:
        e = draws["main"]
        best = min(eligible, key=lambda n: e[n][0, 0])
        near = []
        for n in eligible:
            diff = e[n][:, 0] - e[best][:, 0]
            if diff[0] <= diff[1:].std(ddof=1):
                near.append(n)
        cost = dict(center=0, history=1, candidate=1, both=2)
        chosen = min(
            near, key=lambda n: (-e[n][0, 1], cost[n], e[n][0, 0], MODES.index(n))
        )
    np.savez_compressed(out / "by_match.npz", **saved)
    return dict(
        views=views,
        selected=chosen,
        eligible=eligible,
        columns=COLUMNS,
        switch_columns=[
            "corrected",
            "lost",
            "forward_to_lateral",
            "backward_to_lateral",
            "lateral_to_forward",
            "lateral_to_backward",
        ],
    )


def render(r):
    lines = [
        "# 九区空间关系的内部比较",
        "",
        "67 场、72,232 条可评分查询，三个种子分别计分后平均。各差值按整场配对重抽 10,000 次。",
        "",
    ]
    for view, data in r["views"].items():
        lines += [
            f"## {view}",
            "",
            "| 模型 | 事件 NLL | Top-1 | Macro-F1 | 九区 NLL | 十类 NLL | 传球方向条件 NLL |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, s in data["scores"].items():
            lines.append(
                f"| {name} | {s['nll']:.5f} | {s['top1']:.2%} | {s['macro_f1']:.2%} | {s['zone_nll']:.5f} | {s['folded10_nll']:.5f} | {s['direction_nll']:.5f} |"
            )
        lines += [
            "",
            "| 比较 | NLL 改善 [95% 区间] | Top-1 改善（百分点） | Macro-F1 改善（百分点） |",
            "|---|---:|---:|---:|",
        ]
        for pair, g in data["gains"].items():
            cells = []
            for key, scale in (("nll", 1), ("top1", 100), ("macro_f1", 100)):
                lo, hi = g[key]["ci95"]
                cells.append(
                    f"{scale*g[key]['estimate']:+.5f} [{scale*lo:+.5f}, {scale*hi:+.5f}]"
                )
            lines.append("| " + " | ".join([pair, *cells]) + " |")
        lines += [
            "",
            "| 相对于参照 | 动作选择 NLL 贡献 | 参与权重 NLL 贡献 |",
            "|---|---:|---:|",
        ]
        for ref, e in data["replay"].items():
            lines.append(
                f"| both 对 {ref} | {e['actions']['estimate']:+.5f} | {e['participation']['estimate']:+.5f} |"
            )
        lines += [
            "",
            "| 模型或分支回放 | 改对 | 改错 | 前判横 | 后判横 | 横判前 | 横判后 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for n, x in data["switches"].items():
            lines.append("| " + " | ".join([n, *[f"{v:.1f}" for v in x]]) + " |")
        lines += [
            "",
            "| 动作 | 查询数 | " + " | ".join(NAMES) + " |",
            "|---|---:|" + "---:|" * len(NAMES),
        ]
        for action in ACTION13_NAMES:
            entries = [data["scores"][n]["per_class"][action] for n in NAMES]
            cells = [f"{e['correct']:.1f} / {e['f1']:.2%}" for e in entries]
            lines.append(
                "| " + " | ".join([action, str(entries[0]["support"]), *cells]) + " |"
            )
        lines += [
            "",
            "动作表各列为平均判对数及该类 F1。",
            "",
            "| 新模型 | 参数量 | 平均每轮秒数 |",
            "|---|---:|---:|",
        ]
        for name, runs in data["training"].items():
            lines.append(
                f"| {name} | {runs[0]['parameters']} | {np.mean([x['seconds_per_epoch'] for x in runs]):.2f} |"
            )
        lines.append("")
    lines += [
        "## 内部入围结果",
        "",
        f"入围模型为 {', '.join(r['eligible']) or '无'}。按预定规则选择 {r['selected']}。",
        "显式位移的增益由同参数的 center 对照衡量。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    report = compare(out)
    (out / "internal_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    (out / "RESULTS.md").write_text(render(report))
