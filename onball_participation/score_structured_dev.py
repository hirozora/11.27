"""Development-only comparison with aligned, archived forecasts and raw branch replays."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build import ACTION13_NAMES
from formal_baselines import EXTERNAL
from formal_data import SEEDS
from score_formal import bootstrap_stats, counts
from structured_train import structured_block
from train_structured_dev import MODELS, VIEWS, load_net

MAIN, FACTOR, CONTROL = MODELS
METRICS = ("nll", "top1", "macro_f1")
SIGNS = np.array([-1.0, 1.0, 1.0])


def paired(gain):
    bounds = np.quantile(gain[1:], [0.025, 0.975], axis=0)
    return {
        key: dict(gain=gain[0, i], paired95=bounds[:, i].tolist())
        for i, key in enumerate(METRICS)
    }


def summary(samples, weights):
    estimate = bootstrap_stats(samples, weights)
    cms = np.stack([s[:, 1:].sum(0).reshape(13, 13) for s in samples])
    true = cms.diagonal(axis1=1, axis2=2)
    support, pred = cms.sum(2), cms.sum(1)
    np.testing.assert_array_equal(support, np.broadcast_to(support[0], support.shape))
    cls = np.column_stack(
        (
            support[0],
            (true / pred.clip(min=1)).mean(0),
            (true / support.clip(min=1)).mean(0),
            (2 * true / (support + pred).clip(min=1)).mean(0),
        )
    )
    return estimate, dict(
        zip(METRICS, estimate[0]),
        per_class=dict(zip(ACTION13_NAMES, cls.tolist())),
        mean_confusion=cms.mean(0).tolist(),
    )


def simultaneous(comparisons, family):
    diff = np.column_stack(list(family.values()))
    sd = diff[1:].std(0, ddof=1)
    critical = float(
        np.quantile(np.max(abs(diff[1:] - diff[0]) / sd.clip(min=1e-12), axis=1), 0.95)
    )
    for i, (key, m) in enumerate(family):
        comparisons[key][m]["simultaneous95"] = [
            diff[0, i] - critical * sd[i],
            diff[0, i] + critical * sd[i],
        ]
    return critical, bool((diff[0] > 0).all())


def compare(a, weights):
    ref = None
    all_stats = {}
    estimates = {}
    reports = {}
    mechanisms = {}
    comparisons = {}
    family = {}

    def read(name, paths):
        nonlocal ref
        samples = []
        for path in paths:
            stat, ref = counts(path, ref)
            assert len(ref) == 61803
            samples.append(stat)
        all_stats[name] = np.stack(samples)
        estimates[name], reports[name] = summary(samples, weights)

    for view in VIEWS:
        for scheme in ("top1", "fixed") if view == "main" else ("top1",):
            prefix = f"{view}/{scheme}/"
            for arm in MODELS:
                read(
                    prefix + arm,
                    [a.out / view / f"{arm}_{s}" / f"dev_{scheme}.npz" for s in SEEDS],
                )
            for arm in (FACTOR, CONTROL):
                mechanisms[prefix + arm] = paired(
                    (estimates[prefix + MAIN] - estimates[prefix + arm]) * SIGNS
                )
        main = estimates[f"{view}/top1/{MAIN}"]
        for track in ("equal", "native"):
            for arm in EXTERNAL:
                key = f"{track}/{view}/{arm}"
                read(
                    key,
                    [
                        a.formal / "runs" / track / view / f"{arm}_{s}" / "dev_top1.npz"
                        for s in SEEDS
                    ],
                )
                gain = (main - estimates[key]) * SIGNS
                comparisons[key] = paired(gain)
                for i in (0, 1):
                    family[key, METRICS[i]] = gain[:, i]
    critical, passed = simultaneous(comparisons, family)
    np.savez_compressed(a.out / "by_match.npz", **all_stats)
    return dict(
        class_columns=["support", "precision", "recall", "f1"],
        scores=reports,
        mechanisms=mechanisms,
        external=comparisons,
        critical=critical,
        development_criterion_met=passed,
    )


def accumulate(table, game, lp, truth):
    pred = lp.argmax(1)
    table[:, 0] += np.bincount(
        game, weights=-lp[np.arange(len(lp)), truth], minlength=57
    )
    table[:, 1:] += np.bincount(
        game * 169 + truth * 13 + pred, minlength=57 * 169
    ).reshape(57, 169)


@torch.no_grad()
def replay(a, g, view, seed, scheme):
    networks, saved = {}, {}
    for arm in (MAIN, CONTROL):
        d = a.out / view / f"{arm}_{seed}"
        choice = (
            dict(recipe=2, epoch=120)
            if scheme == "fixed"
            else json.loads((d / "selection.json").read_text())
        )
        path = d / "refit" / f"r{choice['recipe']}_e{choice['epoch']}.pt"
        networks[arm] = load_net(arm, path, a.device)
        with np.load(d / f"dev_{scheme}.npz") as f:
            saved[arm] = f["raw"]
    tables = {i + j: np.zeros((57, 170)) for i in "AC" for j in "AC"}
    aux = {arm: np.zeros((57, 4)) for arm in networks}
    rows = np.flatnonzero(g.data["action"] >= 0)
    for start in range(0, len(rows), 256):
        idx = rows[start : start + 256]
        d = g.batch(idx)
        game = g.match[idx] - 266
        truth = g.data["action"][idx].astype(int)
        weights, choices = {}, {}
        for label, arm in (("A", MAIN), ("C", CONTROL)):
            lp, (_, w, r, _, _) = networks[arm](d)
            np.testing.assert_allclose(
                lp.cpu().numpy(),
                saved[arm][start : start + len(idx)],
                rtol=2e-5,
                atol=3e-5,
            )
            weights[label], choices[label] = w, r
            for n, (p, labels) in enumerate(
                ((w.sum((1, 3)), d["slot"]), (w.sum((1, 2)), d["zone"]))
            ):
                keep = labels >= 0
                loss = -p[keep, labels[keep]].clamp_min(1e-30).log()
                matches = game[keep.cpu().numpy()]
                aux[arm][:, 2 * n] += np.bincount(
                    matches, weights=loss.cpu().numpy(), minlength=57
                )
                aux[arm][:, 2 * n + 1] += np.bincount(matches, minlength=57)
        for i in "AC":
            for j in "AC":
                prob = torch.einsum("bkiz,bkize->be", weights[i], choices[j])
                lp = prob.clamp_min(1e-30).log().cpu().numpy()
                if i == j:
                    arm = MAIN if i == "A" else CONTROL
                    np.testing.assert_allclose(
                        lp, saved[arm][start : start + len(idx)], rtol=2e-5, atol=3e-5
                    )
                accumulate(tables[i + j], game, lp, truth)
    return tables, aux


def replay_report(a, weights):
    report = {}
    for view in VIEWS:
        schemes = ("top1", "fixed") if view == "main" else ("top1",)
        collected = {key: [] for key in schemes}
        for seed in SEEDS:
            g = structured_block(a.formal, a.events, view, seed, a.device, 266, 323)
            for key in schemes:
                collected[key].append(replay(a, g, view, seed, key))
        for scheme, runs in collected.items():
            estimates, cells = {}, {}
            for cell in ("AA", "AC", "CA", "CC"):
                estimates[cell], cells[cell] = summary(
                    [t[cell] for t, _ in runs], weights
                )
            # Each order of replacement gets equal weight.
            e = {k: v[:, 0] for k, v in estimates.items()}
            actions = ((e["CC"] - e["CA"]) + (e["AC"] - e["AA"])) / 2
            participation = ((e["CC"] - e["AC"]) + (e["CA"] - e["AA"])) / 2
            aux = {}
            for n, label in enumerate(("named_actor", "zone")):
                means = {}
                for arm in (MAIN, CONTROL):
                    totals = np.mean([t[arm] for _, t in runs], axis=0)
                    means[arm] = (weights @ totals[:, 2 * n]) / (
                        weights @ totals[:, 2 * n + 1]
                    )
                    aux[f"{arm}/{label}"] = dict(
                        nll=means[arm][0], queries=int(totals[:, 2 * n + 1].sum())
                    )
                diff = means[CONTROL] - means[MAIN]
                aux[label + "_gain"] = [diff[0], *np.quantile(diff[1:], [0.025, 0.975])]
            report[f"{view}/{scheme}"] = dict(
                cells=cells,
                auxiliary=aux,
                nll_gain_action=[actions[0], *np.quantile(actions[1:], [0.025, 0.975])],
                nll_gain_participation=[
                    participation[0],
                    *np.quantile(participation[1:], [0.025, 0.975]),
                ],
            )
    return report


def render(result):
    lines = [
        "# 球员感知模型的正式开发比较",
        "",
        "57 场比赛，61,803 条动作查询。正式概率按内部 67 场拟合的温度校准。固定策略组使用未校准概率。",
        "",
        "| 视图与模型 | NLL | Top-1 | Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for key, s in result["scores"].items():
        lines.append(
            f"| {key} | {s['nll']:.5f} | {s['top1']:.2%} | {s['macro_f1']:.2%} |"
        )
    lines += [
        "",
        "## 六个对手的逐场差值",
        "",
        "正数表示主模型改善，括号中是覆盖 48 项比较的同时 95% 区间。",
        "",
        "| 对手与轨道 | NLL 改善 | 准确率改善（百分点） |",
        "|---|---:|---:|",
    ]
    for key, v in result["external"].items():
        cells = []
        for m, scale in (("nll", 1), ("top1", 100)):
            gain = v[m]
            lo, hi = gain["simultaneous95"]
            cells.append(
                f"{gain['gain']*scale:+.5f} [{lo*scale:+.5f}, {hi*scale:+.5f}]"
            )
        lines.append("| " + " | ".join([key, *cells]) + " |")
    lines += [
        "",
        "## 机制对照",
        "",
        "B 为分步版，C 为移除个人长期偏差的联合版。下表为 A 相对对照的改善及逐项 95% 区间。",
        "",
        "| 视图与对照 | NLL 改善 | Macro-F1 改善（百分点） |",
        "|---|---:|---:|",
    ]
    for key, v in result["mechanisms"].items():
        cells = []
        for m, scale in (("nll", 1), ("macro_f1", 100)):
            lo, hi = v[m]["paired95"]
            cells.append(
                f"{v[m]['gain']*scale:+.5f} [{lo*scale:+.5f}, {hi*scale:+.5f}]"
            )
        lines.append("| " + " | ".join([key, *cells]) + " |")
    lines += [
        "",
        "## 个人档案的概率回放",
        "",
        "每个单元格的首字母表示参与权重来源，第二个字母表示动作分布来源。全部使用未校准概率。",
        "",
        "| 回放 | AA NLL | AC NLL | CA NLL | CC NLL |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, v in result["replay"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    key,
                    *[
                        f"{v['cells'][cell]['nll']:.5f}"
                        for cell in ("AA", "AC", "CA", "CC")
                    ],
                ]
            )
            + " |"
        )
    lines += [
        "",
        "下表给出两种替换顺序下的平均 NLL 改善，以及名单内执行者与起点区域的边际 NLL 改善。正数表示加入个人偏差后改善。",
        "",
        "| 回放 | 条件动作贡献 | 参与权重贡献 | 执行者 NLL 改善 | 九区 NLL 改善 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, v in result["replay"].items():
        terms = [
            v["nll_gain_action"],
            v["nll_gain_participation"],
            v["auxiliary"]["named_actor_gain"],
            v["auxiliary"]["zone_gain"],
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    key,
                    *[
                        f"{point:+.5f} [{lo:+.5f}, {hi:+.5f}]"
                        for point, lo, hi in terms
                    ],
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## 主视图逐类表现",
        "",
        "F1 和判为横传的查询数均为三个种子的平均。",
        "",
        "| 动作 | 支持数 | A F1 | B F1 | C F1 | A 判为横传 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    a, b, c = [result["scores"][f"main/top1/{arm}"] for arm in MODELS]
    lateral = ACTION13_NAMES.index("simple_pass_lateral")
    for i, name in enumerate(ACTION13_NAMES):
        lines.append(
            f"| {name} | {int(a['per_class'][name][0])} | {a['per_class'][name][3]:.2%} | {b['per_class'][name][3]:.2%} | {c['per_class'][name][3]:.2%} | {a['mean_confusion'][i][lateral]:.1f} |"
        )
    verdict = "达到" if result["development_criterion_met"] else "尚未达到"
    lines += [
        "",
        f"本轮{verdict}两轨道、两视图对六个对手的 NLL 和 Top-1 点估计均改善的开发判据。流程止于开发评分。",
        "逐类精确率、召回率、参与与动作概率交换、球员和区域 NLL 见[完整结果](development.json)。",
    ]
    return "\n".join(lines) + "\n"


def run(a):
    rng = np.random.default_rng(20260715)
    weights = np.vstack((np.ones(57), rng.multinomial(57, np.full(57, 1 / 57), 10000)))
    result = compare(a, weights)
    result["replay"] = replay_report(a, weights)
    (a.out / "development.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    (a.out / "RESULTS.md").write_text(render(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("formal", "out", "events"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", required=True)
    run(parser.parse_args())
