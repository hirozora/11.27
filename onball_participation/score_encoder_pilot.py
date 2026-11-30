"""Paired match-level scoring for the two fixed-budget, training-only snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from encoder_pilot import MODELS, upstream
from evaluate import SEEDS, contrast

PAIRS = [
    ("context", "personal"), ("personal_branch", "personal"), ("personal", "plain"), ("static", "plain"),
    ("plain", "tisas"), ("plain", "tgat_dense"), ("tgat_dense", "tgat_sparse"), ("tisas", "tgat_sparse"),
    ("personal", "tisas"), ("personal", "tgat_sparse"), ("personal_branch", "tgat_sparse"),
    ("tgat_team", "tgat_sparse"), ("tgat_dense_team", "tgat_dense"), ("tgat_dense_role", "tgat_dense"),
    ("personal", "tgat_dense"), ("personal_branch", "tgat_dense"), ("tisas", "tgat_dense"),
]


def history_coverage(source, held):
    fields = ("fold", "token", "area", "actor", "rank", "roster", "age", "wait", "observed", "slot", "zone")
    data = {k: source[k] for k in fields}
    time, rates, recency, last_area = upstream(data)
    totals = dict(past=0, edges=0, candidates=0, unseen=0, single=0, unseen_mass=0.0, single_mass=0.0)
    for rows in np.array_split(held, (len(held) + 511) // 512):
        rank, actor, area, roster = [data[k][rows] for k in ("rank", "actor", "area", "roster")]
        delta = rank[:, :, None].astype(int) - rank[:, None, :]
        past = (delta > 0) & (rank[:, None, :] > 0)
        related = ((actor[:, :, None] == actor[:, None, :]) & (actor[:, :, None] > 0)) | (delta == 1)
        related |= (area[:, :, None] == area[:, None, :]) & (area[:, :, None] < 9)
        totals["past"] += int(past.sum())
        totals["edges"] += int((past & related).sum())
        valid = roster > 0
        count = ((actor[:, None, :] == roster[:, :, None]) & valid[:, :, None]).sum(2)
        totals["candidates"] += int(valid.sum())
        raw = rates[recency[rows], last_area[rows, None]].sum(3) * valid[:, :, None]
        weight = (raw / raw.sum(1, keepdims=True) * time[rows, None, :]).sum(2)
        for n, key in ((0, "unseen"), (1, "single")):
            mask = valid & (count == n)
            totals[key] += int(mask.sum())
            totals[key + "_mass"] += float(weight[mask].sum())
    return dict(edge_fraction=totals["edges"] / totals["past"],
                unseen_candidate_fraction=totals["unseen"] / totals["candidates"],
                one_record_candidate_fraction=totals["single"] / totals["candidates"],
                unseen_participation_mass=totals["unseen_mass"] / len(held),
                one_record_participation_mass=totals["single_mass"] / len(held))


def classification(target, pred):
    confusion = np.bincount(target.astype(int) * 13 + pred, minlength=169).reshape(13, 13)
    denominator = confusion.sum(0) + confusion.sum(1)
    f1 = 2 * confusion.diagonal() / denominator.clip(min=1)
    return float((target == pred).mean()), float(f1.mean())


def evaluate(a):
    result = {}
    reference = None
    for view in ("main", "lag"):
        with np.load(a.data / f"{view}.npz") as f:
            fold, action = f["fold"], f["action"]
            held = np.flatnonzero((fold == 2) & (action >= 0))
            match, target, ids = [f[k][held] for k in ("match", "action", "target_id")]
            counts = dict(queries=int(sum(fold == 2)), labelled=len(held), unique_targets=len(np.unique(ids)),
                          right_censored=int((~f["observed"][fold == 2]).sum()), tied=int(f["tied"][fold == 2].sum()),
                          missing_slot=int((f["slot"][held] < 0).sum()), matches=len(np.unique(match)))
            counts.update(history_coverage(f, held))
            keys = np.column_stack([match, f["team"][held], f["period"][held], f["sec"][held], ids, target])
            if reference is None:
                reference = keys
            np.testing.assert_array_equal(keys, reference)
        meta = pd.read_parquet(a.matches, filters=[("block", "=", "model_train")]).set_index("match_id")
        days = meta.loc[match, "date"].to_numpy()
        cut = np.datetime64("2018-01-15", "D").astype(int)
        select = days <= cut
        assert len(np.unique(match[select])) == 31 and len(np.unique(match[~select])) == 36
        selected = {}
        earliest = np.unique(ids, return_index=True)[1]
        result[view] = dict(coverage=counts)
        for epoch in (12, 48):
            scores, loss = {}, {}
            for mode in MODELS:
                run_loss, run_pred, run_stats = [], [], []
                for seed in SEEDS:
                    stem = a.runs / f"epoch_{epoch}" / f"{view}_{mode}_{seed}"
                    ledger = json.loads(stem.with_suffix(".json").read_text())
                    with np.load(stem.with_suffix(".npz")) as f:
                        for key, expected in (("row", held), ("match", match), ("target", target)):
                            np.testing.assert_array_equal(f[key], expected)
                        l = f["loss"].astype(float)
                        pred = f["prediction"]
                        hit, macro = classification(target, pred)
                    assert np.isfinite(l).all()
                    run_loss.append(l)
                    run_pred.append(pred)
                    run_stats.append(dict(seed=seed, nll=float(l.mean()), hit=hit, macro_f1=macro))
                scores[mode] = {k: float(np.mean([r[k] for r in run_stats])) for k in ("nll", "hit", "macro_f1")}
                scores[mode].update(per_seed=run_stats, parameters=ledger["parameters"])
                loss[mode] = np.stack(run_loss)
                criterion = float(loss[mode][:, select].mean())
                if mode not in selected or criterion < selected[mode]["selection_nll"]:
                    selected[mode] = dict(epoch=epoch, selection_nll=criterion, loss=loss[mode][:, ~select],
                                          pred=np.stack(run_pred)[:, ~select])
            comparisons = {}
            for old, new in PAIRS:
                delta = loss[old] - loss[new]
                comparisons[f"{old}_to_{new}"] = dict(contrast(delta, match, 731),
                    first_anchor_per_target=contrast(delta[:, earliest], match[earliest], 731))
            result[view][str(epoch)] = dict(models=scores, comparisons=comparisons)
        metrics = {}
        for mode, data in selected.items():
            hit, macro = np.mean([classification(target[~select], row) for row in data["pred"]], axis=0)
            metrics[mode] = dict(epoch=data["epoch"], selection_nll=data["selection_nll"],
                                 nll=float(data["loss"].mean()), hit=float(hit), macro_f1=float(macro))
        comparisons = {f"{old}_to_{new}": contrast(selected[old]["loss"] - selected[new]["loss"], match[~select], 731)
                       for old, new in PAIRS}
        result[view]["date_selected"] = dict(selection_through="2018-01-15", selection_matches=31, score_matches=36,
            selection_queries=int(select.sum()), score_queries=int((~select).sum()), models=metrics, comparisons=comparisons)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_report(result, a.out.with_name("RESULTS.md"))


def write_report(result, path):
    main, lag = result["main"], result["lag"]
    chosen = main["date_selected"]
    lines = [
        "# 未知下一时刻的序列与时间图选型结果", "",
        f"原训练块内留出 67 场，共 {main['coverage']['labelled']:,} 个十三类标签可用的查询，"
        f"对应 {main['coverage']['unique_targets']:,} 个不同目标动作。"
        f"时间顺序复核在前 31 场的 {chosen['selection_queries']:,} 个查询上选轮，"
        f"在后 36 场的 {chosen['score_queries']:,} 个查询上评分。分数为三个种子的均值。", "",
        f"主视图稀疏图保留全部严格历史事件对的 {main['coverage']['edge_fraction']:.1%}。"
        f"候选人中 {main['coverage']['unseen_candidate_fraction']:.1%} 在窗口内没有记录，"
        f"{main['coverage']['one_record_candidate_fraction']:.1%} 只有一条，两者合计获得"
        f" {(main['coverage']['unseen_participation_mass'] + main['coverage']['one_record_participation_mass']):.1%} 的预测参与概率。", "",
        "## 先选轮、再向后评分", "",
        "| 模型 | 主视图轮次 | 主视图 NLL | 主视图 Top-1 | 主视图 Macro-F1 | 延迟轮次 | 延迟 NLL | 延迟 Top-1 | 延迟 Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODELS:
        cells = []
        for view in (main, lag):
            x = view["date_selected"]["models"][mode]
            cells.append(f"{x['epoch']} | {x['nll']:.5f} | {x['hit']:.2%} | {x['macro_f1']:.5f}")
        lines.append(f"| {mode} | {' | '.join(cells)} |")
    lines.extend(["", "## 同一训练轨迹在全部 67 场上的两个时点", "",
                  "| 模型 | 主视图 12 轮 | 主视图 48 轮 | 延迟 12 轮 | 延迟 48 轮 | 登记参数 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for mode in MODELS:
        cells = [f"{view[epoch]['models'][mode]['nll']:.5f}" for view in (main, lag) for epoch in ("12", "48")]
        lines.append(f"| {mode} | {' | '.join(cells)} | {main['48']['models'][mode]['parameters']:,} |")
    lines.extend(["", "## 后 36 场的比赛配对比较", "",
                  "正数表示右侧模型降低 NLL。方括号为按比赛重抽 10,000 次的 95% 区间。", "",
                  "| 原模型 → 新模型 | 主视图 NLL 降幅 | 双侧延迟 NLL 降幅 |",
                  "|---|---:|---:|"])
    for old, new in PAIRS:
        cells = []
        for view in (main, lag):
            c = view["date_selected"]["comparisons"][f"{old}_to_{new}"]
            lo, hi = c["interval"]
            cells.append(f"{c['gain']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append(f"| {old} → {new} | {' | '.join(cells)} |")
    lines.extend(["", "按查询计分，比赛是重抽单位。年度原开发块与封存块均独立于这次选型。"
                  "时间顺序复核是在观察到初期训练曲线差异后加入的。"
                  "完整数据覆盖、逐种子分数以及每个真实动作只取第一次查询的复算值见同目录 summary.json。"])
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "matches", "runs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    evaluate(p.parse_args())
