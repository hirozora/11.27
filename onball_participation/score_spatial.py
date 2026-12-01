"""Whole-match paired comparisons of internal spatial predictions and their two pathways."""
import argparse
import json
from pathlib import Path

import numpy as np

from build import ACTION13_NAMES
from formal_data import SEEDS
from structured_report import metrics, statistics

ARMS = ("team_joint", "team_joint_no_profile")
METRICS = ("nll", "top1", "macro_f1")


def interval(x):
    return dict(estimate=float(x[0]), ci95=np.quantile(x[1:], [.025, .975]).tolist(),
                se=float(x[1:].std(ddof=1)))


def compare(directory):
    rng = np.random.default_rng(20260715)
    w = np.vstack([np.ones(67), rng.multinomial(67, np.full(67, 1/67), 10000)])
    ref = None
    report = {}
    for view in ("main", "lag"):
        models, gains, paths = {}, {}, {}
        effects, path_draws = {}, {}
        for arm in ARMS:
            draws = {"coarse": [], "fine": []}
            classes = {key: [] for key in draws}
            seeds = {key: [] for key in draws}
            replays = []
            for seed in SEEDS:
                with np.load(directory / f"{view}_{arm}_{seed}/internal.npz") as f:
                    keys = np.column_stack([f[k] for k in ("match","team","period","sec","target_id","action")])
                    if ref is None:
                        ref = keys
                        assert len(ref) == len(np.unique(ref[:,:4], axis=0)) == 72232
                    np.testing.assert_array_equal(keys, ref)
                    game, y = f["match"]-199, f["action"]
                    np.testing.assert_array_equal(np.unique(game), np.arange(67))
                    losses = {}
                    for key in draws:
                        lp = f[key]
                        np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=2e-6)
                        losses[key] = -lp[np.arange(len(y)), y].astype(float)
                        stat = statistics(lp, y, game)
                        d = metrics(stat, w)
                        draws[key].append(d)
                        seeds[key].append(d[0].tolist())
                        cm = stat[:,1:].sum(0).reshape(13,13)
                        support, guessed = cm.sum(1), cm.sum(0)
                        weighted = np.bincount(y, weights=losses[key], minlength=13) / len(y)
                        classes[key].append(np.column_stack([support, 2*cm.diagonal()/(support+guessed).clip(min=1),
                                                              weighted, cm[:,11]]))
                    cc, ff = losses["coarse"], losses["fine"]
                    cf, fc = -f["coarse_w_fine_actions"], -f["fine_w_coarse_actions"]
                    actions = ((cc-cf)+(fc-ff))/2
                    participation = ((cc-fc)+(cf-ff))/2
                    np.testing.assert_allclose(actions+participation, cc-ff, atol=1e-9)
                    totals = np.column_stack([np.bincount(game, weights=x) for x in (actions,participation)])
                    replays.append((w@totals)/(w@np.bincount(game))[:,None])
            avg = {k: np.mean(v,axis=0) for k,v in draws.items()}
            for k in avg:
                models[arm+"/"+k] = dict(scores=dict(zip(METRICS,avg[k][0])), seeds=seeds[k],
                    classes=dict(zip(ACTION13_NAMES,np.mean(classes[k],axis=0).tolist())))
            d = (avg["fine"]-avg["coarse"])*[-1,1,1]
            effects[arm] = d
            gains[arm] = {k:interval(d[:,j]) for j,k in enumerate(METRICS)}
            replay = np.mean(replays,axis=0)
            np.testing.assert_allclose(replay.sum(1),d[:,0],atol=1e-8)
            path_draws[arm] = replay
            paths[arm] = {k:interval(replay[:,j]) for j,k in enumerate(("actions","participation"))}
        interaction = effects[ARMS[0]][:,0]-effects[ARMS[1]][:,0]
        diff = path_draws[ARMS[0]]-path_draws[ARMS[1]]
        report[view] = dict(models=models, gains=gains, paths=paths, interaction=interval(interaction),
                            interaction_paths={k:interval(diff[:,j]) for j,k in enumerate(("actions","participation"))})
    return report


def write(directory, r):
    main, lag = (r[v]["gains"][ARMS[0]] for v in ("main","lag"))
    advance = main["nll"]["estimate"]>0 and lag["nll"]["estimate"]>0 and main["top1"]["estimate"]>=-main["top1"]["se"]
    personal = r["main"]["interaction"]["ci95"][0]>0 and r["lag"]["interaction"]["estimate"]>0
    data = dict(views=r, candidate=bool(advance), spatial_profile_interaction=bool(personal),
                class_columns=["support","f1","contribution_to_total_nll","predicted_lateral_count"],
                seed_order=SEEDS, seed_columns=METRICS)
    (directory/"internal_report.json").write_text(json.dumps(data,indent=2,allow_nan=False))
    def show(x):
        lo, hi = x["ci95"]
        return f"{x['estimate']:+.5f} [{lo:+.5f}, {hi:+.5f}]"
    lines = ["# 历史起点精度与个人档案", "", "67 场，72,232 条可评分查询，三个种子的第 120 轮。差值为正表示改善。"]
    for view, v in r.items():
        lines.extend(["", f"## {view}", "", "| 长期个人偏差 | 历史位置 | NLL | Top-1 | Macro-F1 |",
                      "|---|---|---:|---:|---:|"])
        for key, model in v["models"].items():
            arm, space = key.split("/")
            profile = "有" if arm==ARMS[0] else "无"
            loc = "九区" if space=="coarse" else "九区＋格内坐标"
            s = model["scores"]
            lines.append(f"| {profile} | {loc} | {s['nll']:.5f} | {s['top1']:.2%} | {s['macro_f1']:.2%} |")
        lines.extend(["","| 精细位置的作用 | NLL 降幅及配对 95% 区间 | 动作选择贡献 | 参与权重贡献 |",
                      "|---|---:|---:|---:|"])
        for arm in ARMS:
            label = "有个人偏差" if arm==ARMS[0] else "无个人偏差"
            p = v["paths"][arm]
            lines.append(f"| {label} | {show(v['gains'][arm]['nll'])} | {show(p['actions'])} | {show(p['participation'])} |")
        p = v["interaction_paths"]
        lines.append(f"| 个人额外收益 | {show(v['interaction'])} | {show(p['actions'])} | {show(p['participation'])} |")
        lines.extend(["", "完整个人模型逐类比较。贡献按该类样本数计入总体 NLL。", "",
                      "| 动作 | 支持数 | 九区 F1 | 精细 F1 | NLL 改善贡献 | 判为横传次数变化 |","|---|---:|---:|---:|---:|---:|"])
        for action in ACTION13_NAMES:
            c,f = [v["models"][ARMS[0]+"/"+key]["classes"][action] for key in ("coarse","fine")]
            lines.append(f"| {action} | {int(c[0])} | {c[1]:.2%} | {f[1]:.2%} | {c[2]-f[2]:+.5f} | {f[3]-c[3]:+.1f} |")
    lines.extend(["","## 预定判据","",
                  "细坐标模型达到正式调参候选条件。" if advance else "本轮保留九区作为参考模型。",
                  "两视图支持个人额外收益，见分支贡献。" if personal else "个人额外收益尚待确认。",
                  "逐种子成绩、各项配对区间与四组逐类数据见同目录 internal_report.json。"])
    (directory/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    dest = p.parse_args().out
    write(dest, compare(dest))
