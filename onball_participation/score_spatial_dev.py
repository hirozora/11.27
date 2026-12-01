"""Locked development comparisons for fine historical coordinates and nine future zones."""
import argparse
import json
from pathlib import Path

import numpy as np

from build import ACTION13_NAMES
from formal_baselines import EXTERNAL
from formal_data import SEEDS
from score_formal import counts
from score_structured_dev import METRICS, SIGNS, paired, simultaneous, summary

FULL = "team_joint"
CONTROL = "team_joint_no_profile"


def compare(out, coarse, formal):
    rng = np.random.default_rng(20260715)
    draws = np.vstack([np.ones(57), rng.multinomial(57, np.full(57, 1/57), 10000)])
    reference = None
    stats, scores = {}, {}
    contrasts, external, family = {}, {}, {}

    def read(key, folder, arm, scheme):
        nonlocal reference
        samples = []
        for seed in SEEDS:
            path = folder / f"{arm}_{seed}" / f"dev_{scheme}.npz"
            sample, reference = counts(path, reference)
            assert len(reference) == 61803
            samples.append(sample)
        stats[key] = np.stack(samples)
        est, scores[key] = summary(samples, draws)
        return est

    for view in ("main", "lag"):
        key = view + "/top1/"
        fine = read(key+"fine", out/view, FULL, "top1")
        base = read(key+"coarse", coarse/view, FULL, "top1")
        contrasts[key+"spatial_gain"] = paired((fine-base)*SIGNS)
        for track in ("equal", "native"):
            for arm in EXTERNAL:
                name = f"{track}/{view}/{arm}"
                opponent = read(name, formal/"runs"/track/view, arm, "top1")
                gain = (fine-opponent)*SIGNS
                external[name] = paired(gain)
                for i, metric in enumerate(METRICS[:2]):
                    family[name, metric] = gain[:,i]

    estimates = {}
    for space, root in (("fine", out), ("coarse", coarse)):
        for role, arm in (("personal", FULL), ("no_profile", CONTROL)):
            key = f"main/fixed/{space}/{role}"
            estimates[space, role] = read(key, root/"main", arm, "fixed")
    gains = {}
    for role in ("personal", "no_profile"):
        gains[role] = (estimates["fine", role]-estimates["coarse", role])*SIGNS
        contrasts["main/fixed/spatial_gain/"+role] = paired(gains[role])
    for space in ("fine", "coarse"):
        contrasts["main/fixed/personal_gain/"+space] = paired(
            (estimates[space, "personal"]-estimates[space, "no_profile"])*SIGNS)
    contrasts["main/fixed/interaction"] = paired(gains["personal"]-gains["no_profile"])
    assert len(family) == 48
    critical, passed = simultaneous(external, family)
    consistent = all(contrasts[key]["nll"]["gain"] > 0 for key in
                     ("main/top1/spatial_gain","lag/top1/spatial_gain","main/fixed/spatial_gain/personal"))
    np.savez_compressed(out/"by_match.npz", **stats)
    return dict(scores=scores, mechanisms=contrasts, external=external, critical=critical,
                class_columns=["support","precision","recall","f1"], spatial_gain_consistent=consistent,
                development_criterion_met=passed)


def interval(cell, metric, bounds):
    scale = 1 if metric == "nll" else 100
    lo, hi = cell[bounds]
    return f"{scale*cell['gain']:+.5f} [{scale*lo:+.5f}, {scale*hi:+.5f}]"


def render(r):
    lines = ["# 精细历史起点的正式开发比较", "",
             "57 场开发比赛，61,803 条可评分查询。NLL 越低越好。差值表中正数为改善，分类差值单位为百分点。",
             "", "| 视图与模型 | NLL | Top-1 | Macro-F1 |","|---|---:|---:|---:|"]
    for name, s in r["scores"].items():
        lines.append(f"| {name} | {s['nll']:.5f} | {s['top1']:.2%} | {s['macro_f1']:.2%} |")
    for section,title in (("mechanisms","同模型对照与固定策略四组实验"),("external","六个基线的比较")):
        lines += ["",f"## {title}", "",
                  "整场配对 95% 区间。" if section=="mechanisms" else
                  "NLL 与 Top-1 列给出覆盖 48 项比较的同时 95% 区间。Macro-F1 列为逐项 95% 区间。",
                  "", "| 对照 | NLL 改善 | Top-1 改善 | Macro-F1 改善 |","|---|---:|---:|---:|"]
        for name, row in r[section].items():
            values = [interval(row[m], m, "simultaneous95" if section=="external" and m!="macro_f1" else "paired95") for m in METRICS]
            lines.append("| " + " | ".join([name,*values]) + " |")
    for view in ("main","lag"):
        lines += ["", f"## {view} 十三类动作", "", "| 动作 | 支持数 | 粗坐标 F1 | 细坐标 F1 | 增强 Seq2Event 等长 F1 |",
                  "|---|---:|---:|---:|---:|"]
        tables = [r["scores"][key]["per_class"] for key in
                  (view+"/top1/coarse",view+"/top1/fine",f"equal/{view}/seq_person")]
        focus = ("long_pass","cross","shot","clearance")
        for name in (*focus, *(k for k in ACTION13_NAMES if k not in focus)):
            cells = [table[name] for table in tables]
            lines.append(f"| {name} | {int(cells[0][0])} | " + " | ".join(f"{c[3]:.2%}" for c in cells) + " |")
    interaction = r["mechanisms"]["main/fixed/interaction"]["nll"]
    lines += ["", "## 开发判定", "",
              "完整模型在三项比较中均降低 NLL。" if r["spatial_gain_consistent"] else "完整模型的空间收益未在三项比较中均体现。",
              f"长期个人偏差带来的额外空间收益为 {interval(interaction, 'nll', 'paired95')}。",
              "达到 48 项点估计均改善的开发判据。" if r["development_criterion_met"] else "尚未达到 48 项点估计均改善的开发判据。",
              "各项领先幅度和不确定性见配对区间。"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "coarse", "formal"):
        p.add_argument("--"+k, required=True, type=Path)
    a = p.parse_args()
    result = compare(a.out, a.coarse, a.formal)
    report = render(result)
    (a.out/"development.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    (a.out/"RESULTS.md").write_text(report)
    print("Development report written to", a.out/"RESULTS.md", flush=True)
