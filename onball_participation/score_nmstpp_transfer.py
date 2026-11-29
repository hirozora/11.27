"""Paired match bootstrap and baseline spatial-certainty diagnostic on 57 development matches."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import SEEDS, contrast
from evaluate_events import PASS, confusion
from score_ownership import measures
from train_seq2event_transfer import save_json

ARMS = ("A", "Bgroup", "B", "shared", "D")
PAIRS = (("A", "D"), ("Bgroup", "B"), ("shared", "D"), ("B", "shared"), ("A", "Bgroup"))


def zone_probs(folder, prefix, arm):
    x = np.load(folder / str(prefix) / f"{arm}_zone_scores.npy").astype(np.float64)
    p = np.exp(x - x.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def entropy(p):
    return -(p * np.log(p.clip(1e-300))).sum(1)


def score(root, participants):
    summary = {}
    lines = [
        "# NMSTPP 十三类开发验证",
        "",
        "A 为纯空间基线，Bgroup 和 B 分别读取位置组和本人长期档案。shared 加共享片段，D 再加位置组传球方向头。",
    ]
    for view in ("main", "lag"):
        losses, records, spatial_bins, metrics, resources = {}, {}, [], {}, {}
        keys = None
        with np.load(root / f"{view}.npz") as native:
            labels, event_ids = native["target20"], native["event"]
        for seed in SEEDS:
            folder = root / f"{view}_{seed}"
            dirs = root / "directions" / folder.name
            selection = json.loads((folder / "266/selection.json").read_text())["refit"]
            shared = json.loads((folder / "calibration.json").read_text())["shared"]
            actor = json.loads(
                (participants / folder.name / "upstream.json").read_text()
            )
            direction = json.loads((dirs / "resources.json").read_text())
            with np.load(folder / "266/inputs.npz") as f:
                rows = f["rows"]
                np.testing.assert_array_equal(f["event"], event_ids[rows])
                match = f["match"]
            cut = np.quantile(entropy(zone_probs(folder, 199, "A")), [1 / 3, 2 / 3])
            bins = np.searchsorted(cut, entropy(zone_probs(folder, 266, "A")))
            for arm in ARMS:
                path = (
                    dirs / "role.npz"
                    if arm == "D"
                    else folder / f"{arm}_development.npz"
                )
                base = arm if arm in ("A", "Bgroup") else "B"
                z = zone_probs(folder, 266, base)
                zloss = -np.log(z[np.arange(len(rows)), labels[rows]].clip(1e-300))
                zhit = z.argmax(1) == labels[rows]
                refit = selection[base]
                res = dict(
                    parameters=refit["parameters"],
                    event_refit_seconds=refit["seconds"],
                    participant_prepare_seconds=0.0,
                    shared_seconds=0.0,
                    direction_seconds=0.0,
                )
                if arm != "A":
                    res["parameters"] += actor["actor_266"]["parameters"]
                    res["participant_prepare_seconds"] = actor["prepare_266_seconds"]
                if arm in ("shared", "D"):
                    res["parameters"] += shared["parameters"]
                    res["shared_seconds"] = shared["seconds"]
                if arm == "D":
                    res["parameters"] += direction["parameters"]
                    res["direction_seconds"] = direction["seconds"]
                resources.setdefault(arm, []).append(res)
                with np.load(path) as f:
                    y = f["action"]
                    np.testing.assert_array_equal(f["event"], event_ids[rows])
                    np.testing.assert_array_equal(f["match"], match)
                    if keys is None:
                        keys = (match, f["event"], y)
                    for k, ref in zip(("match", "event", "action"), keys):
                        np.testing.assert_array_equal(f[k], ref)
                    for variant in (
                        ("raw", "predicted")
                        if arm == "D"
                        else ("raw", "temperature", "predicted")
                    ):
                        p = f[variant]
                        arrays, extra = measures(p, y)
                        metrics.setdefault(f"{arm}_{variant}", []).append(
                            dict(
                                **{k: float(v.mean()) for k, v in arrays.items()},
                                **extra,
                                zone_nll=float(zloss.mean()),
                                zone_accuracy=float(zhit.mean()),
                            )
                        )
                    losses.setdefault(arm, []).append(arrays)
                    records[f"{arm}_{seed}"] = []
                    for mid in np.unique(match):
                        mask = match == mid
                        passes = np.isin(y, PASS)
                        records[f"{arm}_{seed}"].append(
                            dict(
                                match=int(mid),
                                n=int(mask.sum()),
                                passes=int((mask & passes).sum()),
                                zone_nll_sum=float(zloss[mask].sum()),
                                zone_hits=int(zhit[mask].sum()),
                                confusion=confusion(y[mask], p[mask].argmax(1), 13)[
                                    "matrix"
                                ],
                                sums={
                                    k: float(
                                        v[
                                            mask[passes] if k == "direction" else mask
                                        ].sum()
                                    )
                                    for k, v in arrays.items()
                                },
                            )
                        )
            diff = losses["Bgroup"][-1]["nll13"] - losses["B"][-1]["nll13"]
            spatial_bins.append(
                dict(
                    seed=seed,
                    entropy_cuts=cut.tolist(),
                    low_to_high_entropy=[
                        dict(
                            n=int((bins == i).sum()), gain=float(diff[bins == i].mean())
                        )
                        for i in range(3)
                    ],
                )
            )
            c, d = losses["shared"][-1], losses["D"][-1]
            np.testing.assert_allclose(c["folded"], d["folded"], atol=2e-6, rtol=0)
            np.testing.assert_allclose(
                (c["nll13"] - d["nll13"]).mean(),
                np.isin(y, PASS).mean() * (c["direction"] - d["direction"]).mean(),
                atol=2e-6,
                rtol=0,
            )
        assert (
            len(np.unique(match)) == 57
            and len(match) == {"main": 64975, "lag": 64966}[view]
        )
        effects = {}
        for before, after in PAIRS:
            pair = effects[f"{before}_{after}"] = {}
            for k in ("nll13", "accuracy", "direction", "folded"):
                delta = np.stack(
                    [a[k] - b[k] for a, b in zip(losses[before], losses[after])]
                )
                pair[k] = contrast(
                    -delta if k == "accuracy" else delta,
                    match[np.isin(y, PASS)] if k == "direction" else match,
                    SEEDS[0],
                )
        summary[view] = dict(
            per_seed=metrics,
            effects=effects,
            resources=resources,
            spatial_bins=spatial_bins,
        )
        save_json(root / f"matches_{view}.json", records)
        lines += [
            "",
            f"## {view}",
            "",
            "| 模型 | NLL | Top-1 | Macro-F1 | 十类 NLL | 方向 NLL | 20区 NLL | 20区 Top-1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            vals = [
                np.mean([m[k] for m in metrics[f"{arm}_predicted"]])
                for k in (
                    "nll13",
                    "accuracy",
                    "macro_f1",
                    "folded",
                    "direction",
                    "zone_nll",
                    "zone_accuracy",
                )
            ]
            lines.append(
                "| " + arm + " | " + " | ".join(f"{x:.5f}" for x in vals) + " |"
            )
        lines += [
            "",
            "| 比较 | NLL 降幅与 95% 区间 | Top-1 增益与 95% 区间（百分点） |",
            "|---|---:|---:|",
        ]
        for pair, r in effects.items():
            cells = []
            for k, scale in (("nll13", 1), ("accuracy", 100)):
                lo, hi = r[k]["interval"]
                cells.append(
                    f'{scale*r[k]["gain"]:+.6f} [{scale*lo:+.6f}, {scale*hi:+.6f}]'
                )
            lines.append("| " + pair + " | " + " | ".join(cells) + " |")
        lines += [
            "",
            "按纯模型预测区域的熵由低到高，个人档案相对位置组的平均 NLL 降幅为 "
            + "、".join(
                f"{np.mean([s['low_to_high_entropy'][i]['gain'] for s in spatial_bins]):+.6f}"
                for i in range(3)
            )
            + "。",
        ]
    summary["criteria"] = {
        k: summary["main"]["effects"][k]["nll13"]["interval"][0] > 0
        and summary["lag"]["effects"][k]["nll13"]["gain"] > 0
        for k in summary["main"]["effects"]
    }
    lines += [
        "",
        "主比较 A 对 D 的预定判据"
        + ("成立。" if summary["criteria"]["A_D"] else "未达到。"),
    ]
    save_json(root / "summary.json", summary)
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "participants"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    score(a.out, a.participants)
