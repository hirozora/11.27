"""Score the four paired systems and archive match-level sufficient statistics."""

import json
from pathlib import Path
import numpy as np
from evaluate import SEEDS, contrast
from evaluate_events import PASS, confusion
from score_ownership import measures

ARMS = ("A", "B", "shared", "role")


def score(root):
    summary = {}
    lines = [
        "# Seq2Event 十三类开发验证",
        "",
        "A 为纯基线，B 为长期档案。shared 和 role 分别为共享与角色片段。",
    ]
    for view in ("main", "lag"):
        losses, per_seed, by_match, costs = {}, {}, {}, {}
        reference = None
        for seed in SEEDS:
            folder = root / f"{view}_{seed}"
            costs[seed] = dict(
                upstream=json.loads((folder / "upstream.json").read_text()),
                fragments=json.loads((folder / "calibration.json").read_text()),
                base={
                    n: json.loads((folder / str(n) / "selection.json").read_text())
                    for n in (88, 199, 266)
                },
            )
            with np.load(folder / "266/inputs.npz") as base, np.load(
                root / f"{view}.npz"
            ) as native:
                rows = base["rows"]
                target = native["xy"][rows]
                mask = native["cat"][rows, -1] != 1
            for arm in ARMS:
                xy = np.load(
                    folder / "266" / ("A_xy.npy" if arm == "A" else "B_xy.npy")
                )
                with np.load(folder / f"{arm}_development.npz") as f:
                    match, event, y = [f[k] for k in ("match", "event", "action")]
                    if reference is None:
                        reference = (match, event, y)
                    for x, ref in zip((match, event, y), reference):
                        np.testing.assert_array_equal(x, ref)
                    for variant in ("raw", "temperature", "predicted"):
                        p = f[variant]
                        arrays, other = measures(p, y)
                        key = arm + "_" + variant
                        per_seed.setdefault(key, []).append(
                            dict(
                                **{k: float(v.mean()) for k, v in arrays.items()},
                                **other,
                                coord_rmse=float(
                                    np.square(xy[mask] - target[mask]).mean() ** 0.5
                                ),
                                coord_n=int(mask.sum()),
                            )
                        )
                        if variant == "predicted":
                            losses.setdefault(arm, []).append(arrays)
                            records = []
                            for mid in np.unique(match):
                                take = match == mid
                                cs = take & mask
                                records.append(
                                    dict(
                                        match=int(mid),
                                        actions=int(take.sum()),
                                        passes=int(np.isin(y[take], PASS).sum()),
                                        sums={
                                            k: float(
                                                v[
                                                    (
                                                        take[np.isin(y, PASS)]
                                                        if k == "direction"
                                                        else take
                                                    )
                                                ].sum()
                                            )
                                            for k, v in arrays.items()
                                        },
                                        coord_sse=float(
                                            np.square(xy[cs] - target[cs]).sum()
                                        ),
                                        coord_n=int(cs.sum()),
                                        confusion=confusion(
                                            y[take], p[take].argmax(1), 13
                                        )["matrix"],
                                    )
                                )
                            by_match[f"{arm}_{seed}"] = records
        effects = {}
        for before, after in (
            ("B", "role"),
            ("shared", "role"),
            ("A", "role"),
            ("A", "B"),
            ("B", "shared"),
        ):
            effects[before + "_" + after] = {}
            for k in ("nll13", "accuracy", "folded", "direction"):
                delta = np.stack(
                    [x[k] - z[k] for x, z in zip(losses[before], losses[after])]
                )
                effects[before + "_" + after][k] = contrast(
                    -delta if k == "accuracy" else delta,
                    match[np.isin(y, PASS)] if k == "direction" else match,
                    SEEDS[0],
                )
        summary[view] = dict(per_seed=per_seed, effects=effects)
        (root / f"matches_{view}.json").write_text(json.dumps(by_match))
        (root / f"training_{view}.json").write_text(json.dumps(costs))
        lines += [
            "",
            f"## {view}",
            "",
            "| 版本 | 十三类 NLL | Top-1 | Macro-F1 | 十类 NLL | 普通传球方向 NLL | 起点 RMSE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key, r in per_seed.items():
            vals = [
                np.mean([v[k] for v in r])
                for k in (
                    "nll13",
                    "accuracy",
                    "macro_f1",
                    "folded",
                    "direction",
                    "coord_rmse",
                )
            ]
            lines.append(f"| {key} | " + " | ".join(f"{v:.6f}" for v in vals) + " |")
        lines += [
            "",
            "| 比较 | NLL 降幅 [95%] | 准确率百分点 [95%] |",
            "|---|---:|---:|",
        ]
        for key, r in effects.items():

            def interval(k, scale):
                a, b = r[k]["interval"]
                return f'{scale*r[k]["gain"]:+.6f} [{scale*a:+.6f}, {scale*b:+.6f}]'

            lines.append(
                f"| {key} | {interval('nll13',1)} | {interval('accuracy',100)} |"
            )

        lines += [
            "",
            "| 模型 | 推断参数总数 | 266 场参与模型准备秒数 | 266 场事件底模重训秒数 | 片段选轮、重训与预测秒数 |",
            "|---|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            resource = []
            for record in costs.values():
                refit = record["base"][266]["refit"]["A" if arm == "A" else "B"]
                upstream = record["upstream"]
                extra = record["fragments"][arm] if arm in ("shared", "role") else {}
                params = (
                    refit["parameters"]
                    + (upstream["actor_266"]["parameters"] if arm != "A" else 0)
                    + extra.get("parameters", 0)
                )
                resource.append(
                    [
                        params,
                        upstream["prepare_266_seconds"] if arm != "A" else 0.0,
                        refit["seconds"],
                        extra.get("seconds", 0.0),
                    ]
                )
            lines.append(
                f"| {arm} | "
                + " | ".join(f"{v:.0f}" for v in np.mean(resource, axis=0))
                + " |"
            )

    def passes(pair):
        return (
            summary["main"]["effects"][pair]["nll13"]["interval"][0] > 0
            and summary["lag"]["effects"][pair]["nll13"]["gain"] > 0
        )

    summary["transfer"] = passes("B_role")
    summary["role_increment"] = summary["transfer"] and passes("shared_role")
    lines += [
        "",
        "主比较判据"
        + ("成立" if summary["transfer"] else "未达到")
        + "。角色归属增量判据"
        + ("成立" if summary["role_increment"] else "未达到")
        + "。",
    ]
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    score(p.parse_args().out)
