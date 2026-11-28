"""Score completed paired runs. All contrasts are action-weighted and matched by game."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import SEEDS, contrast
from evaluate_events import PASS
from train_events import EventModel, action_profiles
import torch


def event_losses(p, y):
    p = p.astype(np.float64)
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
    assert (p > 0).all()
    nll = -np.log(p[np.arange(len(y)), y])
    simple = np.isin(y, PASS)
    coarse = nll.copy()
    coarse[simple] = -np.log(p[simple][:, PASS].sum(1))
    return dict(nll13=nll, folded=coarse, direction=(nll - coarse)[simple])


def dataset(data, root, v):
    with np.load(data / f"{v}.npz") as f, np.load(root / "inputs" / f"{v}.npz") as h:
        np.testing.assert_array_equal(f["event"], h["event"])
        valid = f["val"] & (f["slot"] >= 0)
        x = {k: f[k][valid] for k in ("match", "event", "player", "slot", "zone", "action13")}
        x.update({k: h[k][valid] for k in ("delivered", "previous")})
        x["last"] = h["marker"][valid, -1]
    return x


def checked_curve(path):
    curve = json.loads((path / "curve.json").read_text())
    assert [p[0] for p in curve] == list(range(4, 121, 4))
    return min(v for _, v in curve)


def event_view(data, root, v):
    x = dataset(data, root, v)
    keep = x["delivered"] > 0
    match, event, prev, y = [x[k][keep] for k in ("match", "event", "previous", "action13")]
    simple = np.isin(y, PASS)
    groups = {}
    for arm in ("reference", "masked", "open"):
        metrics = []
        for seed in SEEDS:
            path = root / "event" / f"{v}_{seed}" / arm
            if arm == "reference":
                with np.load(data / "event13" / f"{v}_{seed}" / "personal" / "validation.npz") as f:
                    np.testing.assert_array_equal(f["event"], x["event"])
                    p = f["predicted"][keep]
            else:
                with np.load(path / "validation.npz") as f:
                    for k, a in (
                        ("match", match),
                        ("event", event),
                        ("previous", prev),
                        ("action13", y),
                    ):
                        np.testing.assert_array_equal(f[k], a)
                    np.testing.assert_array_equal(
                        f["direction"], x["delivered"][keep] if arm == "open" else np.zeros(len(y))
                    )
                    p = f["predicted"]
            loss = event_losses(p, y)
            if arm != "reference":
                assert abs(loss["nll13"].mean() - checked_curve(path)) < 2e-6
            metrics.append(loss)
        groups[arm] = {k: np.stack([m[k] for m in metrics]) for k in metrics[0]}
    delta = {k: groups["masked"][k] - groups["open"][k] for k in groups["open"]}
    report = dict(
        n=len(y),
        means={g: {k: a.mean() for k, a in m.items()} for g, m in groups.items()},
        gains={
            k: contrast(a, match[simple] if k == "direction" else match, SEEDS[0])
            for k, a in delta.items()
        },
    )
    report["previous_pass"] = {}
    for i, name in enumerate(("forward", "backward", "lateral", "stationary"), 1):
        ix = x["delivered"][keep] == i
        report["previous_pass"][name] = dict(
            n=int(ix.sum()),
            matches=int(np.unique(match[ix]).size),
            masked=groups["masked"]["nll13"][:, ix].mean(),
            opened=groups["open"]["nll13"][:, ix].mean(),
        )
    return report, pd.MultiIndex.from_arrays([match, event, prev]), delta["nll13"]


def rank(p, y):
    truth = p[np.arange(len(y)), y, None]
    higher = (p > truth).sum(1)
    equal = (p == truth).sum(1)
    return [np.clip((k - higher) / equal, 0, 1) for k in (1, 3)]


@torch.no_grad()
def event_branches(data, v, seed, tables):
    net = EventModel(13)
    net.load_state_dict(
        torch.load(
            data / "event13" / f"{v}_{seed}" / "personal" / "best.pt",
            weights_only=True,
            map_location="cpu",
        )
    )
    net.eval()
    feat, lookup, keys = tables
    offset = net.area.weight + net.profile(lookup)
    branch = np.empty((len(keys), 11, 9, 13), np.float32)
    for rows in torch.arange(len(keys)).split(512):
        branch[rows] = (
            (net.context_logits(feat, rows)[:, None, None] + offset[keys[rows]]).softmax(-1).numpy()
        )
    return branch


def player_view(data, root, matches, v):
    x = dataset(data, root, v)
    with np.load(data / f"{v}.npz") as f:
        valid = f["val"] & (f["slot"] >= 0)
        _, _, _, table, key = action_profiles(
            matches,
            *[f[k] for k in ("match", "val", "slot", "zone", "action13", "player", "group")],
        )
        tables = (
            {k: torch.as_tensor(f[k][valid]) for k in ("token", "wzone", "age", "context")},
            torch.tensor(table),
            torch.tensor(key[valid]).long(),
        )
    arms = [f"{j:03b}" for j in range(8)]
    last = x["last"].astype(int)
    y = x["slot"].astype(int)
    b = np.arange(len(y))
    match = x["match"]
    simple = x["delivered"] > 0
    switched = simple & (last != y)
    repeat = simple & (last == y)
    measures = {a: [] for a in arms}
    for seed in SEEDS:
        branch = event_branches(data, v, seed, tables)
        archived = data / "event13" / f"{v}_{seed}"
        with np.load(archived / "participants.npz") as f, np.load(
            archived / "personal" / "validation.npz"
        ) as old:
            np.testing.assert_array_equal(f["event"], x["event"])
            np.testing.assert_array_equal(f["player"], x["player"])
            replay = np.einsum("bpz,bpza->ba", f["joint"], branch)
            np.testing.assert_allclose(replay, old["predicted"], atol=2e-6, rtol=2e-5)
        for arm in arms:
            path = root / "player" / f"{v}_{seed}" / arm
            with np.load(path / "validation.npz") as f:
                for k in ("player", "match", "event"):
                    np.testing.assert_array_equal(f[k], x[k])
                joint = f["joint"]
            ep = np.einsum("bpz,bpza->ba", joint, branch)
            np.savez(path / "events.npz", event=x["event"], match=match, predicted=ep)
            downstream = event_losses(ep, x["action13"])["nll13"]
            j = joint.astype(np.float64)
            p = j.sum(2)
            actor = -np.log(p[b, y])
            jloss = -np.log(j[b, y, x["zone"]])
            assert abs(actor.mean() - checked_curve(path)) < 1e-5
            p_other = p[switched].copy()
            p_other[np.arange(len(p_other)), last[switched]] = 0
            p_other /= p_other.sum(1, keepdims=True)
            cond = -np.log(p_other[np.arange(len(p_other)), y[switched]])
            pprev = p[b[simple], last[simple]]
            same = last[simple] == y[simple]
            top1, top3 = rank(p, y)
            values = dict(
                actor=actor,
                top1=top1,
                top3=top3,
                joint=jloss,
                zone_given_actor=jloss - actor,
                repeat_binary=-np.log(np.where(same, pprev, 1 - pprev)),
                repeat_actor=actor[repeat],
                switched=cond,
                switched_top1=rank(p_other, y[switched])[0],
                event13=downstream,
            )
            for i in range(1, 5):
                values[f"switch_dir{i}"] = cond[x["delivered"][switched] == i]
            measures[arm].append(values)
    mat = {a: {k: np.stack([m[k] for m in measures[a]]) for k in measures[a][0]} for a in arms}

    def axis(k):
        if k.startswith("switch_dir"):
            return match[switched & (x["delivered"] == int(k[-1]))]
        if k.startswith("switched"):
            return match[switched]
        if k == "repeat_binary":
            return match[simple]
        if k == "repeat_actor":
            return match[repeat]
        return match

    def paired(weights):
        effects = {}
        for k in mat["000"]:
            v = sum(w * mat[a][k] for a, w in weights.items())
            if k in ("top1", "top3", "switched_top1"):
                v = -v
            effects[k] = contrast(v, axis(k), SEEDS[0])
        return effects

    effects = {"marker_only": paired({"000": 1, "100": -1})}
    for size in range(1, 4):
        for subset in itertools.combinations(range(3), size):
            weights = {
                arm: (-1) ** (size + 1 + sum(int(arm[i]) for i in subset)) / 2 ** (3 - size)
                for arm in arms
            }
            effects["".join("ADS"[i] for i in subset)] = paired(weights)
    return dict(
        n=len(y),
        means={a: {k: float(m.mean()) for k, m in vals.items()} for a, vals in mat.items()},
        effects=effects,
    )


def interval(c):
    return f"{c['gain']:+.5f} [{c['interval'][0]:+.5f}, {c['interval'][1]:+.5f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=("event", "player"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--matches", type=Path, required=True)
    a = p.parse_args()
    rep = {}
    torch.set_num_threads(2)
    lines = []
    aligned = {}
    for v in ("main", "lag"):
        if a.experiment == "event":
            s, idx, d = event_view(a.data, a.runs, v)
            aligned[v] = (idx, d)
            lines.extend(
                [
                    f"## {v}",
                    "",
                    f"配对目标 {s['n']:,} 条。",
                    "",
                    "| 条件 | 十三类 NLL | 折叠十类 NLL | 条件方向 NLL |",
                    "|---|---:|---:|---:|",
                ]
            )
            for g, label in [
                ("reference", "既有严格模型参考"),
                ("masked", "已交付，遮蔽"),
                ("open", "已交付，开放"),
            ]:
                m = s["means"][g]
                lines.append(
                    f"| {label} | {m['nll13']:.5f} | {m['folded']:.5f} | {m['direction']:.5f} |"
                )
            for k, c in s["gains"].items():
                lines.extend(
                    [
                        "",
                        f"{k} 配对降幅 {interval(c)}，逐种子 "
                        + ", ".join(f"{n:+.5f}" for n in c["by_seed"])
                        + "。",
                    ]
                )
            lines.extend(
                [
                    "",
                    "| 上一脚方向 | 动作数 | 比赛数 | 遮蔽 NLL | 开放 NLL |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for label, group in zip(("前向", "后向", "横传", "原地"), s["previous_pass"].values()):
                lines.append(
                    f"| {label} | {group['n']:,} | {group['matches']} | {group['masked']:.5f} | {group['opened']:.5f} |"
                )
        else:
            s = player_view(a.data, a.runs, pd.read_parquet(a.matches), v)
            lines.extend(
                [
                    f"## {v}",
                    "",
                    "| ADS | 执行者 NLL | Top-1 | Top-3 | 联合 NLL | 换执行者条件 NLL | 下游事件 NLL |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for g, m in s["means"].items():
                lines.append(
                    f"| {g} | {m['actor']:.5f} | {m['top1']:.2%} | {m['top3']:.2%} | {m['joint']:.5f} | {m['switched']:.5f} | {m['event13']:.5f} |"
                )
            lines.extend(
                [
                    "",
                    "| 对照 | 执行者 NLL 降幅 | 换执行者 NLL 降幅 | 下游事件 NLL 降幅 |",
                    "|---|---:|---:|---:|",
                ]
            )
            for key, vals in s["effects"].items():
                lines.append(
                    "| "
                    + " | ".join(
                        [key, *[interval(vals[k]) for k in ("actor", "switched", "event13")]]
                    )
                    + " |"
                )
        lines.append("")
        rep[v] = s
    if aligned:
        mi, md = aligned["main"]
        li, ld = aligned["lag"]
        common = mi.intersection(li)
        assert len(common) == 20015
        rep["common"] = {
            v: contrast(
                d[:, idx.get_indexer(common)], common.get_level_values(0).to_numpy(), SEEDS[0]
            )
            for v, (idx, d) in aligned.items()
        }
        lines.append(
            "两个视图看见同一脚传球的 20,015 个目标上，十三类 NLL 降幅分别为 "
            + interval(rep["common"]["main"])
            + " 和 "
            + interval(rep["common"]["lag"])
            + "。"
        )
    dest = a.runs / a.experiment
    (dest / "summary.json").write_text(
        json.dumps(rep, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    title = (
        "上一脚已完成且终点可见时，方向对下一事件的价值"
        if a.experiment == "event"
        else "历史动作归属、历史方向及动作监督对执行者预测的影响"
    )
    (dest / "RESULTS.md").write_text(
        "\n".join(["# " + title, "", "英超开发验证，按比赛配对重抽 10,000 次。", "", *lines]) + "\n"
    )


if __name__ == "__main__":
    main()
