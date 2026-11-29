"""Replay NMSTPP from the fitted weights, chronological training banks and label-free inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from build import GROUP_OF, GROUPS, target_action13
from build_candidates import role_index
from evaluate import SEEDS, contrast
from seq2event_fragments import step_roles
from train import deterministic
from train_events import action_profiles, center_log, role_prior
from train_fragments import FragmentHead
from train_marked import MarkedActor
from train_nmstpp_transfer import Forecast
from train_pass_direction_heads import PASS, DirectionHead, context, profiles
from train_residual_actions import split_rows


def read(path, keys):
    with np.load(path) as f:
        return {k: f[k] for k in keys.split()}


def historical_groups(pm, day, roles, ids, goalkeepers):
    """Use only matches strictly before this day, without consulting any match's eventual squad."""
    prior = pm.loc[pm.date.lt(day)]
    totals = prior.groupby("player_id", sort=False)[
        ["weight", "horizontal", "lateral"]
    ].sum()
    weights = totals.weight.to_numpy()
    labels = role_index(
        totals.horizontal.to_numpy() / weights,
        totals.lateral.to_numpy() / weights,
        roles,
    )
    groups = np.full(len(ids), 7, np.uint8)
    groups[np.searchsorted(ids, totals.index)] = [
        GROUPS.index(GROUP_OF[roles[j]]) for j in labels
    ]
    groups[np.isin(ids, goalkeepers)] = GROUPS.index("GK")
    return groups


def training_banks(a, match_info, b, fragments, days, splits):
    """Compare every fitting-day profile with its strictly earlier counts, then freeze at each cutoff."""
    train_matches = match_info.loc[
        match_info.block.eq("model_train"), "match_id"
    ].tolist()
    prefix_filter = [("match_id", "in", train_matches)]
    pm = pd.read_parquet(
        a.data / "player_match.parquet",
        columns=["match_id", "player_id", "n_events", "dx", "mean_y"],
        filters=prefix_filter,
    )
    pm = pm.dropna(subset=["dx"]).copy()
    pm["date"] = pm.match_id.map(match_info.set_index("match_id").date)
    pm["weight"] = pm.n_events.astype(float)
    pm["horizontal"], pm["lateral"] = pm.weight * pm.dx, pm.weight * pm.mean_y
    public = json.loads(a.players.read_text())
    goalkeepers = [p["wyId"] for p in public if p["role"]["code2"] == "GK"]
    ids = np.unique(
        np.r_[
            0,
            pm.player_id.to_numpy(),
            [p["wyId"] for p in public],
            b["player"].ravel(),
            fragments["actor"].ravel(),
        ]
    )
    pid = np.searchsorted(ids, b["player"])
    roles = json.loads((a.data / "model/summary.json").read_text())["roles"]
    with np.load(a.runs / f"{a.view}.npz") as f:
        zone, action, slot = [f[k] for k in ("zone", "action13", "slot")]
    by_day = sorted(set(days[splits[4]]))
    # Poison every development outcome before calling the actual fitting-profile builder.
    # These invalid values would also fail if any validation label were used for a training count.
    val = b["val"]
    zone[val], action[val], slot[val] = -100, -100, -100
    actual_role, actual_person, *_ = action_profiles(
        match_info, b["match"], val, slot, zone, action, b["player"], b["group"]
    )
    outcomes = pd.read_parquet(
        a.data / "actions.parquet",
        columns=[
            "match_id",
            "event_id",
            "player_id",
            "action",
            "x",
            "y",
            "end_x",
            "end_y",
        ],
        filters=prefix_filter,
    ).set_index("event_id", drop=False, verify_integrity=True)
    train = splits[4]
    src = outcomes.loc[b["event"][train]]
    np.testing.assert_array_equal(src.match_id, b["match"][train])
    np.testing.assert_array_equal(target_action13(src, src), action[train])
    np.testing.assert_array_equal(b["player"][train, slot[train]], src.player_id)
    xy = src[["x", "y"]].to_numpy()
    np.testing.assert_array_equal(
        np.minimum((xy * 3 / 100).astype(int), 2) @ [3, 1], zone[train]
    )
    pc = np.zeros((len(ids), 9, 13), np.int64)
    gc = np.zeros((8, 9, 13), np.int64)
    for day in by_day:
        same_day = np.flatnonzero((days == day) & ~val)
        group = historical_groups(pm, day, roles, ids, goalkeepers)
        np.testing.assert_array_equal(group[pid[same_day]], b["group"][same_day])
        rows = same_day[slot[same_day] >= 0]
        p = pid[rows, slot[rows]]
        g, z, y = group[p], zone[rows], action[rows]
        prior = role_prior(gc)[g, z]
        n = pc[p, z]
        np.testing.assert_array_equal(center_log(prior), actual_role[rows])
        np.testing.assert_array_equal(
            center_log((n + 50 * prior) / (n.sum(-1, keepdims=True) + 50)),
            actual_person[rows],
        )
        np.add.at(pc, (p, z, y), 1)
        np.add.at(gc, (g, z, y), 1)
    cutoffs = [days[i].max() + 1 for i in (splits[1], splits[3], splits[4])]
    groups = {
        k: historical_groups(pm, cut, roles, ids, goalkeepers)
        for k, cut in zip((88, 199, 266), cutoffs)
    }
    np.testing.assert_array_equal(groups[266][pid[val]], b["group"][val])
    rg = role_prior(gc)
    person = (pc[:, None] + 50 * rg) / (pc.sum(-1, keepdims=True)[:, None] + 50)
    ordinary = np.isin(action[train], PASS)
    passes = src.iloc[np.flatnonzero(ordinary)]
    rows = train[ordinary]
    length = np.hypot(
        (passes.end_x - passes.x) * 1.05, (passes.end_y - passes.y) * 0.68
    )
    dr = np.searchsorted(PASS, action[rows])
    bin_id = np.where(
        dr == 3, 9, 3 * dr + np.searchsorted([10.0, 20.0], length, side="right")
    )
    # Only role counts enter D, so every pass can share a dummy personal bin here.
    direction, _ = profiles(
        np.zeros(len(rows), int), b["group"][rows, slot[rows]], zone[rows], bin_id, 1
    )
    return (
        ids,
        pid,
        groups,
        center_log(rg),
        center_log(person),
        direction,
        dict(
            train_days=len(by_day),
            fit_actions=len(train),
            training_simple_passes=len(rows),
        ),
    )


def normalization(native, rows):
    count = 0
    total = np.zeros(6)
    squares = np.zeros(6)
    for j in range(0, len(rows), 2048):
        i = rows[j : j + 2048]
        x = native["cont"][i][native["valid"][i]].astype(float)
        count += len(x)
        total += x.sum(0)
        squares += (x * x).sum(0)
    mean = total / count
    return mean, np.sqrt(np.maximum(squares / count - mean * mean, 1e-10))


def checkpoint(module, path, device):
    module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return module.to(device).eval()


@torch.inference_mode()
def actor_distribution(a, path, rows, b, marker, roles, mask_directions):
    net = checkpoint(MarkedActor(), path, a.device)
    tensor = lambda x: torch.as_tensor(x, device=a.device)
    d = {k: tensor(b[k][rows]) for k in ("token", "wzone", "age", "context", "hist")}
    d.update(
        marker=tensor(marker["marker"][rows]),
        strict=tensor(marker["strict"][rows]),
        mask=tensor(b["player"][rows] != 0),
        role=F.one_hot(tensor(roles).long(), 8).float(),
    )
    q, masked = [], []
    for i in torch.arange(len(rows), device=a.device).split(256):
        for allowed, out in [(True, q)] + (
            [(False, masked)] if mask_directions else []
        ):
            s, h = net(d, i, True, allowed)
            out.append(
                (s.softmax(-1)[..., None] * net.area(h).softmax(-1)).cpu().numpy()
            )
    return np.concatenate(q), (np.concatenate(masked) if masked else None)


def participant(a, seed, fold, folder, rows, b, marker, roles):
    path = {
        88: a.runs / "action_ownership" / folder / "warm_111.pt",
        199: a.runs / "residual_actions" / folder / "history_111.pt",
        266: a.runs / "seq2event_transfer" / folder / "actor.pt",
    }[fold]
    with np.load(a.runs / "nmstpp_transfer" / folder / str(fold) / "inputs.npz") as f:
        np.testing.assert_array_equal(f["rows"], rows)
        np.testing.assert_array_equal(f["group"], roles)
        expected = f["joint"]
    q, masked = actor_distribution(a, path, rows, b, marker, roles, fold == 266)
    np.testing.assert_allclose(
        q, expected, atol=2e-6, rtol=0, err_msg=f"participant {fold}/{seed}"
    )
    return q, masked, float(np.abs(q - expected).max())


@torch.inference_mode()
def forecasts(
    a,
    folder,
    rows,
    b,
    native,
    fragments,
    group,
    step_role,
    pid,
    tables,
    direction,
    q,
    q0,
    mean,
    scale,
    *,
    source,
):
    root = source / folder
    dr = source / "directions" / folder
    models = {
        arm: checkpoint(Forecast(arm != "A"), root / "266" / f"{arm}.pt", a.device)
        for arm in ("A", "Bgroup", "B")
    }
    shared = checkpoint(FragmentHead(transfer=True), root / "shared.pt", a.device)
    params = json.loads((root / "calibration.json").read_text())
    alpha = json.loads((dr / "role.json").read_text())
    assert (
        params["B"]["temperature"]
        == params["shared"]["temperature"]
        == alpha["temperature"]
    )
    tensor = lambda x: torch.as_tensor(x, device=a.device)
    table_role, table_person = map(tensor, tables)
    n = {k: tensor(v[rows]) for k, v in native.items()}
    n["cont"] = (n["cont"] - tensor(mean).float()) / tensor(scale).float()
    d = {k: tensor(v[rows]) for k, v in fragments.items()}
    d.update(
        token=tensor(b["token"][rows]),
        wzone=tensor(b["wzone"][rows]),
        step_role=tensor(step_role),
        group=tensor(group),
    )
    d["ctx"] = context(d, tensor(b["context"][rows]))
    head = checkpoint(DirectionHead(d["ctx"].shape[1]), dr / "role.pt", a.device)
    arm_names = ("A", "Bgroup", "B", "shared", "D")
    predicted = {arm: [] for arm in arm_names}
    masked = {arm: [] for arm in arm_names}
    for i in torch.arange(len(rows), device=a.device).split(256):
        index = i.cpu().numpy()
        batch = {k: v[i] for k, v in d.items()}
        count = len(index)
        j = torch.arange(count, device=a.device)
        g = batch["group"].long()
        p = tensor(pid[index])
        l = {k: m(n, i)[0] for k, m in models.items()}
        for arm, z in (("Bgroup", table_role[g]), ("B", table_person[p, g])):
            l[arm] = (
                l[arm][:, None, None] + models[arm].area.weight + models[arm].profile(z)
            )
        batch["logits"] = l["B"]
        tb = params["B"]["temperature"]
        pure = (l["A"] / params["A"]["temperature"]).softmax(-1)
        group_cond = (l["Bgroup"] / params["Bgroup"]["temperature"]).softmax(-1)
        base = (l["B"] / tb).softmax(-1)
        combined = torch.lerp(
            base,
            (shared(batch, j, False, shared=True) / tb).softmax(-1),
            params["shared"]["weight"],
        )
        batch.update(
            base4=l["B"][..., PASS],
            fold=torch.zeros_like(j),
            pid=p,
            role_hist=tensor(direction)[None],
        )
        direction_prob = (head(batch, j, False, False) / tb).softmax(-1)
        pass_mass = combined[..., PASS].sum(-1)
        for out, weights in ((predicted, q), (masked, q0)):
            joint = tensor(weights[index])[..., None]
            c = (joint * combined).sum((1, 2))
            raw = c.clone()
            raw[:, PASS] = (joint * pass_mass[..., None] * direction_prob).sum((1, 2))
            for arm, prob in zip(
                arm_names,
                (
                    pure,
                    (joint * group_cond).sum((1, 2)),
                    (joint * base).sum((1, 2)),
                    c,
                    torch.lerp(c, raw, alpha["weight"]),
                ),
            ):
                out[arm].append(prob.cpu().numpy())
    return (
        {k: np.concatenate(x) for k, x in out.items()} for out in (predicted, masked)
    )


@torch.inference_mode()
def seq_fragment_check(a, folder, rows, b, frag, group, old_step, step, q):
    """Isolate the same role-lookup change in the two published Seq2Event fragment heads."""
    root = a.runs / "seq2event_transfer" / folder
    settings = json.loads((root / "calibration.json").read_text())
    logits = np.load(root / "266/B.npy", mmap_mode="r")
    tensor = lambda x: torch.as_tensor(x, device=a.device)
    heads = {
        k: checkpoint(FragmentHead(transfer=True), root / f"{k}.pt", a.device)
        for k in ("shared", "role")
    }
    versions = [{k: [] for k in heads} for _ in range(2)]
    for start in range(0, len(rows), 256):
        sl = slice(start, start + 256)
        ix = rows[sl]
        j = torch.arange(len(ix), device=a.device)
        d = {k: tensor(v[ix]) for k, v in frag.items()}
        d.update(
            token=tensor(b["token"][ix]),
            wzone=tensor(b["wzone"][ix]),
            group=tensor(group[sl]),
            logits=torch.tensor(logits[sl], device=a.device),
        )
        joint = tensor(q[sl])[..., None]
        base = (joint * (d["logits"] / settings["B"]["temperature"]).softmax(-1)).sum(
            (1, 2)
        )
        for source, out in zip((old_step, step), versions):
            d["step_role"] = tensor(source[sl])
            for k, head in heads.items():
                params = settings[k]
                cond = (
                    head(d, j, False, shared=k == "shared") / params["temperature"]
                ).softmax(-1)
                out[k].append(
                    torch.lerp(base, (joint * cond).sum((1, 2)), params["weight"])
                    .cpu()
                    .numpy()
                )
    old, new = [{k: np.concatenate(v) for k, v in ver.items()} for ver in versions]
    for k in heads:
        with np.load(root / f"{k}_development.npz") as f:
            np.testing.assert_array_equal(f["event"], b["event"][rows])
            np.testing.assert_allclose(old[k], f["predicted"], atol=2e-6, rtol=0)
    return old, new


def calibration_check(a, folder, rows, labels):
    """Recompute the selected base temperatures' losses using the 67 calibration matches."""
    root = a.runs / "nmstpp_transfer" / folder
    cal = json.loads((root / "calibration.json").read_text())
    with np.load(root / "199/inputs.npz") as f:
        np.testing.assert_array_equal(f["rows"], rows)
        joint = f["joint"]
    errors = {}
    for arm in ("A", "Bgroup", "B"):
        best, _, t = min(cal[arm]["grid"])
        assert t == cal[arm]["temperature"]
        scores = np.load(root / "199" / f"{arm}.npy", mmap_mode="r")
        loss = 0.0
        for j in range(0, len(rows), 512):
            ix = slice(j, j + 512)
            s = torch.tensor(scores[ix], device=a.device)
            p = (s / t).softmax(-1)
            if arm != "A":
                p = (p * torch.as_tensor(joint[ix], device=a.device)[..., None]).sum(
                    (1, 2)
                )
            y = torch.as_tensor(labels[ix], device=a.device).long()
            loss -= float(p.gather(1, y[:, None]).double().log().sum())
        errors[arm] = abs(loss / len(rows) - best)
        assert errors[arm] < 2e-7, (arm, errors[arm])
    return errors


def refitted_protocol(
    a, b, marker, native, frag, ids, pid, groups, role, person, direction, norm, truth
):
    # Start with every event in the development matches. The actor-reachable
    # indicator is consulted only after output probabilities have been computed.
    rows = np.flatnonzero(b["val"])
    y = truth[rows]
    g = groups[pid[rows]]
    step = groups[np.searchsorted(ids, frag["actor"][rows])]
    with np.load(a.strata) as f:
        np.testing.assert_array_equal(f["event"], b["event"][rows])
        reachable = f["reachable"]
        masks = dict(
            all_events=np.ones(len(rows), bool),
            published_cohort=reachable,
            wide_clean=reachable & f["clear_wide"],
            quiet4=reachable & f["quiet4"],
        )
    losses, hits, missing_directions = {}, {}, {}
    replay, batch_differences = {}, {}
    for seed in SEEDS:
        deterministic(seed)
        folder = f"{a.view}_{seed}"
        q, q0 = actor_distribution(
            a,
            a.runs / "seq2event_transfer" / folder / "actor.pt",
            rows,
            b,
            marker,
            g,
            True,
        )
        pred, masked = forecasts(
            a,
            folder,
            rows,
            b,
            native,
            frag,
            g,
            step,
            pid[rows],
            (role, person),
            direction,
            q,
            q0,
            *norm,
            source=a.refit,
        )
        # A different last batch can select another bfloat16 GRU kernel.
        # Check the exact archive using its batch order separately from the all-event forecast.
        with np.load(a.refit / folder / "266/inputs.npz") as f:
            np.testing.assert_array_equal(f["rows"], rows[reachable])
            published_q = f["joint"]
        matched, _ = forecasts(
            a,
            folder,
            rows[reachable],
            b,
            native,
            frag,
            g[reachable],
            step[reachable],
            pid[rows[reachable]],
            (role, person),
            direction,
            published_q,
            published_q,
            *norm,
            source=a.refit,
        )
        for arm, p in pred.items():
            path = (
                a.refit / "directions" / folder / "role.npz"
                if arm == "D"
                else a.refit / folder / f"{arm}_development.npz"
            )
            with np.load(path) as f:
                np.testing.assert_array_equal(f["event"], b["event"][rows][reachable])
                ref = f["predicted"]
            err = float(np.abs(matched[arm] - ref).max())
            np.testing.assert_allclose(
                matched[arm],
                ref,
                rtol=0,
                atol=2e-6,
                err_msg=f"corrected {a.view}/{seed}/{arm}",
            )
            replay.setdefault(str(seed), {})[arm] = err
            batch_differences.setdefault(str(seed), {})[arm] = float(
                np.abs(p[reachable] - matched[arm]).max()
            )
            losses.setdefault(arm, []).append(
                -np.log(p[np.arange(len(y)), y].astype(float))
            )
            hits.setdefault(arm, []).append((p.argmax(1) == y).astype(float))
            missing_directions.setdefault(arm, []).append(
                -np.log(masked[arm][np.arange(len(y)), y].astype(float))
            )
    report = {
        "max_probability_replay_error": replay,
        "all_event_batch_max_difference": batch_differences,
    }
    for key, mask in masks.items():

        def effect(left, right):
            delta = (np.array(left) - np.array(right))[:, mask]
            return contrast(delta, b["match"][rows][mask], SEEDS[0])

        report[key] = {
            "events": int(mask.sum()),
            "A_D_accuracy": effect(hits["D"], hits["A"]),
            "A_D_all_historical_directions_masked": effect(
                missing_directions["A"], missing_directions["D"]
            ),
        }
        for l, r in (("A", "D"), ("Bgroup", "B"), ("B", "shared"), ("shared", "D")):
            report[key][l + "_" + r] = effect(losses[l], losses[r])
    return report


def main(a):
    match_info = pd.read_parquet(a.data / "model/matches.parquet")
    b = read(
        a.runs / f"{a.view}.npz",
        "match event val player group token wzone age context hist",
    )
    marker = read(a.runs / "direction/inputs" / f"{a.view}.npz", "marker strict")
    frag = read(
        a.runs / "player_fragments" / f"{a.view}.npz",
        "actor marker center seconds local suffix visible",
    )
    native = read(
        a.runs / "nmstpp_transfer" / f"{a.view}.npz", "cat area cont source query"
    )
    native["valid"] = native.pop("source") >= 0
    with np.load(a.runs / f"{a.view}.npz") as f:
        days = match_info.set_index("match_id").loc[b["match"], "date"].to_numpy()
        splits = split_rows(days, b["val"], f["slot"])
        scoring_truth = f["action13"]
    small, warm, inner, hist, train, dev = splits
    assert [len(np.unique(b["match"][k])) for k in splits] == [
        70,
        88,
        160,
        199,
        266,
        57,
    ]
    ids, pid, groups, role, person, direction, report = training_banks(
        a, match_info, b, frag, days, splits
    )
    print(a.view, "chronological profiles and groups verified", flush=True)
    norms = {
        n: normalization(native, k) for n, k in zip((70, 88, 160, 199, 266), splits[:5])
    }
    ref_roles = groups[266]
    # Reconstruct the published rule separately so a change can be attributed to
    # this lookup rather than hidden differences in the trained network.
    old_keys = pd.read_parquet(
        a.data / "model/history.parquet", columns=["match_id", "player_id"]
    )
    report["role_lookup"] = {}
    for n, earlier, later in (
        (88, warm, np.setdiff1d(hist, warm)),
        (199, hist, np.setdiff1d(train, hist)),
        (266, train, dev),
    ):
        match = b["match"][later]
        actor = frag["actor"][later]
        step = groups[n][np.searchsorted(ids, actor)]
        actual = step_roles(
            a.data, np.unique(b["match"][earlier]), np.unique(match), match, actor
        )
        np.testing.assert_array_equal(step, actual)
        old_step = step.copy()
        changed_players = []
        for mid in np.unique(match):
            i = np.flatnonzero(match == mid)
            keys = old_keys.loc[old_keys.match_id.eq(mid), "player_id"].to_numpy()
            old_step[i] = np.where(np.isin(actor[i], keys), step[i], 7)
            changed_players.extend(
                [
                    [int(mid), int(p)]
                    for p in np.unique(actor[i][old_step[i] != step[i]])
                ]
            )
        changed = old_step != step
        report["role_lookup"][n] = dict(
            steps=int(changed.sum()),
            queries=int(changed.any(1).sum()),
            queries_in_block=len(later),
            match_players=changed_players,
        )
    report["seeds"] = {}
    no_directions = {}
    clean_loss, published_loss = {}, {}
    seq_delta = {"shared": [], "role": []}
    for seed in SEEDS:
        deterministic(seed)
        folder = f"{a.view}_{seed}"
        book = {}
        for n, m, rows in (
            (88, 70, np.setdiff1d(hist, warm)),
            (199, 160, np.setdiff1d(train, hist)),
            (266, 199, dev),
        ):
            setup = json.loads(
                (
                    a.runs / "nmstpp_transfer" / folder / str(n) / "selection.json"
                ).read_text()
            )
            for label, norm in (("fit_norm", norms[m]), ("refit_norm", norms[n])):
                np.testing.assert_allclose(
                    [setup[label][k] for k in ("mean", "scale")],
                    norm,
                    atol=2e-8,
                    rtol=0,
                )
            q, q0, err = participant(
                a, seed, n, folder, rows, b, marker, groups[n][pid[rows]]
            )
            book[f"participant_{n}_max_error"] = err
        book["calibration_67_loss_errors"] = calibration_check(
            a,
            folder,
            np.setdiff1d(train, hist),
            scoring_truth[np.setdiff1d(train, hist)],
        )
        book["mask_all_directions_mean_joint_tv"] = float(
            np.abs(q - q0).sum((1, 2)).mean() / 2
        )
        assert book["mask_all_directions_mean_joint_tv"] > 0
        pred, masked = forecasts(
            a,
            folder,
            dev,
            b,
            native,
            frag,
            ref_roles[pid[dev]],
            step,
            pid[dev],
            (role, person),
            direction,
            q,
            q0,
            *norms[266],
            source=a.runs / "nmstpp_transfer",
        )
        archived, _ = forecasts(
            a,
            folder,
            dev,
            b,
            native,
            frag,
            ref_roles[pid[dev]],
            old_step,
            pid[dev],
            (role, person),
            direction,
            q,
            q,
            *norms[266],
            source=a.runs / "nmstpp_transfer",
        )
        errors = {}
        book["mask_all_directions_mean_event_tv"] = {}
        book["corrected_probabilities"] = {}
        for arm, p in pred.items():
            archive = (
                a.runs / "nmstpp_transfer/directions" / folder / "role.npz"
                if arm == "D"
                else a.runs / "nmstpp_transfer" / folder / f"{arm}_development.npz"
            )
            with np.load(archive) as f:
                for k, ref in (
                    ("match", b["match"][dev]),
                    ("event", b["event"][dev]),
                    ("action", scoring_truth[dev]),
                ):
                    np.testing.assert_array_equal(f[k], ref)
                expected = f["predicted"]
            errors[arm] = float(np.abs(expected - archived[arm]).max())
            np.testing.assert_allclose(
                archived[arm],
                expected,
                atol=2e-6,
                rtol=0,
                err_msg=f"archived forecast {seed}/{arm}",
            )
            np.testing.assert_allclose(
                p[~changed.any(1)], expected[~changed.any(1)], atol=2e-6, rtol=0
            )
            delta = np.abs(archived[arm] - p).max(1)
            book["corrected_probabilities"][arm] = dict(
                rows_changed_above_one_millionth=int((delta > 1.0e-6).sum()),
                max_abs_change=float(delta.max()),
            )
            y = scoring_truth[dev]
            clean_loss.setdefault(arm, []).append(
                -np.log(p[np.arange(len(y)), y].astype(float))
            )
            published_loss.setdefault(arm, []).append(
                -np.log(expected[np.arange(len(y)), y].astype(float))
            )
            book["mask_all_directions_mean_event_tv"][arm] = float(
                np.abs(p - masked[arm]).sum(-1).mean() / 2
            )
            no_directions.setdefault(arm, []).append(
                -np.log(
                    masked[arm][np.arange(len(dev)), scoring_truth[dev]].astype(float)
                )
            )
        book["forecast_max_error"] = errors
        s0, s1 = seq_fragment_check(
            a, folder, dev, b, frag, ref_roles[pid[dev]], old_step, step, q
        )
        pick = (np.arange(len(dev)), scoring_truth[dev])
        for k in seq_delta:
            seq_delta[k].append(
                np.log(s1[k][pick].astype(float)) - np.log(s0[k][pick].astype(float))
            )
        report["seeds"][seed] = book
        print(a.view, seed, errors, flush=True)
    report["development_actions"] = len(dev)
    for name, loss in (
        ("corrected_roles_frozen_weights", clean_loss),
        ("mask_all_historical_directions", no_directions),
    ):
        report[name] = {
            l
            + "_"
            + r: contrast(
                np.array(loss[l]) - np.array(loss[r]), b["match"][dev], SEEDS[0]
            )
            for l, r in (("A", "D"), ("Bgroup", "B"), ("B", "shared"), ("shared", "D"))
        }
    report["published_minus_corrected_loss"] = {
        k: contrast(
            np.array(published_loss[k]) - np.array(clean_loss[k]),
            b["match"][dev],
            SEEDS[0],
        )
        for k in ("shared", "D")
    }
    report["seq2event_published_minus_corrected_loss_frozen_fragments"] = {
        k: contrast(np.array(delta), b["match"][dev], SEEDS[0])
        for k, delta in seq_delta.items()
    }
    if a.refit is not None:
        report["refitted"] = refitted_protocol(
            a,
            b,
            marker,
            native,
            frag,
            ids,
            pid,
            ref_roles,
            role,
            person,
            direction,
            norms[266],
            scoring_truth,
        )
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "players", "runs", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--view", required=True, choices=("main", "lag"))
    parser.add_argument("--device", required=True)
    parser.add_argument("--refit", type=Path)
    parser.add_argument("--strata", type=Path)
    args = parser.parse_args()
    if (args.refit is None) != (args.strata is None):
        parser.error("--refit and --strata must be supplied together")
    main(args)
