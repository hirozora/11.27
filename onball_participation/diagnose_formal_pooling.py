"""Replay the locked development checkpoints and separate branch scores from participation pooling."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build import ACTION13_NAMES
from formal_baselines import ExternalForecast, PASS
from formal_data import Games, SEEDS, TARGETS
from formal_model import EventForecast
from formal_train import keys_for
from score_formal import TRACKS, VIEWS
from train import deterministic

FOCUS = ("cross", "take_on", "clearance")
LATERAL = ACTION13_NAMES.index("simple_pass_lateral")
ARMS = ("player", "seq_person")
RULE = {"player": "score", "seq_person": "probability"}
READOUTS = ("score", "mix_zones", "mix_actors", "probability")
STAGES = ("actor_zone", "actor", "zone", "full")
START, END = 266, 323
N_MATCHES = END - START


def pool(branch, q, pi, axes, rule):
    """Within a time bin pool the unobserved axes; then mix time conditional on retained axes."""
    values = branch.softmax(-1) if rule == "probability" else branch
    if axes:
        mass = q.sum(axes)
        values = (q[..., None] * values).sum(axes) / mass[..., None].clamp_min(1e-30)
    else:
        mass = q
    if rule == "score":
        values = values.softmax(-1)
    time_mass = pi.reshape(*pi.shape, *([1] * (mass.ndim - 2))) * mass
    return (time_mass[..., None] * values).sum(1) / time_mass.sum(1)[
        ..., None
    ].clamp_min(1e-30)


def mixed_axis_pool(branch, q, pi, outer):
    """Average scores within each outer group and mix probabilities across groups."""
    inner = 2 if outer == "mix_zones" else 3
    mass = q.sum(inner)
    scores = (q[..., None] * branch).sum(inner) / mass[..., None].clamp_min(1e-30)
    return ((pi[:, :, None] * mass)[..., None] * scores.softmax(-1)).sum((1, 2))


def calibrated_log(p, temperature):
    return (p.clamp_min(1e-30).log() / temperature).log_softmax(-1)


def archive(folder, metric, g, rows):
    with np.load(folder / f"dev_{metric}.npz") as f:
        np.testing.assert_array_equal(f["match"], g.match[rows])
        for field in ("team", "period", "sec", "target_id", "action", "slot", "zone"):
            np.testing.assert_array_equal(f[field], g.data[field][rows])
        return f["logp"]


def grouped_sum(game, values):
    return np.bincount(game, weights=values, minlength=N_MATCHES)


def event_totals(lp, truth, game, temperature):
    pred = lp.argmax(1)
    cm = np.bincount(game * 169 + truth * 13 + pred, minlength=N_MATCHES * 169)
    lp = lp.astype(float)
    loss = -lp[np.arange(len(lp)), truth]
    simple = np.isin(truth, PASS)
    coarse_loss = np.where(
        simple, -np.logaddexp.reduce(lp[:, list(PASS)], axis=1), loss
    )
    raw_loss = temperature * loss + np.logaddexp.reduce(temperature * lp, axis=1)
    return np.column_stack(
        [grouped_sum(game, x) for x in (loss, coarse_loss, raw_loss)]
        + [cm.reshape(N_MATCHES, 169)]
    )


def class_totals(stages, actor_signals, truth, game, event):
    use = truth == event
    game = game[use]
    fields = {"count": np.ones(len(game))}
    wins = {}
    for stage, logp in stages.items():
        lp = logp[use]
        pred = lp.argmax(1)
        margin = lp[:, event] - lp[:, LATERAL]
        wins[stage] = margin > 0
        fields.update(
            {
                f"{stage}_beats_lateral": wins[stage],
                f"{stage}_recall": pred == event,
                f"{stage}_lateral_top1": pred == LATERAL,
                f"{stage}_target_probability": np.exp(lp[:, event]),
                f"{stage}_lateral_probability": np.exp(lp[:, LATERAL]),
                f"{stage}_log_odds": margin,
            }
        )
    for start, end in (
        ("actor_zone", "actor"),
        ("actor", "full"),
        ("actor_zone", "zone"),
        ("zone", "full"),
        ("actor_zone", "full"),
    ):
        fields[f"{start}_to_{end}_lost"] = wins[start] & ~wins[end]
        fields[f"{start}_to_{end}_gained"] = ~wins[start] & wins[end]
    fields["full_behind"] = ~wins["full"]
    fields["full_lateral_previously_ahead"] = (
        fields["full_lateral_top1"] & wins["actor_zone"]
    )
    for key, values in actor_signals.items():
        fields[key] = values[use]
    return {key: grouped_sum(game, values) for key, values in fields.items()}


@torch.inference_mode()
def replay(g, track, run, seed, arm, metric):
    folder = run / f"{arm}_{seed}"
    sel = json.loads((folder / "selection.json").read_text())[metric]
    net = EventForecast(arm) if arm == "player" else ExternalForecast(arm, track)
    net.to(g.device)
    net.load_state_dict(
        torch.load(
            folder / f"fit_{sel['recipe']}_{sel['epoch']}.pt",
            weights_only=True,
            map_location=g.device,
        )
    )
    net.eval()
    rows = np.flatnonzero(g.data["action"] >= 0)
    truth = g.data["action"][rows]
    game = g.match[rows] - START
    ref = archive(folder, metric, g, rows)
    eligible = (
        (g.data["slot"][rows] >= 0)
        & (g.data["zone"][rows] >= 0)
        & np.isin(truth, [ACTION13_NAMES.index(e) for e in FOCUS])
    )
    actual = RULE[arm]
    all_lp = {rule: [] for rule in READOUTS}
    stages = {key: [] for key in STAGES}
    signals = {
        key: []
        for key in (
            "actor_mass_ahead",
            "any_actor_ahead",
            "true_actor_mass",
            "true_zone_mass",
            "true_zone_mass_given_actor",
        )
    }
    max_error = 0.0
    for j in range(0, len(rows), 256):
        ix = rows[j : j + 256]
        d = g.batch(ix)
        inputs = {k: v for k, v in d.items() if k not in (*TARGETS, "xy")}
        official, extra = net(inputs)
        q, pi = inputs["joint"], inputs["pi"]
        branch = extra if arm == "player" else extra["branch"][:, None]
        temp = sel["temperature"]
        for rule in all_lp:
            if rule in ("mix_zones", "mix_actors"):
                p = mixed_axis_pool(branch, q, pi, rule)
            else:
                p = pool(branch, q, pi, (2, 3), rule)
            torch.testing.assert_close(
                p.sum(-1), torch.ones_like(pi[:, 0]), rtol=0, atol=2e-6
            )
            lp = calibrated_log(p, temp)
            if rule == actual:
                archived = torch.as_tensor(ref[j : j + len(ix)], device=g.device)
                torch.testing.assert_close(
                    (official / temp).log_softmax(-1), archived, atol=1e-5, rtol=0
                )
                torch.testing.assert_close(lp, archived, atol=1e-5, rtol=0)
                assert torch.equal(lp.argmax(1), archived.argmax(1))
                max_error = max(max_error, (lp - archived).abs().max().item())
            all_lp[rule].append(lp.cpu().numpy())
        pos = np.flatnonzero(eligible[j : j + len(ix)])
        if not len(pos):
            continue
        branch, q, pi = branch[pos], q[pos], pi[pos]
        b = torch.arange(len(pos), device=g.device)
        i, z, y = d["slot"][pos], d["zone"][pos], d["action"][pos]
        actor_zone_mass = (pi[:, :, None, None] * q).sum(1)
        actor_mass = actor_zone_mass.sum(-1)
        assert (actor_zone_mass[b, i, z] > 0).all()
        by_actor = pool(branch, q, pi, (3,), actual)
        actor_lp = calibrated_log(by_actor, temp)
        ahead = (actor_lp[b, :, y] > actor_lp[:, :, LATERAL]) & (actor_mass > 0)
        signals["actor_mass_ahead"].append((actor_mass * ahead).sum(1).cpu().numpy())
        signals["any_actor_ahead"].append(ahead.any(1).cpu().numpy())
        signals["true_actor_mass"].append(actor_mass[b, i].cpu().numpy())
        signals["true_zone_mass"].append(actor_zone_mass.sum(1)[b, z].cpu().numpy())
        signals["true_zone_mass_given_actor"].append(
            (actor_zone_mass[b, i, z] / actor_mass[b, i]).cpu().numpy()
        )
        by_zone = pool(branch, q, pi, (2,), actual)
        by_actor_zone = pool(branch, q, pi, (), actual)
        stages["actor_zone"].append(
            calibrated_log(by_actor_zone[b, i, z], temp).cpu().numpy()
        )
        stages["actor"].append(actor_lp[b, i].cpu().numpy())
        stages["zone"].append(calibrated_log(by_zone[b, z], temp).cpu().numpy())
        stages["full"].append(all_lp[actual][-1][pos])
    stages = {k: np.concatenate(v) for k, v in stages.items()}
    signals = {k: np.concatenate(v) for k, v in signals.items()}
    case = {
        e: class_totals(
            stages, signals, truth[eligible], game[eligible], ACTION13_NAMES.index(e)
        )
        for e in FOCUS
    }
    total = {
        rule: event_totals(np.concatenate(lp), truth, game, sel["temperature"])
        for rule, lp in all_lp.items()
    }
    return total, case, max_error


def event_rates(tables, weights):
    # Recompute the pooled confusion matrix for each match resample and seed.
    tables = weights @ tables
    loss, coarse, raw = tables[:, :3].T
    cm = tables[:, 3:].reshape(-1, 13, 13)
    tp = cm.diagonal(axis1=1, axis2=2)
    n = cm.sum((1, 2))
    precision = tp / cm.sum(1).clip(min=1)
    recall = tp / cm.sum(2).clip(min=1)
    f1 = 2 * tp / (cm.sum(1) + cm.sum(2)).clip(min=1)
    n_pass = cm[:, list(PASS)].sum((1, 2))
    rates = {
        "nll": loss / n,
        "uncalibrated_nll": raw / n,
        "coarse_nll": coarse / n,
        "pass_direction_nll": (loss - coarse) / n_pass,
        "top1": tp.sum(1) / n,
        "macro_f1": f1.mean(1),
        "lateral_prediction_rate": cm[:, :, LATERAL].sum(1) / n,
    }
    for e in FOCUS:
        j = ACTION13_NAMES.index(e)
        rates.update(
            {
                f"{e}_precision": precision[:, j],
                f"{e}_recall": recall[:, j],
                f"{e}_f1": f1[:, j],
            }
        )
    return rates


def estimate(samples):
    return dict(
        value=float(samples[0]),
        paired95=np.quantile(samples[1:], [0.025, 0.975]).tolist(),
    )


def seed_average(replicates):
    return {k: np.mean([r[k] for r in replicates], axis=0) for k in replicates[0]}


def case_rates(totals, weights):
    keys = list(totals)
    counts = weights @ np.column_stack([totals[key] for key in keys])
    by = dict(zip(keys, counts.T))
    rates = {k: v / by["count"] for k, v in by.items() if k != "count"}
    rates["share_pair_losses_previously_ahead"] = (
        by["actor_zone_to_full_lost"] / by["full_behind"]
    )
    rates["share_lateral_top1_previously_ahead"] = (
        by["full_lateral_previously_ahead"] / by["full_lateral_top1"]
    )
    return rates


def describe_setting(root, track, view, metric, w, device):
    run = root / "runs" / track / view
    pooled = {(arm, rule): [] for arm in ARMS for rule in READOUTS}
    cases = {(arm, e): [] for arm in ARMS for e in FOCUS}
    replay_errors = {}
    support = {}
    for seed in SEEDS:
        deterministic(seed)
        g = Games(
            root / track / view,
            START,
            END,
            keys_for("seq_person"),
            run / f"upstream_{seed}",
        ).prepare([266], device)
        for arm in ARMS:
            total, case, err = replay(g, track, run, seed, arm, metric)
            replay_errors[f"{arm}_{seed}"] = err
            for rule, t in total.items():
                pooled[arm, rule].append(event_rates(t, w))
            for e, t in case.items():
                y = g.data["action"] == ACTION13_NAMES.index(e)
                known = y & (g.data["slot"] >= 0) & (g.data["zone"] >= 0)
                assert t["count"].sum() == known.sum()
                zones = g.data["zone"][y]
                support[e] = dict(
                    all_queries=int(y.sum()),
                    comparable=int(known.sum()),
                    zone_counts=np.bincount(zones[zones >= 0], minlength=9).tolist(),
                    unique_targets=int(len(np.unique(g.data["target_id"][known]))),
                )
                cases[arm, e].append(case_rates(t, w))
        del g
        print(track, view, seed, "replayed", flush=True)
    pooled = {k: seed_average(v) for k, v in pooled.items()}
    cases = {k: seed_average(v) for k, v in cases.items()}
    summary = dict(
        support=support,
        max_abs_logp_error=replay_errors,
        pooling={},
        stages={},
        changes_from_native={},
        seq_minus_player={},
    )
    for arm in ARMS:
        summary["pooling"][arm] = {
            rule: {k: estimate(v) for k, v in pooled[arm, rule].items()}
            for rule in READOUTS
        }
        summary["changes_from_native"][arm] = {
            rule: {
                k: estimate(pooled[arm, rule][k] - v)
                for k, v in pooled[arm, RULE[arm]].items()
            }
            for rule in READOUTS
            if rule != RULE[arm]
        }
        summary["stages"][arm] = {
            e: {k: estimate(v) for k, v in cases[arm, e].items()} for e in FOCUS
        }
    for e in FOCUS:
        summary["seq_minus_player"][e] = {
            k: estimate(cases["seq_person", e][k] - v)
            for k, v in cases["player", e].items()
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    official = json.loads((a.root / "development.json").read_text())
    metric = official["metric"]
    rng = np.random.default_rng(20260715)
    w = rng.multinomial(N_MATCHES, np.ones(N_MATCHES) / N_MATCHES, size=10000).astype(
        float
    )
    w = np.vstack([np.ones(N_MATCHES), w])
    result = dict(checkpoint_rule=metric, seeds=SEEDS, settings={})
    for track in TRACKS:
        for view in VIEWS:
            key = f"{track}_{view}"
            result["settings"][key] = s = describe_setting(
                a.root, track, view, metric, w, a.device
            )
            for arm in ARMS:
                reference = official["results"][metric]["scores"][key][arm]
                for field, source in (
                    ("nll", "nll"),
                    ("top1", "top1"),
                    ("macro_f1", "macro"),
                ):
                    actual = s["pooling"][arm][RULE[arm]][field]["value"]
                    assert abs(actual - reference[source]) < 1e-6, (
                        arm,
                        field,
                        actual,
                        reference[source],
                    )
    with a.out.open("w") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
