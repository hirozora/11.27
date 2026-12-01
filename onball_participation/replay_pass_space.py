"""Frozen both-model replay of personal within-zone pass origins, England matches 200–266."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_pass_signals import (
    PASS,
    PSEUDO,
    VOCAB,
    last_agreed,
    pass_cases,
    spatial_cell,
)
from formal_data import SEEDS
from structured_model import INPUTS, Structured
from train_relations import EPOCHS
from train_spatial import dataset

ARMS = ("baseline", "personal", "direct_role", "direct_personal")


def norm(x):
    return x / x.sum(-1, keepdims=True)


class Profiles:
    def __init__(self, train, group):
        self.group = group
        self.teams = np.unique(train.team)
        role, z, cell, person = (
            group[train.person],
            train.zone.to_numpy(),
            train.cell.to_numpy(),
            train.person.to_numpy(),
        )
        team = np.searchsorted(self.teams, train.team)
        r, t, p = int(max(group)) + 1, len(self.teams), len(group)
        h, s = (
            train.previous_team_cell.to_numpy(),
            train.previous_person_cell.to_numpy(),
        )
        direction = train.direction.to_numpy()

        def frequency(shape, keys, y, prior):
            counts = np.zeros((*shape, 4))
            np.add.at(counts, keys + (y,), 1)
            return norm(counts + PSEUDO * prior)

        def correction(shape, keys, expected):
            obs = np.zeros((*shape, 4))
            exp = np.zeros_like(obs)
            np.add.at(obs, keys + (cell,), 1)
            np.add.at(exp, keys, expected)
            mean = exp / exp.sum(-1, keepdims=True).clip(min=1)
            return np.divide(
                obs + PSEUDO * mean,
                exp + PSEUDO * mean,
                out=np.ones_like(obs),
                where=exp > 0,
            )

        dz = frequency(
            (9,), (z,), direction, norm(np.bincount(direction, minlength=4) + 1)
        )
        drz = frequency((r, 9), (role, z), direction, dz)
        self.direction = frequency(
            (r, 9, 4), (role, z, cell), direction, drz[:, :, None]
        )
        cz = frequency((9,), (z,), cell, 0.25)
        cr = frequency((r, 9), (role, z), cell, cz)
        ch = frequency((r, 9, 5), (role, z, h), cell, cr[:, :, None])
        self.recent = frequency((r, 9, 5, 5), (role, z, h, s), cell, ch[:, :, :, None])
        current = self.recent[role, z, h, s]
        self.club = correction((t, r, 9), (team, role, z), current)
        self.personal = correction(
            (p, 9), (person, z), norm(current * self.club[team, role, z])
        )

    def read(self, team, person, z, h, s):
        t = np.searchsorted(self.teams, team)
        np.testing.assert_array_equal(self.teams[t], team)
        role = self.group[person]
        u = norm(self.recent[role, z, h, s] * self.club[t, role, z])
        up = norm(u * self.personal[person, z])
        direction = self.direction[role, z]
        return (u[..., None] * direction).sum(-2), (up[..., None] * direction).sum(-2)


def case_sets(root):
    equal = root / "equal"
    mids = np.load(equal / "main/matches.npy")[:266]
    frames = {v: pass_cases(equal / v, mids) for v in ("main", "lag")}
    main, lag = frames.values()
    for key in ("game", "event_id", "sec", "team", "zone", "direction", "cell"):
        np.testing.assert_array_equal(main[key], lag[key])
    keep = (main.person > 0) & (lag.person > 0) & (main.zone >= 0)
    np.testing.assert_array_equal(main.person[keep], lag.person[keep])
    return {v: f[keep] for v, f in frames.items()}


def previous_starts(token, rank, actor, roster, history):
    own = (token > 0) & (token <= len(VOCAB["sub_event_name"]))
    cells = spatial_cell(history[:, ::-1, 2:4])
    rank = rank.astype(int)
    team = last_agreed(own, rank, cells)
    persons = np.column_stack(
        [
            last_agreed(own & (actor == p[:, None]) & (p[:, None] > 0), rank, cells)
            for p in roster.T
        ]
    )
    return team, persons


def directions_for_game(profiles, data):
    token, rank, actor, roster, history = (
        data[k] for k in ("token", "rank", "actor", "roster", "history")
    )
    team, person = previous_starts(token, rank, actor, roster, history)
    z = np.arange(9)

    def in_zone(cell):
        return np.where((cell >= 0) & (cell // 4 == z), cell % 4, 4)

    return profiles.read(
        data["team"][:, None, None],
        roster[..., None],
        z,
        in_zone(team[:, None, None]),
        in_zone(person[..., None]),
    )


def forecasts(w, r, role, personal):
    # w already includes the model's probability of observing the event before the half ends.
    w, r = w.double(), r.double()
    base = (w[..., None] * r).sum((1, 2, 3))
    passes = r[..., PASS.tolist()]
    mass = passes.sum(-1, keepdim=True)
    q = passes / mass
    role, personal = (
        torch.as_tensor(a, device=w.device)[:, None] for a in (role, personal)
    )
    named = q[:, :, :-1]
    adjusted = norm(named * (personal / role))
    out = {"baseline": base}
    for key, part in zip(ARMS[1:], (adjusted, role, personal)):
        # The extra actor slot models events outside the visible roster.
        all_slots = torch.cat((part.expand_as(named), q[:, :, -1:]), dim=2)
        pred = base.clone()
        pred[:, PASS.tolist()] = (w[..., None] * mass * all_slots).sum((1, 2, 3))
        torch.testing.assert_close(
            pred[:, PASS.tolist()].sum(1), base[:, PASS.tolist()].sum(1)
        )
        torch.testing.assert_close(pred[:, 1:10], base[:, 1:10])
        out[key] = pred
    return out


@torch.inference_mode()
def run(a, view, seed, profiles):
    a.view, a.seed = view, seed
    g = dataset(a, 199, 266)
    epoch = EPOCHS[view][SEEDS.index(seed)]
    root = a.relations / view / str(seed)
    net = Structured("team_joint", spatial=True, relation="both").to(a.device).eval()
    net.load_state_dict(
        torch.load(
            root / "both" / f"r3_e{epoch}.pt", map_location=a.device, weights_only=True
        )
    )
    predictions = {k: [] for k in ARMS}
    for j, game in enumerate(range(199, 266)):
        with np.load(g.folder / f"{game:03}.npz") as f:
            role, person = directions_for_game(profiles, f)
            if j == 0:
                raw = {
                    k: f[k][:16]
                    for k in (
                        "token",
                        "rank",
                        "actor",
                        "roster",
                        "history",
                        "team",
                        "xy",
                        "slot",
                        "zone",
                        "wait",
                        "action",
                        "target_id",
                    )
                }
                for k in ("xy", "slot", "zone", "wait", "action", "target_id"):
                    raw[k] = raw[k][::-1]
                raw["roster"] = raw["roster"][:, ::-1]
                for p, expected in zip(
                    directions_for_game(profiles, raw), (role, person)
                ):
                    np.testing.assert_array_equal(p[:, ::-1], expected[:16])
        for i in range(0, len(role), 256):
            end = min(i + 256, len(role))
            d = g.batch(slice(g.offsets[j] + i, g.offsets[j] + end))
            fields = {k: d[k] for k in (*INPUTS, "offset")}
            lp, (_, w, r, _, _) = net(fields)
            out = forecasts(w, r, role[i:end], person[i:end])
            torch.testing.assert_close(
                out["baseline"], lp.exp().double(), atol=2e-6, rtol=0
            )
            if i == j == 0:
                same = forecasts(w, r, role[i:end], role[i:end])
                torch.testing.assert_close(same["personal"], same["baseline"])
                for k in ("wait", "slot", "label_slot", "zone", "action", "target_id"):
                    d[k] = d[k].flip((0,))
                repeated, _ = net({k: d[k] for k in (*INPUTS, "offset")})
                torch.testing.assert_close(repeated, lp)
            for k, p in out.items():
                predictions[k].append(p.cpu().numpy())
    result = {k: np.concatenate(v) for k, v in predictions.items()}
    keys = {k: g.data[k] for k in ("action", "team", "period", "sec", "target_id")}
    valid = keys["action"] >= 0
    assert len(valid) == 72631 and valid.sum() == 72232
    with np.load(root / "internal.npz") as f:
        np.testing.assert_array_equal(f["match"], g.match[valid])
        for k, v in keys.items():
            np.testing.assert_array_equal(f[k], v[valid])
        np.testing.assert_allclose(
            result["baseline"][valid], np.exp(f["both"]), atol=2e-6, rtol=0
        )
    np.savez(a.out / f"{view}_{seed}.npz", match=g.match, **keys, **result)
    print(view, seed, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("formal", "events", "relations", "audit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    audit = json.loads(a.audit.read_text())
    checks = {}
    for view, cases in case_sets(a.formal).items():
        train, test = cases[cases.game < 199], cases[cases.game >= 199]
        assert (len(train), len(test)) == (96941, 31695)
        with np.load(a.formal / "equal" / view / "bank199.npz") as bank:
            profiles = Profiles(train, bank["group"])
        role, person = profiles.read(
            *(
                test[k].to_numpy()
                for k in (
                    "team",
                    "person",
                    "zone",
                    "previous_team_cell",
                    "previous_person_cell",
                )
            )
        )
        ix = np.arange(len(test)), test.direction.to_numpy()
        gain = np.log(person[ix] / role[ix]).mean()
        np.testing.assert_allclose(
            gain,
            audit[view]["199_266"]["space"]["direction_change"]["club_role->person"][
                "gain"
            ],
            atol=1e-12,
        )
        checks[view] = gain
        for seed in SEEDS:
            run(a, view, seed, profiles)
    (a.out / "audit.json").write_text(json.dumps(checks, indent=2))
