"""Apply locked development choices and existing 266-match weights to the last 57 games once."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from build import RELEASE, GROUPS
from build_actions import onpitch_intervals
from build_model_data import event_stream, substitutions
from build_encoder_pilot import label_stream
from build_formal import materialize
from formal_data import Games, HISTORY, SEEDS
from formal_model import Upstream, EventForecast, OUR_ARMS
from formal_baselines import ExternalForecast
from formal_train import keys_for, predict
from score_formal import ARMS, TRACKS, VIEWS
from train import deterministic


def prepare(a):
    # Development eligibility is checked by the caller before any league data are opened here.
    manifest = pd.DataFrame(json.loads(a.manifest.read_text())).sort_values(
        ["kickoff", "match_id"]
    )
    assert len(manifest) == 57 and manifest.match_id.is_unique
    train = pd.read_parquet(a.data / "model/matches.parquet")
    assert manifest.kickoff.min() // 86400 > train.date.max()
    mids = manifest.match_id.tolist()
    cfg = json.loads(a.config.read_text())
    raw = RELEASE / cfg["raw_dir"]
    matches = [
        m
        for m in json.loads((raw / "matches/matches_England.json").read_text())
        if m["wyId"] in mids
    ]
    home = {
        m["wyId"]: next(
            int(k) for k, v in m["teamsData"].items() if v["side"] == "home"
        )
        for m in matches
    }
    roles = {
        p["wyId"]: p["role"]["code2"]
        for p in json.loads((raw / "entities/players.json").read_text())
    }
    records = defaultdict(list)
    event_path = raw / "events/events_England.json"
    for e in json.loads(event_path.read_text()):
        if e["matchId"] in home:
            records[e["matchId"]].append(e)
    fixes = {c["event_id"] for c in cfg["card_overrides"] if c["match_id"] in mids}
    roster = pd.DataFrame(
        [
            r
            for m in matches
            for r in onpitch_intervals(m, roles, records[m["wyId"]], fixes)[0]
        ]
    )
    del records
    stream = label_stream(event_stream({}, cfg, set(mids)), event_path, mids)
    subs = substitutions(cfg, set(mids))
    for track in TRACKS:
        for view in VIEWS:
            old = a.root / track / view
            dest = a.root / "sealed" / track / view
            dest.mkdir(parents=True, exist_ok=False)
            with np.load(old / "bank266.npz") as f:
                original = f["ids"]
                ids = np.unique(np.r_[original, stream.player_id, roster.player_id])
                known = np.isin(ids, original)
                ix = np.searchsorted(original, ids).clip(max=len(original) - 1)
                groups = f["group"][ix]
                groups[~known] = len(GROUPS)
                groups[
                    (~known) & np.isin(ids, [p for p, v in roles.items() if v == "GK"])
                ] = GROUPS.index("GK")
                # Unseen players receive the matching role prior with zero personal deviation.
                role_parent = np.array(
                    [np.flatnonzero(f["group"] == r)[0] for r in range(8)]
                )
                ix[~known] = role_parent[groups[~known]]
                profile = f["profile"][ix]
                role_profile = f["role_profile"][ix]
                profile[~known] = role_profile[~known]
                np.savez(
                    dest / "bank266.npz",
                    ids=ids,
                    profile=profile,
                    role_profile=role_profile,
                    group=groups,
                    action_names=f["action_names"],
                )
            direction = np.load(old / "direction266.npy")[ix]
            role_direction = np.load(old / "role_direction266.npy")[ix]
            direction[~known] = role_direction[~known]
            np.save(dest / "direction266.npy", direction)
            np.save(dest / "role_direction266.npy", role_direction)
            materialize(track, view, dest, mids, stream, roster, subs, ids, home, 323)


@torch.no_grad()
def infer(a, metric):
    for track in TRACKS:
        for view in VIEWS:
            data = a.root / "sealed" / track / view
            run = a.root / "runs" / track / view
            for seed in SEEDS:
                deterministic(seed)
                upstream = Upstream().to(a.device)
                upstream.load_state_dict(
                    torch.load(
                        run / f"upstream_{seed}" / "upstream266.pt",
                        map_location=a.device,
                    )
                )
                upstream.eval()
                weights = data / f"upstream_{seed}"
                weights.mkdir()
                for game in range(323, 380):
                    g = Games(data, game, game + 1, HISTORY).prepare([266], a.device)
                    pi, joint = [], []
                    for j in range(0, len(g.match), 256):
                        d = g.batch(slice(j, j + 256))
                        p, q = upstream.probabilities(upstream(d), d)
                        pi.append(p.cpu().numpy())
                        joint.append(q.cpu().numpy())
                    np.savez(
                        weights / f"{game:03}.npz",
                        pi=np.concatenate(pi),
                        joint=np.concatenate(joint),
                        target_id=g.data["target_id"],
                        sec=g.data["sec"],
                    )
                for arm in ARMS:
                    folder = run / f"{arm}_{seed}"
                    r = json.loads((folder / "selection.json").read_text())[metric]
                    g = Games(
                        data,
                        323,
                        380,
                        keys_for(arm),
                        weights if arm in OUR_ARMS or arm.endswith("_person") else None,
                    ).prepare([266], a.device)
                    net = (
                        EventForecast(arm)
                        if arm in OUR_ARMS
                        else ExternalForecast(arm, track)
                    ).to(a.device)
                    net.load_state_dict(
                        torch.load(
                            folder / f"fit_{r['recipe']}_{r['epoch']}.pt",
                            map_location=a.device,
                        )
                    )
                    rows, lp = predict(net, g, r["temperature"])
                    np.savez(
                        folder / f"test_{metric}.npz",
                        logp=lp,
                        match=g.match[rows],
                        **{
                            k: g.data[k][rows]
                            for k in (
                                "action",
                                "target_id",
                                "sec",
                                "team",
                                "period",
                                "slot",
                                "zone",
                                "wait",
                            )
                        },
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "manifest", "config", "data"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    decision = json.loads((a.root / "development.json").read_text())
    if not decision["unlock_test"]:
        raise SystemExit("Development gate closed")
    prepare(a)
    infer(a, decision["metric"])
