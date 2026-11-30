"""Pre-score checks on prepared, non-sealed histories and real forward inputs."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from build import ON_BALL
from build_direction import history, visible_window
from build_encoder_pilot import read_stream, prefix, targets
from build_formal import summaries
from build_lem_transfer import encode
from build_seq2event import native_window as seq_window
from build_nmstpp import native_window as nm_window
from formal_data import Games
from formal_model import OUR_ARMS, Upstream, EventForecast, uniform_in_role
from formal_baselines import EXTERNAL, ExternalForecast
from formal_train import keys_for
from train import deterministic


def audit(a):
    deterministic(20260715)
    dest = a.root / "native/main"
    mids = np.load(dest / "matches.npy").tolist()
    with np.load(dest / "bank88.npz") as b:
        ids = b["ids"]
    sample = [0, 87, 88, 198, 199, 265, 266, 322]
    selected = [mids[j] for j in sample]
    stream, roster, subs = read_stream(
        a.data, a.raw / "events/events_England.json", selected
    )
    stream["direction"] = (
        stream.label13.map({0: 1, 10: 2, 11: 3, 12: 4}).fillna(0).astype("uint8")
    )
    home = {
        m["wyId"]: next(
            int(k) for k, t in m["teamsData"].items() if t["side"] == "home"
        )
        for m in json.loads((a.raw / "matches/matches_England.json").read_text())
        if m["wyId"] in selected
    }
    n = 0
    for j, mid in zip(sample, selected):
        game = stream.loc[stream.match_id == mid].reset_index(drop=True)
        for team in sorted(game.team_id.unique()):
            r = roster.loc[(roster.match_id == mid) & (roster.team_id == team)]
            s = subs.loc[(subs.match_id == mid) & (subs.team_id == team)]
            queries = targets(game, team)
            for period, h in queries.groupby("period"):
                for k in [0, len(h) // 2, len(h) - 1]:
                    q = h.iloc[[k]].reset_index(drop=True)
                    t = q.sec.iloc[0]
                    for v in ("main", "lag"):
                        lag = v == "lag"
                        near = (game.team_id == team) & (
                            game.event_name.isin(ON_BALL)
                            | game.sub_event_name.eq("Ground attacking duel")
                        )
                        delivered = (game.sec < t - 2) | (
                            (not lag) & near & (game.sec < t)
                        )
                        before = game.loc[
                            (game.period < period)
                            | ((game.period == period) & delivered)
                        ].reset_index(drop=True)
                        past = before.loc[before.period == period].reset_index(
                            drop=True
                        )
                        x = prefix(before, q, r, s, lag, ids)
                        w, _, _ = visible_window(
                            past, team, q.period.to_numpy(), q.sec.to_numpy(), lag
                        )
                        candidate = ids[x["roster"]]
                        dr, _ = history(
                            past,
                            team,
                            q.period.to_numpy(),
                            q.sec.to_numpy(),
                            candidate,
                            lag,
                        )
                        tab, state, _ = encode(past, q, team, home[mid], lag)
                        q["embargo"] = 2 * lag
                        for track in ("native", "equal"):
                            with np.load(a.root / track / v / f"{j:03}.npz") as f:
                                hit = np.flatnonzero(
                                    (f["team"] == team)
                                    & (f["sec"] == t)
                                    & (f["period"] == period)
                                )
                                assert len(hit) == 1
                                for field, want in {
                                    **x,
                                    "strict": dr["strict"],
                                    "marker": dr["marker"],
                                    "state": state,
                                    "history": tab,
                                    "hist": summaries(
                                        past, q, team, candidate, w, track == "equal"
                                    ),
                                }.items():
                                    np.testing.assert_array_equal(f[field][hit], want)
                                for name, native in [
                                    ("seq", seq_window),
                                    ("nm", nm_window),
                                ]:
                                    (rec,) = native(
                                        past,
                                        q,
                                        team,
                                        lag,
                                        w if track == "equal" else None,
                                    )
                                    items = rec[1]
                                    mask = f[name + "_valid"][hit[0]]
                                    assert mask.sum() == len(items)
                                    if items:
                                        np.testing.assert_array_equal(
                                            f[name + "_cat"][hit[0], mask],
                                            [i[1] for i in items],
                                        )
                                        np.testing.assert_allclose(
                                            f[name + "_cont"][hit[0], mask],
                                            [i[-1] for i in items],
                                            rtol=1e-6,
                                        )
                                    if name == "nm":
                                        np.testing.assert_allclose(
                                            f["nm_query"][hit[0]], rec[2], rtol=1e-6
                                        )
                            n += 1
    keys = set(sum((keys_for(arm) for arm in (*OUR_ARMS, *EXTERNAL)), []))
    g = Games(dest, 88, 89, keys).prepare([88], a.device)
    d = g.batch(slice(0, 29))
    with torch.no_grad():
        net = Upstream().to(a.device).eval()
        d["pi"], d["joint"] = net.probabilities(net(d), d)
        assert not d["strict"][:, -1].any()
        torch.testing.assert_close(d["joint"].sum((2, 3)), torch.ones_like(d["pi"]))
        mask = d["roster"] > 0
        q = uniform_in_role(d["joint"], d["group"], mask)
        for role in range(8):
            r = (d["group"] == role)[:, None, :, None]
            torch.testing.assert_close((q * r).sum(2), (d["joint"] * r).sum(2))
        # The forecast call must still work when all future outcomes are physically absent.
        hidden = {
            k: v
            for k, v in d.items()
            if k
            not in (
                "slot",
                "zone",
                "action",
                "target_id",
                "wait",
                "observed",
                "tied",
                "xy",
                "zone20",
            )
        }
        for arm in (*OUR_ARMS, *EXTERNAL):
            model = (
                (
                    EventForecast(arm)
                    if arm in OUR_ARMS
                    else ExternalForecast(arm, "native")
                )
                .to(a.device)
                .eval()
            )
            lp, _ = model(d)
            other, _ = model(hidden)
            torch.testing.assert_close(lp, other, rtol=0, atol=0)
            torch.testing.assert_close(lp.exp().sum(1), torch.ones_like(lp[:, 0]))
    report = dict(
        matches=selected, truncated_replays=n, forward_arms=[*OUR_ARMS, *EXTERNAL]
    )
    (a.root / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "raw"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", required=True)
    audit(p.parse_args())
