"""Replay real truncated internal histories and exercise the masked likelihood."""
import argparse
from pathlib import Path
import numpy as np
import torch

from build import ON_BALL
from build_direction import history
from build_encoder_pilot import prefix, read_stream, targets
from formal_data import Games
from structured_model import ARMS, Structured, losses, clock_terms
from structured_train import KEYS, audit
from train import deterministic


def check(formal, events, device, view="main"):
    lag = view == "lag"
    deterministic(20260715)
    folder = formal / "equal" / view
    data = events.parent.parent
    raw = data.parent.parent / "raw/events/events_England.json"
    mids = np.load(folder / "matches.npy")
    picks = [88, 198, 199, 265, 266, 322]
    stream, roster, subs = read_stream(data, raw, mids[picks].tolist())
    stream["direction"] = stream.label13.map({0: 1, 10: 2, 11: 3, 12: 4}).fillna(0).astype("uint8")
    ids = np.load(folder / "bank88.npz")["ids"]
    count = 0
    for j in picks:
        mid = mids[j]
        game = stream.loc[stream.match_id == mid]
        g = Games(folder, j, j + 1, KEYS).prepare([max(k for k in (88,199,266) if k <= j)], "cpu")
        for team in sorted(game.team_id.unique()):
            own = game.team_id == team
            for period, qs in targets(game, team).groupby("period"):
                for pos in (0, len(qs)//2, len(qs)-1):
                    q = qs.iloc[[pos]]
                    t = q.sec.iloc[0]
                    delivered = (game.sec < t-2) | ((not lag) & own & (game.event_name.isin(ON_BALL) | game.sub_event_name.eq("Ground attacking duel")) & (game.sec < t))
                    before = game.loc[(game.period < period) | ((game.period == period) & delivered)].reset_index(drop=True)
                    r = roster.loc[(roster.match_id == mid) & (roster.team_id == team)]
                    s = subs.loc[(subs.match_id == mid) & (subs.team_id == team)]
                    x = prefix(before, q, r, s, lag, ids)
                    dr, _ = history(before.loc[before.period == period].reset_index(drop=True), team, q.period.to_numpy(), q.sec.to_numpy(), ids[x["roster"]], lag)
                    x["strict"] = dr["strict"]
                    row, = np.flatnonzero((g.data["team"] == team) & (g.data["period"] == period) & (g.data["sec"] == t))
                    for key in KEYS:
                        np.testing.assert_array_equal(x[key][0], g.data[key][row])
                    count += 1
    d = g.batch(slice(0, 8))
    d["rate"] = torch.full((8, 6), .1)
    d["label_slot"] = torch.tensor([0, 11, -1, 1, -1, 2, 3, 4])
    d["wait"] = torch.tensor([.1, 2., 5., 10., 20., 60., 70., .01])
    d["horizon"] = d["wait"] + 1
    d["horizon"][-1] = d["wait"][-1]
    d["observed"] = torch.tensor([True]*7+[False])
    d["action"][-2:] = -1
    d["zone"][-3:] = -1
    d = {key: value.to(device) for key, value in d.items()}
    _, before, after, _ = clock_terms(d["rate"], d["horizon"])
    torch.testing.assert_close(before + after, torch.ones_like(before))
    main = Structured("team_joint").to(device)
    control = Structured("team_joint", personal_profile=False).to(device)
    control.load_state_dict(main.state_dict())
    with torch.no_grad():
        without = control(d)[0]
        torch.testing.assert_close(main(dict(d, profile=d["role_profile"]))[0], without)
        torch.testing.assert_close(control(dict(d, profile=d["profile"] + 1))[0], without)
    for arm in ARMS:
        net = Structured(arm).to(device)
        audit(net, d)
        lp, parts = net(d)
        loss = losses(lp, parts, d)[0]
        mass, _, conditional, survival, _ = parts
        # Independent single-query likelihood with one event field at a time marginalized.
        reference = []
        for row in range(len(lp)):
            k = int(np.searchsorted([2, 5, 10, 20, 60],d["wait"][row].item(),side="right"))
            person, zone, action = (int(d[key][row]) for key in ("label_slot","zone","action"))
            if d["observed"][row]:
                fields = mass[row,k,:,:,None] * conditional[row,k]
                ids = [slice(None) if v < 0 else v for v in (person, zone, action)]
                width = [2,3,5,10,40,np.inf][k]
                offset = d["wait"][row].item() - [0,2,5,10,20,60][k]
                density = .1 * np.exp(-.1*offset) / (-np.expm1(-.1*width))
                logprob = fields[tuple(ids)].sum().clamp_min(1e-30).log() + np.log(density)
            else:
                logprob = survival[row].log()
            reference.append(-.25 * logprob - (.75 * lp[row,action] if action>=0 else 0))
        torch.testing.assert_close(loss, torch.stack(reference).mean())
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    print(count, "truncated queries passed; four models passed probability, ordering and gradient checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("formal","events"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--view", choices=("main","lag"), default="main")
    a = p.parse_args()
    check(a.formal, a.events, a.device, a.view)
