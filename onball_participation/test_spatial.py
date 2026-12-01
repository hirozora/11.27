"""Check internal prefixes against raw delivered events and the two spatial arms."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build import ON_BALL, VOCAB
from build_direction import history as directions
from build_lem_transfer import encode
from formal_data import Games
from structured_model import INPUTS, Structured
from structured_train import KEYS
from train_spatial import offsets


def check(formal, events, development=False):
    width = len(VOCAB["sub_event_name"])
    # Archive order newest first. Own (0,100), opponent (0,100), unknown, pad.
    h = np.full((1, 4, 6), -1, np.int16)
    h[0, :3, :4] = [[1, 0, 0, 100], [0, 0, 0, 100], [1, 0, -1, -1]]
    delta = offsets(h, np.ones((1, 1)), [[0, 1, 1+width, 1]], [[9, 9, 6, 2]])
    np.testing.assert_array_equal(delta, [[[0, 0], [0, 0], [.5, -.5], [-.5, .5]]])
    picks = [88, 198, 199, 265]
    if development:
        picks.extend([266, 322])
    count = 0
    ties = 0
    for view in ("main", "lag"):
        folder = formal / "equal" / view
        mids = np.load(folder / "matches.npy")
        stream = pd.read_parquet(events, filters=[("match_id", "in", mids[picks].tolist())])
        for j in picks:
            game = stream.loc[stream.match_id == mids[j]].sort_values(["period", "sec", "seq"])
            g = Games(folder, j, j+1, KEYS).prepare([max(k for k in (88, 199, 266) if k <= j)], "cpu")
            with np.load(folder / f"{j:03}.npz") as f:
                full = offsets(f["history"], f["state"], f["token"], f["area"])
                state = f["state"]
            for (team, period), rows in pd.DataFrame({k:g.data[k] for k in ("team", "period")}).groupby(["team", "period"]).indices.items():
                half = game.loc[game.period == period]
                other, = set(game.team_id) - {team}
                own_ball = (half.team_id == team) & (half.event_name.isin(ON_BALL) | half.sub_event_name.eq("Ground attacking duel"))
                for row in rows[[0, len(rows)//2, -1]]:
                    sec = g.data["sec"][row]
                    q = pd.DataFrame(dict(period=[period], sec=[sec]))
                    allowed = (half.sec < sec-2) | ((view == "main") & own_ball & (half.sec < sec))
                    altered = half.copy()
                    altered.loc[~allowed, ["x", "y"]] = [0, 100]
                    home = team if state[row, 0] else other
                    for raw in (half.loc[allowed], altered):
                        tab, st, source = encode(raw, q, team, home, view == "lag")
                        delta = offsets(tab, st, g.data["token"][[row]], g.data["area"][[row]])
                        np.testing.assert_array_equal(delta[0], full[row])
                        assert set(source.ravel()) - {-1} <= set(half.loc[allowed, "event_id"])
                    visible = half.loc[allowed].copy()
                    ties += int(visible.tail(32).sec.duplicated().any())
                    if len(visible):
                        visible["direction"] = 0
                        visible.loc[visible.sec == visible.sec.max(), "direction"] = 3
                        field, _ = directions(visible, team, np.array([period]), np.array([sec]), np.zeros((1,11)), view=="lag")
                        assert not field["strict"].any()
                    count += 1
            d = g.batch(slice(0, 24))
            d["rate"] = torch.full((24, 6), .1)
            d["offset"] = torch.from_numpy(full[:24])
            for profile in (False, True):
                torch.manual_seed(23)
                coarse = Structured("team_joint", personal_profile=profile)
                torch.manual_seed(23)
                fine = Structured("team_joint", personal_profile=profile, spatial=True)
                with torch.no_grad():
                    old = coarse(d)[0]
                    torch.testing.assert_close(old, fine(d)[0])
                    fine.spatial.weight.normal_()
                    torch.testing.assert_close(old, fine(dict(d, offset=d["offset"]*0))[0])
                    allowed = {k:d[k] for k in (*INPUTS, "offset")}
                    lp = fine(allowed)[0]
                    assert not torch.allclose(lp, old)
                    torch.testing.assert_close(lp.exp().sum(1), torch.ones(24))
                    torch.testing.assert_close(lp, fine(dict(d, xy=torch.randn(24,2), action=d["action"]+1))[0])
    assert ties and count == 24 * len(picks)
    print(count, "truncated and perturbed queries passed;", ties, "prefixes with tied timestamps")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("formal", "events"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    check(args.formal, args.events, args.development)
