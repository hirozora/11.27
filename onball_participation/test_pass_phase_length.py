"""Regression cases for the time and distance cutoffs in the pass-phase audit."""

import numpy as np
import pandas as pd

from pass_phase_length import classify, label_pass


def test_labels():
    def move(x, y):
        return label_pass([{"x": 0, "y": 0}, {"x": x, "y": y}])

    assert move(0, 0) == (3, 0)
    assert move(0, 1200 / 68) == (2, 0)
    assert move(0, 1200.01 / 68) == (2, 1)
    assert move(18, 0) == (0, 1)
    assert label_pass([{"x": 20, "y": 20}, {"x": 0, "y": 20}]) == (1, 1)


def test_prefix():
    game = pd.DataFrame(
        dict(
            period=[0] * 4,
            sec=[10.0, 13.0, 16.0, 19.0],
            team_id=[1] * 4,
            event_name=["Pass"] * 4,
            sub_event_name=["Simple pass"] * 4,
            mark=[False, False, True, False],
        )
    )

    def state(frame, at, lag=False):
        return int(classify(frame, 1, np.array([0]), np.array([at]), lag)[0][0])

    assert state(game, 15.0) == 0
    assert state(game, 15.001) == 2
    assert state(game, 17.0) == 0
    assert state(game, 17.0, True) == 2
    assert state(game, 19.0) == 1
    # No target or future attributes (including the outcome length) can alter the phase.
    changed = game.copy()
    changed.loc[3, ["mark", "team_id", "sub_event_name", "event_name"]] = [
        True,
        2,
        "Touch",
        "Others on the ball",
    ]
    changed["player_id"] = [45, 36, 37, 200]
    changed["end_x"] = [67, 98, 43, 1]
    assert state(changed, 19.0) == state(game, 19.0)
    tied = pd.concat([game.iloc[:3], game.iloc[[2]]], ignore_index=True)
    assert state(tied, 19.0) == 0
    stopped = game.iloc[:2].copy()
    stopped.loc[0, ["event_name", "sub_event_name"]] = ["Free Kick", "Goal kick"]
    assert state(stopped, 16.0) == 0
