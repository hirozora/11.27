"""Boundary checks specific to the within-zone replay."""

import unittest

import numpy as np
import pandas as pd
import torch

from replay_pass_space import ARMS, Profiles, forecasts, previous_starts


class PassSpaceTest(unittest.TestCase):
    def test_tied_start_and_empty_record(self):
        xy = np.array([[[10, 10], [25, 10], [25, 10]], [[10, 10], [25, 10], [-1, -1]]])
        history = np.zeros((2, 3, 6), int)
        history[:, :, 2:4] = xy[:, ::-1]
        token = np.ones((2, 3), int)
        rank = np.array([[1, 2, 2], [1, 2, 2]])
        actors = np.array([[1, 2, 2], [1, 2, 2]])
        roster = np.array([[1, 2, 3], [1, 2, 3]])
        team, people = previous_starts(token, rank, actors, roster, history)
        np.testing.assert_array_equal(team, [2, -1])
        np.testing.assert_array_equal(people, [[0, 2, -1], [0, -1, -1]])

    def test_unseen_person_zone(self):
        train = pd.DataFrame(
            dict(
                person=[1, 1, 1],
                team=[10] * 3,
                zone=[1] * 3,
                cell=[0, 0, 3],
                direction=[0, 1, 2],
                previous_team_cell=[4] * 3,
                previous_person_cell=[4] * 3,
            )
        )
        profiles = Profiles(train, np.array([1, 0, 0]))
        u, v = profiles.read(
            np.array([10, 10]),
            np.array([2, 1]),
            np.array([1, 4]),
            np.array([4, 4]),
            np.array([4, 4]),
        )
        np.testing.assert_allclose(u, v, rtol=0, atol=1e-15)

    def test_outside_roster_weight(self):
        r = torch.full((1, 6, 12, 9, 13), 1 / 13, dtype=torch.float64)
        w = torch.zeros_like(r[..., 0])
        w[0, 1, -1, 5] = 1
        role = np.full((1, 11, 9, 4), 0.25)
        person = np.broadcast_to([0.1, 0.1, 0.7, 0.1], role.shape).copy()
        out = forecasts(w, r, role, person)
        for k in ARMS:
            torch.testing.assert_close(out[k], r[0, 1, -1, 5][None])


if __name__ == "__main__":
    unittest.main()
