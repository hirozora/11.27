"""Boundary and information-flow checks specific to the unknown-time experiment."""

import unittest

import numpy as np
import pandas as pd
import torch

from build_encoder_pilot import targets
from encoder_pilot import HistoryEncoder, time_masses, upstream


class PilotChecks(unittest.TestCase):
    def test_anchor_skips_current_time_and_preserves_unknown_actor(self):
        stream = pd.DataFrame(dict(
            sec=[0., 2., 3., 3., 4., 6., 2697., 2699.], event_id=np.arange(101, 109),
            team_id=1, period=0, eligible=True, label13=8, start_zone=4,
            player_id=[1, 2, 2, 4, 1, 0, 4, 3],
        ))
        q = targets(stream, 1)
        self.assertEqual(len(q), 6)
        self.assertTrue(q.tied.iloc[0])
        self.assertEqual(q.action.iloc[0], -1)
        self.assertEqual(q.wait.iloc[1], 2.)
        self.assertEqual(q.target_id.iloc[1], 106)
        self.assertEqual(q.executor.iloc[1], 0)
        self.assertEqual(q.action.iloc[1], 8)
        self.assertFalse(q.observed.iloc[-1])
        self.assertEqual(q.wait.iloc[-1], 1.)

    def test_censor_only_removes_a_subject_from_later_risk_sets(self):
        mass = time_masses(np.array([1., 2., 3., 6., 62.]), np.array([1, 0, 1, 1, 1]))
        np.testing.assert_allclose(mass, [1/5, 4/15, 4/15, 0, 0, 4/15])
        # An event precisely at 2 belongs to [2,5).
        np.testing.assert_array_equal(time_masses(np.array([2.]), np.array([1])), [0, 1, 0, 0, 0, 0])

    def test_frequency_forecasts_ignore_all_later_labels(self):
        count = 18
        repeat = lambda x: np.tile(x, (count, 1))
        data = dict(token=repeat([0, 1, 2]), area=repeat([9, 4, 7]), rank=repeat([0, 1, 2]).astype(np.uint8),
                    roster=repeat([4, 9, 12]), actor=repeat([0, 9, 4]), age=repeat([0, 4, 2]),
                    fold=np.repeat([0, 1, 2], 6), observed=np.ones(count, bool), zone=np.arange(count) % 9,
                    slot=np.arange(count) % 3, wait=np.tile([1., 3., 8., 12., 30., 70.], 3))
        original = upstream(data)
        np.testing.assert_array_equal(original[2], repeat([3, 2, 0]))
        for field in ("slot", "zone", "wait"):
            data[field][data["fold"] > 0] = -1
        data["observed"][data["fold"] > 0] = False
        for initial, changed in zip(original, upstream(data)):
            np.testing.assert_array_equal(initial, changed)

    def test_graph_mask_and_equal_time_order(self):
        torch.manual_seed(34)
        dense, sparse = [HistoryEncoder(mode, 20, 16) for mode in ("tgat_dense", "tgat_sparse")]
        sparse.load_state_dict(dense.state_dict())
        tok = torch.tensor([[2, 3, 4, 5, 6]])
        area = torch.tensor([[0, 2, 3, 1, 4]])
        rank = torch.tensor([[1, 2, 3, 3, 4]])
        age = torch.tensor([[9., 6., 4., 4., 1.]])
        actor = torch.ones_like(rank)
        args = (tok, area, age, rank, actor)
        torch.testing.assert_close(dense(*args), sparse(*args))
        order = torch.tensor([0, 1, 3, 2, 4])
        torch.testing.assert_close(sparse(*(x[:, order] for x in args)), sparse(*args)[:, order])
        actor = torch.tensor([[1, 2, 3, 4, 5]])
        different = tok.clone()
        different[0, 0] = 12
        # With a single message-passing layer the last query cannot directly read this unrelated token.
        torch.testing.assert_close(sparse(tok, area, age, rank, actor)[:, -1],
                                   sparse(different, area, age, rank, actor)[:, -1], atol=0, rtol=0)
        self.assertFalse(torch.allclose(dense(tok, area, age, rank, actor)[:, -1],
                                        dense(different, area, age, rank, actor)[:, -1]))


if __name__ == "__main__":
    unittest.main()
