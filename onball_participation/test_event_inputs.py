"""Checks for historical event profiles and for the boundary between forecasts and oracle diagnostics."""

import unittest

import numpy as np
import pandas as pd
import torch

from train_events import EventModel, action_profiles, predict, swap_slots
from event_baselines import EventBaseline, FAMILIES
from probe_case_retrieval import case_bank, weight_cases


class EventInputs(unittest.TestCase):
    def test_context_weights_preserve_case_mass(self):
        # Three cases of player 0 with labels 0, 0, 5. Player 2 has no cases.
        keys = np.array([[1, 0], [0, 1], [-1, 0], [0, 1]], dtype=np.float32)
        bank = case_bank([0, 0, 0, 1], [4] * 4, [0, 0, 5, 7], keys, 3)
        candidates = np.array([[0, 1, 2]])
        uniform, weighted = weight_cases(*bank, candidates, np.array([[0, 1]]))
        # Individual case weights 1, 2, 1, rescaled to sum to three.
        np.testing.assert_allclose(weighted[0, 0, 4, [0, 5]], [2.25, 0.75])
        np.testing.assert_allclose(weighted.sum(-1), uniform.sum(-1))
        np.testing.assert_array_equal(weighted[0, 2], 0)
        _, all_equal = weight_cases(*bank, candidates, np.zeros((1, 2)))
        np.testing.assert_array_equal(all_equal, uniform)

    def test_prior_uses_only_earlier_training_days(self):
        match = np.arange(1, 6)
        val = np.array([False, False, False, True, True])
        meta = pd.DataFrame(
            dict(
                match_id=match,
                date=[10, 10, 11, 12, 13],
                block=np.where(val, "model_validation", "model_train"),
            )
        )
        player = np.array([[10, 20]] * 3 + [[10, 99]] * 2)
        group = np.ones_like(player)
        slot = zone = np.zeros(5, int)

        def profiles(labels):
            return action_profiles(meta, match, val, slot, zone, np.array(labels), player, group)

        role, person, group_table, personal_table, key = profiles([0, 11, 10, 7, 12])
        self.assertTrue(np.all(role[:2] == 0) and np.all(person[:2] == 0))
        self.assertTrue((person[2] != 0).any())
        modified = profiles([0, 11, 8, 7, 12])
        np.testing.assert_array_equal(modified[0], role)
        np.testing.assert_array_equal(modified[1], person)
        for a, b in zip(
            profiles([0, 11, 10, 3, 8]), (role, person, group_table, personal_table, key)
        ):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(personal_table[key[-1, 1]], group_table[group[-1, 1]])

    def test_forecast_ignores_oracle_fields(self):
        torch.manual_seed(17)
        n = 4
        data = {
            "token": torch.ones(n, 32, dtype=torch.long),
            "wzone": torch.zeros(n, 32, dtype=torch.long),
            "context": torch.randn(n, 3),
            "age": torch.randn(n, 32),
            "slot": torch.zeros(n, dtype=torch.long),
            "zone": torch.zeros(n, dtype=torch.long),
        }
        data["token"][0] = 0
        data["token"][1, :-1] = 0
        q = torch.rand(n, 3, 9)
        q /= q.sum((1, 2), keepdim=True)
        key = torch.arange(3).expand(n, -1)
        lookup = {"personal": torch.randn(3, 9, 13)}
        group = np.tile([0, 1, 0], (n, 1))
        perm = torch.tensor(swap_slots(np.tile([18, 42, 51], (n, 1)), group))
        np.testing.assert_array_equal(perm, np.tile([2, 1, 0], (n, 1)))

        def probabilities(model):
            return predict(
                model, "personal", data, torch.arange(n), q, lookup, {"personal": key}, perm, True
            )

        for family in ("mlp", *FAMILIES):
            with self.subTest(encoder=family):
                model = EventModel(13) if family == "mlp" else EventBaseline(family, 13, "personal")
                torch.nn.init.normal_(model.area.weight)
                torch.nn.init.normal_(model.profile.weight)
                data["slot"].zero_()
                data["zone"].zero_()
                before = probabilities(model)
                data["slot"][:] = 1
                data["zone"][:] = 8
                pad = data["token"] == 0
                data["wzone"][pad] = (data["wzone"][pad] + 1) % 10
                data["age"][pad] += 3
                after = probabilities(model)
                for field in ("predicted", "swap"):
                    torch.testing.assert_close(before[field], after[field])
                    torch.testing.assert_close(after[field].sum(1), torch.ones(n))
                self.assertFalse(torch.allclose(before["known_both"], after["known_both"]))


if __name__ == "__main__":
    unittest.main()
