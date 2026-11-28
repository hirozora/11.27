import unittest

import numpy as np
import torch

from train_residual_actions import (
    Experiment,
    EventModel,
    ResidualBank,
    split_rows,
    static_tables,
    mix,
)


class ResidualActions(unittest.TestCase):
    def test_weighted_minus_uniform_and_recipient_support(self):
        keys = np.array([[1.0, 0], [0, 1], [-1, 0]], np.float32)
        r = np.zeros((3, 13), np.float32)
        r[:, 0] = [0.4, -0.1, -0.3]
        r[:, 1] = -r[:, 0]
        bank = ResidualBank(np.array([0, 0, 0]), np.array([2] * 3), keys, r, 2, "cpu")
        candidate = torch.tensor([[0, 1]])
        d, n = bank.read(candidate, torch.tensor([[1.0, 0.0]]))
        expected = np.average(r, axis=0, weights=[2, 1, 0]) - r.mean(0)
        np.testing.assert_allclose(d[0, 0, 2], expected, atol=1e-7)
        self.assertEqual(n[0, 0, 2].item(), 3)
        self.assertEqual(d[0, 1].abs().sum().item(), 0)
        const, _ = bank.read(candidate, torch.zeros(1, 2))
        torch.testing.assert_close(const, torch.zeros_like(const))
        q = torch.ones(1, 2, 9) / 18
        base = torch.zeros(1, 2, 9, 13)
        torch.testing.assert_close(mix(base + 0 * d, q), mix(base, q))
        torch.testing.assert_close(mix(base + const, q), mix(base, q))

    def test_whole_day_prefix_excludes_later_and_same_day_outcomes(self):
        days = np.array([17459, 17460, 17461, 17461, 17527, 17528, 17573])
        val = days >= 17573
        _, warm, _, history, _, _ = split_rows(days, val, np.zeros(7))
        np.testing.assert_array_equal(warm, [0, 1])
        np.testing.assert_array_equal(history, [0, 1, 2, 3, 4])
        entity = np.zeros(7, dtype=int)
        y = np.arange(7)
        before = static_tables(warm, entity, entity, entity, y, 1)
        y[days >= 17461] = 12
        after = static_tables(warm, entity, entity, entity, y, 1)
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)

    def test_query_labels_change_diagnostics_only(self):
        torch.manual_seed(19)
        e = Experiment.__new__(Experiment)
        e.device = torch.device("cpu")
        e.size = 3
        e.pid = e.player = np.tile([1, 2], (10, 1))
        e.group = np.zeros((10, 2), dtype=int)
        e.slot = torch.arange(10) % 2
        e.y = torch.arange(10)
        e.z = torch.zeros(10, dtype=torch.long)
        e.count_inputs = (1 + e.slot.numpy(), np.zeros(10, int), e.z.numpy(), e.y.numpy(), 3)
        e.d = {
            "token": torch.ones(10, 32, dtype=torch.long),
            "wzone": torch.ones(10, 32, dtype=torch.long),
            "context": torch.rand(10, 3),
            "age": torch.rand(10, 32),
        }
        models = {k: EventModel(13).eval() for k in ("context", "personal")}
        torch.nn.init.normal_(models["personal"].area.weight)
        q = torch.ones(2, 2, 9) / 18
        prefix, query = np.arange(8), np.arange(8, 10)
        residual = np.eye(13, dtype=np.float32)[:8] - 1 / 13

        def predict():
            return e.forecast(
                prefix,
                prefix,
                query,
                residual,
                models,
                q,
                {"A": [0], "B": [2], "C": [2], "swap": [2]},
                False,
            )[1]

        before = predict()
        e.slot[query] = 1 - e.slot[query]
        e.z[query] = 8
        e.y[query] = 11
        after = predict()
        for arm in ("A", "B", "C", "swap"):
            np.testing.assert_array_equal(before[arm], after[arm])
        self.assertFalse(np.allclose(before["C_both"], after["C_both"]))


if __name__ == "__main__":
    unittest.main()
