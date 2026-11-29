import unittest
import numpy as np
import pandas as pd
import torch
from build_lem_transfer import encode
from train_lem_transfer import LEM
from score_lem_transfer import measures


class LEMTests(unittest.TestCase):
    def test_100_second_pass_and_101_second_query(self):
        e = pd.DataFrame(
            dict(
                period=[0] * 5,
                sec=[98.0, 100.0, 100.0, 101.0, 102.0],
                event_id=range(5),
                team_id=[2, 1, 2, 1, 2],
                sub_event_name=["Touch", "Simple pass", "Touch", "Shot", "Touch"],
                event_name=[
                    "Others on the ball",
                    "Pass",
                    "Others on the ball",
                    "Shot",
                    "Others on the ball",
                ],
                x=[1, 20, 50, 90, 10],
                y=[50] * 5,
                xy_valid=[True] * 5,
            )
        )
        query = pd.DataFrame(dict(period=[0], sec=[101.0]))
        torch.manual_seed(3)
        net = LEM().eval()
        f = torch.randn(1, 99, 53)
        weights = torch.ones(1, 99) / 99
        for lag, ids in ((False, [1, 0]), (True, [0])):
            history, state, source = encode(e, query, 1, 1, lag)
            np.testing.assert_array_equal(source[source >= 0], ids)
            self.assertTrue((history[..., 5] == -1).all())
            self.assertTrue((state[:, 1:6] == -1).all())
            changed = e.copy()
            invisible = ~e.event_id.isin(ids)
            changed.loc[invisible, ["x", "y", "team_id"]] = [5, 9, 2]
            changed.loc[invisible, ["event_name", "sub_event_name"]] = ["Shot", "Shot"]
            changed["end_x"] = 77
            other, s2, _ = encode(changed, query, 1, 1, lag)
            for arm in "ABCD":

                def forecast(h, s):
                    h = h.copy()
                    if arm == "A":
                        h[:, 3:] = -1
                    x = torch.tensor(
                        np.column_stack((s, h.reshape(1, -1))), dtype=torch.float32
                    )
                    return net(x, arm, f, weights)

                torch.testing.assert_close(
                    forecast(history, state), forecast(other, s2), rtol=0, atol=0
                )
        history, _, source = encode(
            e, pd.DataFrame(dict(period=[0], sec=[0.0])), 1, 1, False
        )
        self.assertTrue((history == -1).all() and (source == -1).all())

    def test_aggregation_and_gradients(self):
        torch.manual_seed(11)
        net = LEM().eval()
        torch.nn.init.normal_(net.candidate.weight, std=0.09)
        x = torch.randn(6, 209)
        features = torch.randn(6, 99, 53)
        q = torch.softmax(torch.randn(6, 99), 1)
        one = torch.nn.functional.one_hot(q.argmax(1), 99).float()
        torch.testing.assert_close(
            net(x, "C", features, one), net(x, "D", features, one)
        )
        perm = torch.randperm(99)
        for arm in "CD":
            lp = net(x, arm, features, q)
            torch.testing.assert_close(lp, net(x, arm, features[:, perm], q[:, perm]))
            net.zero_grad()
            (-lp[:, 0].mean()).backward()
            self.assertTrue(net.candidate.weight.grad.isfinite().all())
            self.assertGreater(net.candidate.weight.grad.abs().sum().item(), 0.0)
        self.assertFalse(
            torch.allclose(net(x, "C", features, q), net(x, "D", features, q))
        )

    def test_scores(self):
        p = np.full((13, 13), 1 / 13)
        loss, metrics = measures(p, np.arange(13))
        self.assertAlmostEqual(loss["nll"].mean(), np.log(13))
        self.assertAlmostEqual(loss["direction"].mean(), np.log(4))
        self.assertEqual(sum(metrics["support"]), 13)


if __name__ == "__main__":
    unittest.main()
