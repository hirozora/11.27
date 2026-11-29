import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build import GROUPS, VOCAB
from build_fragments import fragments
from event_schema import FINE_ROLES
from seq2event_fragments import step_roles
from train_fragments import FragmentHead, calibration


class Fragments(unittest.TestCase):
    def setUp(self):
        self.e = pd.DataFrame(
            dict(
                period=[0] * 4,
                sec=[100.0, 101.0, 102.0, 103.0],
                team_id=[1] * 4,
                event_name=["Pass"] * 4,
                sub_event_name=["Simple pass"] * 4,
                player_id=[11, 12, 13, 14],
                x=[30] * 4,
                y=[50] * 4,
            )
        )
        self.roster = np.arange(11, 22)[None]

    def fields(self, t, lag=False):
        return fragments(self.e, 1, np.array([0]), np.array([t]), self.roster, lag)

    def test_timing(self):
        a, token = self.fields(101)
        self.assertEqual(token[0, -1], 1 + VOCAB["sub_event_name"].index("Simple pass"))
        self.assertFalse(self.fields(101, True)[0]["visible"][0])
        self.e.loc[1:, ["x", "y", "player_id"]] = [11, 99, 14]
        self.e.loc[1:, ["event_name", "sub_event_name"]] = ["Shot", "Shot"]
        b, changed = self.fields(101)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(token, changed)
        self.e.loc[1, "sec"] = 100.0
        tie, _ = self.fields(101)
        self.assertFalse(tie["suffix"].any())
        self.assertFalse(tie["local"][:, :, [0, 2]].any())

    def test_candidate_and_mixture(self):
        torch.manual_seed(3)
        a, tok = self.fields(102)
        self.assertTrue(a["ab"][0])
        d = {k: torch.as_tensor(v) for k, v in a.items()}
        d.update(
            token=torch.tensor(tok),
            wzone=torch.ones(1, 32, dtype=torch.long),
            group=torch.zeros(1, 11),
            slot=torch.tensor([0]),
            zone=torch.tensor([1]),
            logits=torch.randn(1, 1, 9, 13).expand(1, 11, 9, 13).clone(),
        )
        net = FragmentHead()
        idx = torch.tensor([0])
        torch.testing.assert_close(net(d, idx, True), d["logits"])
        torch.nn.init.normal_(net.head[-1].weight)
        p = net(d, idx, True)
        torch.testing.assert_close(net(d, idx, True, True), p[:, 0, 1])
        r = net(d, idx, False)
        torch.testing.assert_close(r[:, 0], r[:, 1])
        self.assertFalse(torch.allclose(p[:, 0], p[:, 1]))
        self.assertFalse(torch.allclose(p[:, 2], d["logits"][:, 2]))
        ids = [0, 10, 11, 12]
        torch.testing.assert_close(
            p[..., ids].softmax(-1), d["logits"][..., ids].softmax(-1)
        )
        d["visible"].fill_(False)
        torch.testing.assert_close(net(d, idx, True), d["logits"])

    def test_calibration(self):
        b = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        y = torch.tensor([0, 0])
        self.assertEqual(calibration(b, b, y), 0)
        self.assertEqual(calibration(b, torch.tensor([[0.6, 0.4], [0.8, 0.2]]), y), 1)
        self.assertAlmostEqual(
            calibration(b, torch.tensor([[0.9, 0.1], [0.3, 0.7]]), y), 0.625, places=5
        )

    def test_recorded_actor_role_is_independent_of_eventual_roster(self):
        player = 91000001
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "summary.json").write_text(json.dumps({"roles": FINE_ROLES}))
            pd.DataFrame({"match_id": [10, 20], "date": [1, 2]}).to_parquet(
                model / "matches.parquet"
            )
            # The player's later full-match position differs from his historical CB role.
            pd.DataFrame(
                dict(
                    match_id=[10, 20],
                    player_id=[player, player],
                    n_events=[20, 80],
                    dx=[-20.0, 20.0],
                    mean_x=[20.0, 80.0],
                    mean_y=[50.0, 50.0],
                )
            ).to_parquet(root / "player_match.parquet")
            observed = np.zeros((1, 32), dtype=int)
            observed[0, -1] = player
            expected = np.full((1, 32), 7)
            expected[0, -1] = GROUPS.index("CB")
            for eventual_candidate in (player + 1, player):
                pd.DataFrame(
                    dict(match_id=[20], player_id=[eventual_candidate], is_gk=[False])
                ).to_parquet(model / "history.parquet")
                actual = step_roles(root, [10], [20], np.array([20]), observed)
                np.testing.assert_array_equal(actual, expected)
