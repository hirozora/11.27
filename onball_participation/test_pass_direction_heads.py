import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from train_pass_direction_heads import DirectionHead, profiles, context, predict, PASS
from build import VOCAB
from score_pass_direction_heads import ARMS, SEEDS, score_view


class DirectionChecks(unittest.TestCase):
    def test_thirteen_class_gain_and_paired_game_sign(self):
        labels = np.tile([*PASS, 9], 3)
        match = np.repeat([11, 12, 13], 5)
        passed = np.isin(labels, PASS)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in SEEDS:
                folder = root / f"main_{seed}"
                folder.mkdir()
                for j, arm in enumerate(ARMS):
                    p = np.full((len(match), 13), 1 / 13)
                    for row in np.flatnonzero(passed):
                        p[row, PASS] -= 0.01 * j
                        p[row, labels[row]] += 0.04 * j
                    np.savez(
                        folder / f"{arm}.npz",
                        action=labels,
                        match=match,
                        event=np.arange(len(match)),
                        raw=p,
                        predicted=p,
                        oracle=p[:, PASS] / p[:, PASS].sum(1, keepdims=True),
                    )
            stats, games = score_view(root, "main")
        effect = stats["effects"]["role_personal_predicted"]
        self.assertGreater(effect["nll13"]["interval"][0], 0)
        self.assertAlmostEqual(
            effect["nll13"]["gain"], passed.mean() * effect["direction"]["gain"]
        )
        for game in games["role_to_personal"]:
            np.testing.assert_allclose(game["gains"]["nll13"], effect["nll13"]["gain"])

    def test_empty_and_cold_profiles(self):
        g, p = profiles(
            np.array([1, 1]), np.array([2, 2]), np.array([3, 3]), np.array([4, 9]), 3
        )
        np.testing.assert_allclose(p[2], g, rtol=1e-6)
        np.testing.assert_allclose(
            g[7, 3], (np.bincount([4, 9], minlength=10) + 1) / 12
        )
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)

    def test_blind_inputs_and_permutation(self):
        torch.manual_seed(1)
        n = 3
        d = dict(
            suffix=torch.tensor([[0, 0, 0], [0, 31, 32], [30, 31, 32]]),
            token=torch.randint(len(VOCAB["sub_event_name"]), (n, 32)),
            wzone=torch.randint(10, (n, 32)),
            seconds=torch.rand(n, 32),
        )
        extra = torch.rand(n, 3)
        d["ctx"] = context(d, extra)
        self.assertEqual(d["ctx"][0, :-3].abs().sum(), 0)
        d.update(
            fold=torch.zeros(n, dtype=torch.long),
            group=torch.randint(8, (n, 11)),
            pid=torch.arange(11).expand(n, -1),
            person_hist=torch.rand(1, 11, 8, 9, 10),
            role_hist=torch.rand(1, 8, 9, 10),
            base4=torch.randn(n, 11, 9, 4),
            slot=torch.zeros(n, dtype=torch.long),
            zone=torch.zeros(n, dtype=torch.long),
        )
        i = torch.arange(n)
        net = DirectionHead(d["ctx"].shape[1])
        q = torch.rand(n, 11, 9)
        q[:, -1] = 0
        q /= q.sum((1, 2), keepdim=True)
        d["reference"] = torch.full((n, 13), 1 / 13)
        d["weighted_pass"] = (4 / 13) * q
        for personal in (False, True):
            torch.testing.assert_close(net(d, i, personal, False), d["base4"])
        net.out.weight.data.normal_()
        logits = net(d, i, True, False)
        torch.testing.assert_close(net(d, i, True, True), logits[:, 0, 0])
        d.update(
            slot=torch.full((n,), 3),
            zone=torch.full((n,), 5),
            action13=torch.tensor(PASS[:3]),
            target_xy=torch.rand(n, 2),
            undelivered_end=torch.rand(n, 2),
        )
        torch.testing.assert_close(net(d, i, True, False), logits)
        blind = {
            k: v
            for k, v in d.items()
            if k not in ("slot", "zone", "target_xy", "undelivered_end", "action13")
        }
        official, diagnostic = predict(net, blind, i, True, 1)
        self.assertIsNone(diagnostic)
        torch.testing.assert_close(
            official, predict(net, d, i, True, 1, score_observed=True)[0]
        )
        torch.testing.assert_close(
            official[:, PASS].sum(1), d["weighted_pass"].sum((1, 2))
        )
        perm = torch.randperm(11)
        for key in ("group", "pid", "base4"):
            d[key] = d[key][:, perm]
        out = net(d, i, True, False)
        torch.testing.assert_close(out, logits[:, perm])
        torch.testing.assert_close(
            (q[:, perm, ..., None] * out.softmax(-1)).sum((1, 2)),
            (q[..., None] * logits.softmax(-1)).sum((1, 2)),
        )


if __name__ == "__main__":
    unittest.main()
