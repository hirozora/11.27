import unittest
import numpy as np
import torch
from formal_model import time_distribution, exposure, time_bin, uniform_in_role
from formal_train import checkpoint_choice


class Protocol(unittest.TestCase):
    def test_clock_with_censoring(self):
        rate = torch.full((4, 6), 0.1, dtype=torch.double)
        t = torch.tensor([0.001, 2.0, 7.0, 180.0], dtype=torch.double)
        p = time_distribution(rate, t)
        expected = torch.exp(-0.1 * torch.tensor([0, 2, 5, 10, 20, 60])) * (
            1 - torch.exp(-0.1 * exposure(t))
        )
        torch.testing.assert_close(
            p, expected / (1 - (-0.1 * t[:, None]).exp()), atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(time_bin(t), torch.tensor([0, 1, 2, 5]))

    def test_uniform_role(self):
        q = torch.rand(2, 6, 11, 9)
        g = torch.arange(11).expand(2, -1) % 4
        mask = torch.arange(11).expand(2, -1) < 10
        q = q * mask[:, None, :, None]
        u = uniform_in_role(q, g, mask)
        for j in range(4):
            torch.testing.assert_close(
                (u * (g == j)[:, None, :, None]).sum(2),
                (q * (g == j)[:, None, :, None]).sum(2),
            )
        self.assertFalse(u[:, :, 10].any())

    def test_selection(self):
        a = dict(
            nll=1.0,
            epoch=4,
            games=[1.0, 1.0, 1.0],
            counts=[20] * 3,
            top1=0.4,
            macro=0.3,
        )
        b = dict(a, nll=1.01, epoch=8, games=[0.91, 1.0, 1.12], top1=0.41, macro=0.29)
        c = dict(b, nll=1.1, games=[1.1] * 3, macro=0.9)
        self.assertEqual(checkpoint_choice([a, b, c], "top1")["epoch"], 8)
        self.assertEqual(checkpoint_choice([a, b, c], "macro")["epoch"], 4)
