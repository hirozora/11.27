import unittest

import torch
from train_ownership import Correction
from train_residual_actions import mix


class OwnershipTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.model = Correction()
        self.i = torch.arange(2)
        self.d = {
            "token": torch.tensor([[1, 2, 3], [0, 0, 0]]),
            "marker": torch.tensor([[0, 1, -1], [-1, -1, -1]]),
            "group": torch.tensor([[0, 0, 7] + [1] * 8] * 2),
            "active": torch.tensor([[True] * 3 + [False] * 8] * 2),
            "age": torch.rand(2, 3),
            "wzone": torch.zeros(2, 3, dtype=torch.long),
            "logits": torch.randn(2, 11, 9, 13),
            "perm": torch.tensor([[1, 0, *range(2, 11)]] * 2),
        }

    def test_zero_empty_and_exchange(self):
        for personal in (True, False):
            self.assertTrue(torch.equal(self.model(self.d, self.i, personal), self.d["logits"]))
        torch.nn.init.normal_(self.model.head[-1].weight)
        self.d["marker"][0, 2] = 2
        actual = self.model(self.d, self.i, True)
        swap = self.model(self.d, self.i, True, True)
        self.assertFalse(torch.equal(actual[0, 0], swap[0, 0]))
        torch.testing.assert_close(actual[1], self.d["logits"][1])
        torch.testing.assert_close(actual[0, 2:], self.d["logits"][0, 2:])
        role = self.model(self.d, self.i, False)
        torch.testing.assert_close(role, self.model(self.d, self.i, False, True))

    def test_labels_cannot_change_inference(self):
        torch.nn.init.normal_(self.model.head[-1].weight)
        q = torch.softmax(torch.randn(2, 99), -1).reshape(2, 11, 9)
        for personal in (False, True):
            predicted = mix(self.model(self.d, self.i, personal), q)
            self.d.update(
                slot=torch.randint(11, (2,)),
                zone=torch.randint(9, (2,)),
                action13=torch.randint(13, (2,)),
            )
            torch.testing.assert_close(
                predicted, mix(self.model(self.d, self.i, personal), q), rtol=0, atol=0
            )
