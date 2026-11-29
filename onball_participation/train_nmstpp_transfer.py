"""Chronological twenty-zone NMSTPP baseline and matched action-profile branches."""

import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import RELEASE
from actor_baselines import NMSTPPHistory
from train_seq2event_transfer import Study, arguments
from train_residual_actions import Experiment, mix

CONFIG = json.loads((RELEASE / "configs/actor_baselines/england.json").read_text())[
    "encoders"
]["nmstpp"]


class Forecast(nn.Module):
    def __init__(self, profile):
        super().__init__()
        self.encoder = NMSTPPHistory(CONFIG)
        self.encoder.emb_act = nn.Embedding(6, 5, scale_grad_by_freq=True)
        self.encoder.emb_zone = nn.Embedding(21, 20, scale_grad_by_freq=True)
        # As released, the dependent readout layers are linear, without intervening activations.
        self.region = nn.Sequential(nn.Linear(36, 36), nn.Linear(36, 20))
        self.action = nn.Sequential(
            nn.Linear(56, 56), nn.Linear(56, 56), nn.Linear(56, 13)
        )
        if profile:
            self.area = nn.Embedding(9, 13)
            self.profile = nn.Linear(13, 13, bias=False)

    def forward(self, d, i):
        h = self.encoder(
            dict(
                actions=d["cat"][i],
                zones=d["area"][i],
                continuous=d["cont"][i],
                valid=d["valid"][i],
            )
        )
        context = torch.cat((h, d["query"][i]), 1)
        region = self.region(context)
        return self.action(torch.cat((region, context), 1)), region


class NMStudy(Study):
    forecast = Forecast
    profile_arms = (("Bgroup", "role"), ("B", "personal"))
    spatial_width = 20
    spatial_name = "zone_scores"

    def __init__(self, a):
        Experiment.__init__(self, a)
        self.dest = a.out / f"{a.view}_{a.seed}"
        self.dest.mkdir()
        self.old = a.runs / "action_ownership" / self.dest.name
        self.ledger = {}
        self.role = self.d["role"]
        with np.load(a.out / f"{a.view}.npz") as f:
            np.testing.assert_array_equal(f["event"], self.event)
            self.native = {
                k: self.tensor(f[k]) for k in ("cat", "area", "cont", "query")
            }
            self.native["valid"] = self.tensor(f["source"] >= 0)
            self.target20 = self.tensor(f["target20"]).long()
        self.raw_cont = self.native["cont"]

    def block(self, prefix, rows):
        n = len(np.unique(self.match[prefix]))
        if n in (70, 160):
            b = super().block(prefix, rows)
            b["role_table"] = self.lookup(prefix)[0]
            return b
        folder = self.a.participants / self.dest.name / str(n)
        with np.load(folder / "inputs.npz") as f:
            for key, expected in (
                ("rows", rows),
                ("event", self.event[rows]),
                ("player", self.player[rows]),
            ):
                np.testing.assert_array_equal(f[key], expected)
            q, groups = self.tensor(f["joint"]), self.tensor(f["group"]).long()
        assert not q[~self.d["mask"][rows]].any() and q.min() >= 0
        torch.testing.assert_close(
            q.sum((1, 2)), torch.ones_like(q[:, 0, 0]), atol=2e-6, rtol=0
        )
        role, person = self.lookup(prefix)
        return dict(rows=rows, q=q, groups=groups, role_table=role, table=person)

    def loss_weights(self, rows, recipe):
        weights = []
        for target, classes in ((self.y, 13), (self.target20, 20)):
            counts = target[rows].bincount(minlength=classes)
            assert counts.min() > 0
            weights.append(
                len(rows) / (classes * counts.float())
                if recipe == 0
                else torch.ones_like(counts, dtype=torch.float)
            )
        return weights

    def terms(self, net, i, weight, kind):
        logits, region = net(self.native, i)
        if kind:
            logits = logits + net.area(self.z[i]) + net.profile(self.profile[kind][i])
        return tuple(
            (F.cross_entropy(l, y, reduction="none") * w[y]).mean()
            for l, y, w in zip((logits, region), (self.y[i], self.target20[i]), weight)
        )

    @torch.no_grad()
    def outputs(self, net, block, kind):
        net.eval()
        for j in self.tensor(np.arange(len(block["rows"]))).split(256):
            ix = block["rows"][j.cpu().numpy()]
            i = self.tensor(ix)
            logits, region = net(self.native, i)
            if kind:
                g = block["groups"][j]
                profile = (
                    block["role_table"][g]
                    if kind == "role"
                    else block["table"][self.tensor(self.pid[ix]), g]
                )
                logits = logits[:, None, None] + net.area.weight + net.profile(profile)
            yield j, i, logits, region

    @torch.no_grad()
    def validation(self, net, block, kind, weight):
        total = torch.zeros(2, dtype=torch.double, device=self.device)
        for j, i, logits, region in self.outputs(net, block, kind):
            y, z = self.y[i], self.target20[i]
            p = mix(logits, block["q"][j]) if kind else logits.softmax(-1)
            observed = (
                logits[
                    torch.arange(len(i), device=self.device), self.slot[i], self.z[i]
                ]
                if kind
                else logits
            )
            total[0] -= p.gather(1, y[:, None]).double().clamp_min(1e-300).log().sum()
            total[1] += (
                (
                    F.cross_entropy(observed, y, reduction="none") * weight[0][y]
                    + F.cross_entropy(region, z, reduction="none") * weight[1][z]
                )
                .double()
                .sum()
            )
        return (total / len(block["rows"])).tolist()


if __name__ == "__main__":
    NMStudy(arguments(participants=True)).run()
