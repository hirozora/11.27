"""Shared geometry for causal event attention and nine legal candidate origins."""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("center", "history", "candidate", "both")


class SpatialRelation(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.features = nn.Sequential(nn.Linear(2, 16, bias=False), nn.GELU())
        self.kv = nn.Linear(16, 2 * width, bias=False)
        self.query = nn.Linear(width, width)
        self.content = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.kv.weight)
        nn.init.zeros_(self.output.weight)
        cells = torch.cartesian_prod(torch.arange(3), torch.arange(3))
        self.register_buffer("centers", (cells.float() + 0.5) / 3)

    def origins(self, area, offset):
        valid = area < 9
        xy = self.centers[area.long().clamp(max=8)] + offset / 3
        return xy, valid

    def edges(self, xy, reference, valid):
        delta = (reference[:, :, None] - xy[:, None]) * xy.new_tensor([1.0, 68 / 105])
        return self.features(delta) * valid[..., None]

    def history_edges(self, xy, valid):
        ref = xy if self.mode in ("history", "both") else torch.full_like(xy, 0.5)
        mask = valid[:, :, None] & valid[:, None, :]
        mask &= ~torch.eye(xy.shape[1], dtype=torch.bool, device=xy.device)
        return self.edges(xy, ref, mask)

    def score(self, query, edges):
        key, _ = self.kv.weight.chunk(2)
        return torch.einsum("bqh,bqjh->bqj", query @ key, edges)

    def message(self, weights, edges):
        _, value = self.kv.weight.chunk(2)
        return F.linear(torch.einsum("bqj,bqjh->bqh", weights, edges), value)

    def read_zones(self, scene, zones, steps, xy, valid, present):
        ref = (
            self.centers
            if self.mode in ("candidate", "both")
            else torch.full_like(self.centers, 0.5)
        )
        edges = self.edges(xy, ref[None], valid[:, None, :])
        q = self.query(scene[:, None] + zones)
        k, v = self.content(steps).chunk(2, -1)
        scores = (q @ k.transpose(1, 2) + self.score(q, edges)) * q.shape[-1] ** -0.5
        weights = scores.masked_fill(~present[:, None], -torch.inf).softmax(-1)
        return self.output(weights @ v + self.message(weights, edges))
