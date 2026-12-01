"""Time forecasts, participation forecasts, and matched event encoders for the training-only pilot."""

import numpy as np
import torch
from torch import nn

from train_events import EventModel as Baseline

CUTS = np.array([2, 5, 10, 20, 60])
GAPS = [1, 2, 5, 10, 20, 60, 120]
MODELS = ("context", "personal", "personal_branch", "static", "plain", "tisas", "tgat_dense", "tgat_sparse", "tgat_team", "tgat_dense_team", "tgat_dense_role")


def time_masses(duration, observed):
    """Kaplan–Meier probability mass in six intervals, retaining same-time risk sets."""
    times, inverse, count = np.unique(duration, return_inverse=True, return_counts=True)
    at_risk = len(duration) - np.r_[0, count.cumsum()[:-1]]
    deaths = np.bincount(inverse, weights=observed, minlength=len(times))
    survival = np.r_[1.0, np.cumprod(1 - deaths / at_risk)]
    bounds = np.searchsorted(times, CUTS, side="left")
    return -np.diff(np.r_[1.0, survival[bounds], 0.0])


def upstream(d):
    """Fit both frequency models on fold zero, before the first event-head training match."""
    token, area, rank = d["token"], d["area"], d["rank"].astype(np.int16)
    last = rank == rank[:, -1:]
    tied = last.sum(1) > 1
    last_token = np.where(tied, 0, token[:, -1])
    last_area = np.where(tied, 9, area[:, -1])
    recency = np.zeros(d["roster"].shape, np.int8)
    for j in range(d["roster"].shape[1]):
        seen = (d["actor"] == d["roster"][:, j:j+1]) & (d["actor"] > 0)
        recency[:, j] = np.select([(seen & last).any(1), (seen & (rank > rank[:, -1:] - 3)).any(1),
                                   seen.any(1)], [3, 2, 1])
    fit = d["fold"] == 0
    tt = last_token + 256 * np.searchsorted([2, 5, 10], d["age"][:, -1], side="right")
    pooled = time_masses(d["wait"][fit], d["observed"][fit])
    time = np.tile(pooled, (1024, 1))
    for state in np.unique(tt[fit]):
        take = fit & (tt == state)
        time[state] = (take.sum() * time_masses(d["wait"][take], d["observed"][take]) + 80 * pooled) / (take.sum() + 80)
    assert time.min() > 0 and np.allclose(time.sum(1), 1)
    rows = np.flatnonzero(fit & (d["slot"] >= 0) & (d["zone"] >= 0))
    k = np.searchsorted(CUTS, d["wait"][rows], side="right")
    zone = d["zone"][rows]
    hits = np.zeros((4, 10, 6, 9))
    exposure = np.zeros((4, 10, 6))
    for j in range(d["roster"].shape[1]):
        valid = d["roster"][rows, j] > 0
        rec = recency[rows, j]
        np.add.at(exposure, (rec[valid], last_area[rows][valid], k[valid]), 1)
        chosen = d["slot"][rows] == j
        np.add.at(hits, (rec[chosen], last_area[rows][chosen], k[chosen], zone[chosen]), 1)
    base = (hits.sum((1, 2)) + 1) / (exposure.sum((1, 2))[:, None] + 99)
    parent = (hits.sum(1) + 80 * base[:, None, :]) / (exposure.sum(1)[:, :, None] + 80)
    rates = (hits + 80 * parent[:, None]) / (exposure[..., None] + 80)
    return time[tt].astype(np.float32), rates.astype(np.float32), recency, last_area


class HistoryEncoder(nn.Module):
    """One-head, one-layer causal attention. Dense and sparse TGAT share every parameter."""
    def __init__(self, mode, vocab, width):
        super().__init__()
        self.mode = mode
        self.token = nn.Embedding(vocab, width, padding_idx=0)
        self.area = nn.Embedding(10, width)
        self.order = nn.Embedding(33, width, padding_idx=0)
        self.age = nn.Linear(1, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.rel_key = nn.Embedding(8, width)
        self.rel_value = nn.Embedding(8, width)
        if mode == "tisas":
            self.time_key = nn.Embedding(len(GAPS) + 1, width)
            self.time_value = nn.Embedding(len(GAPS) + 1, width)
        if mode.startswith("tgat"):
            self.frequency = nn.Parameter(torch.tensor([1., .5, .2, .1, .05, .02, .01, .002]))
            self.phase = nn.Parameter(torch.zeros(8))
            self.time_key = nn.Linear(8, width, bias=False)
            self.time_value = nn.Linear(8, width, bias=False)
        self.register_buffer("gap_edges", torch.tensor(GAPS, dtype=torch.float))
        self.post = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.final = nn.LayerNorm(width)

    def forward(self, tokens, area, age, rank, actor, extra=None, geometry=None, edges=None):
        x = self.token(tokens) + self.area(area) + self.order(rank) + self.age(torch.log1p(age[..., None]) / 8)
        if extra is not None:
            x = x + extra
        q, k, v = self.qkv(x).chunk(3, -1)
        same_actor = (actor.unsqueeze(2) == actor.unsqueeze(1)) & (actor.unsqueeze(2) > 0)
        same_area = (area.unsqueeze(2) == area.unsqueeze(1)) & (area.unsqueeze(2) < 9)
        delta = rank.unsqueeze(2) - rank.unsqueeze(1)
        relation = same_actor.long() + 2 * same_area.long() + 4 * (delta == 1).long()
        self_edge = torch.eye(rank.shape[1], device=rank.device, dtype=torch.bool)
        visible = (delta > 0) & (tokens.unsqueeze(1) > 0)
        if self.mode in ("tgat_sparse", "tgat_team"):
            visible = visible & (relation > 0)
        allowed = visible | self_edge
        score = q @ k.transpose(1, 2) + (q @ self.rel_key.weight.T).gather(2, relation)
        gap = (age.unsqueeze(1) - age.unsqueeze(2)).clamp_min(0)
        if self.mode == "tisas":
            bins = torch.bucketize(gap, self.gap_edges, right=True)
            score = score + (q @ self.time_key.weight.T).gather(2, bins)
        if self.mode.startswith("tgat"):
            basis = torch.cos(gap[..., None] * self.frequency + self.phase)
            score = score + torch.einsum("bnd,bnmd->bnm", q @ self.time_key.weight, basis)
        if geometry is not None:
            score = score + geometry.score(q, edges)
        weights = (score * (q.shape[-1] ** -.5)).masked_fill(~allowed, -torch.inf).softmax(2)
        def value_sum(indices, values):
            sums = weights.new_zeros((*weights.shape[:2], len(values))).scatter_add_(2, indices, weights)
            return sums @ values
        message = weights @ v + value_sum(relation, self.rel_value.weight)
        if self.mode == "tisas":
            message = message + value_sum(bins, self.time_value.weight)
        if self.mode.startswith("tgat"):
            message = message + self.time_value(torch.einsum("bnm,bnmd->bnd", weights, basis))
        if geometry is not None:
            message = message + geometry.message(weights, edges)
        hidden = self.norm(x + message)
        return self.final(hidden + self.post(hidden))


def weights_by_candidate(d, rows):
    rates = d["rates"][d["recency"][rows], d["last_area"][rows, None]]
    rates = rates * (d["roster"][rows] > 0)[:, :, None, None]
    return rates / rates.sum((1, 3), keepdim=True)


class OriginalMLP(Baseline):
    """The repository's context and profile heads, adapted to an unknown waiting time."""
    def __init__(self, mode):
        super().__init__(13)
        self.mode = mode

    def base_logits(self, d, rows):
        x = dict(token=d["token"], wzone=d["area"], age=d["log_age"], context=d["context"])
        return self.context_logits(x, rows)

    def branches(self, d, rows, base):
        return base[:, None, None] + self.area.weight + self.profile(d["profile"][d["roster"][rows]])

    def marginal(self, d, rows, branches):
        weights = torch.einsum("bk,bikz->biz", d["time"][rows], weights_by_candidate(d, rows))
        return (weights[..., None] * branches.softmax(-1)).sum((1, 2)).clamp_min(1e-30).log()

    def forward(self, d, rows):
        base = self.base_logits(d, rows)
        if self.mode == "context":
            return base.log_softmax(-1)
        return self.marginal(d, rows, self.branches(d, rows, base))

    def fit_conditionals(self, d, rows, slot, zone):
        branches = self.branches(d, rows, self.base_logits(d, rows))
        observed = (slot >= 0) & (zone >= 0)
        batch = torch.arange(len(rows), device=rows.device)
        chosen = branches[batch, slot.clamp_min(0), zone.clamp_min(0)].log_softmax(-1)
        return torch.where(observed[:, None], chosen, self.marginal(d, rows, branches))


class EventModel(nn.Module):
    def __init__(self, mode, vocab, width=32):
        super().__init__()
        self.mode = mode
        self.encoder = HistoryEncoder(mode, vocab, width)
        self.clock = nn.Linear(3, width)
        self.area = nn.Embedding(9, width)
        self.profile = nn.Linear(13, width)
        self.person = nn.Linear(width, width, bias=False)
        self.wait = nn.Embedding(6, width)
        self.out = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 13))

    def forward(self, d, rows):
        tok, area, age, rank, actor, roster = [d[key][rows] for key in ("token", "area", "age", "rank", "actor", "roster")]
        state = self.encoder(tok, area, age, rank, actor)
        latest = (rank == rank[:, -1:]).float()
        context = (latest / latest.sum(1, keepdim=True))[:, None] @ state
        context = context[:, 0] + self.clock(d["context"][rows])
        marked = (actor[:, None, :] == roster[:, :, None]) & (actor[:, None, :] > 0)
        weight = marked.float() * torch.exp(-age[:, None, :] / 30)
        person = (weight / weight.sum(2, keepdim=True).clamp_min(1e-8)) @ state
        if self.mode == "static":
            person = context[:, None].expand_as(person)
        if self.mode in ("tgat_team", "tgat_dense_team"):
            seen = marked.any(2)
            team = person.sum(1) / seen.sum(1, keepdim=True).clamp_min(1)
            person = team[:, None].expand_as(person)
        table = d["role_profile"] if self.mode == "tgat_dense_role" else d["profile"]
        candidates = torch.tanh(self.person(person)[:, :, None] + self.area.weight + self.profile(table[roster]))
        joint = weights_by_candidate(d, rows)
        pooled = torch.einsum("bikz,bizd->bkd", joint, candidates)
        logits = self.out(torch.cat([context[:, None].expand_as(pooled), pooled + self.wait.weight], -1))
        return torch.logsumexp(d["time"][rows].log()[:, :, None] + logits.log_softmax(-1), 1)
