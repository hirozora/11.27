"""Forecasts on the unknown-time clock. All forward inputs are visible at the query."""

import torch
from torch import nn
from torch.nn import functional as F

from build import VOCAB
from encoder_pilot import HistoryEncoder
from train_marked import MarkedActor

BOUNDS = (0.0, 2.0, 5.0, 10.0, 20.0, 60.0)
WIDTH = 32
VOCAB_SIZE = 1 + 2 * len(VOCAB["sub_event_name"])


def time_bin(seconds):
    return torch.bucketize(
        seconds.contiguous(), seconds.new_tensor(BOUNDS[1:]), right=True
    )


def exposure(seconds):
    left = seconds.new_tensor(BOUNDS)
    return (
        (seconds[..., None] - left)
        .clamp_min(0)
        .minimum(seconds.new_tensor([2.0, 3.0, 5.0, 10.0, 40.0, torch.inf]))
    )


def time_distribution(rate, horizon):
    """Mass before the administrative cutoff, conditional on a subsequent event."""
    integrated = rate * exposure(horizon)
    prior = torch.stack([integrated[:, :k].sum(1) for k in range(len(BOUNDS))], 1)
    mass = (-prior).exp() * (-torch.expm1(-integrated))
    return mass / mass.sum(-1, keepdim=True)


def latest_state(encoder, d, actor):
    h = encoder(d["token"].long(), d["area"].long(), d["age"], d["rank"].long(), actor)
    last = d["rank"] == d["rank"][:, -1:]
    return (last[..., None] * h).sum(1) / last.sum(1, keepdim=True), h


class Upstream(nn.Module):
    def __init__(self):
        super().__init__()
        self.clock = HistoryEncoder("tgat_dense", VOCAB_SIZE, WIDTH)
        self.rate = nn.Linear(WIDTH + 3, 6)
        self.participant = MarkedActor()
        self.bin = nn.Embedding(6, 64)
        self.condition = nn.Linear(64, 64)
        self.register_buffer("scale", torch.tensor([2.0, 3.0, 5.0, 10.0, 40.0, 60.0]))

    def forward(self, d):
        state, _ = latest_state(self.clock, d, d["actor"])
        rate = (
            F.softplus(self.rate(torch.cat((state, d["context"]), 1))) + 1e-6
        ) / self.scale
        b = torch.arange(len(rate), device=rate.device)
        actor_inputs = dict(
            d,
            age=torch.log1p(d["age"]) / 8,
            wzone=d["area"],
            role=F.one_hot(d["group"], 8).float(),
            mask=d["roster"] > 0,
        )
        base, h = self.participant(actor_inputs, b, True, True)
        latent = torch.tanh(self.condition(h)[:, None] + self.bin.weight[None, :, None])
        actor = base[:, None] + self.participant.actor(latent).squeeze(-1)
        zone = self.participant.area(latent + h[:, None])
        return rate, actor, zone

    @staticmethod
    def terms(prediction, d):
        rate, actor, zone = prediction
        b = torch.arange(len(rate), device=rate.device)
        k = time_bin(d["wait"])
        clock = (rate * exposure(d["wait"])).sum(1) - d["observed"] * rate[b, k].log()
        valid = d["slot"] >= 0
        position = valid & (d["zone"] >= 0)
        person_loss = F.cross_entropy(
            actor[valid, k[valid]], d["slot"][valid], reduction="sum"
        )
        zone_loss = F.cross_entropy(
            zone[b[position], k[position], d["slot"][position]],
            d["zone"][position],
            reduction="sum",
        )
        return clock.sum(), person_loss, zone_loss, valid.sum(), position.sum()

    @staticmethod
    def probabilities(prediction, d):
        rate, actor, zone = prediction
        pi = time_distribution(rate, d["horizon"])
        joint = actor.softmax(2)[..., None] * zone.softmax(3)
        return pi, joint


def uniform_in_role(q, group, mask):
    same = (
        (group[:, :, None] == group[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    )
    weights = same / same.sum(-1, keepdim=True).clamp_min(1)
    return torch.einsum("bij,bkjz->bkiz", weights, q)


OUR_ARMS = ("player", "role", "constant", "anonymous", "pilot", "uniform")


class EventForecast(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.encoder = HistoryEncoder("tgat_dense", VOCAB_SIZE, WIDTH)
        self.clock = nn.Linear(3, WIDTH)
        self.bin = nn.Embedding(6, WIDTH)
        self.role = nn.Embedding(8, WIDTH)
        self.zone = nn.Embedding(9, WIDTH)
        self.base = nn.Linear(WIDTH, 13)
        self.gate = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        if arm == "anonymous":
            self.zone_prob = nn.Linear(WIDTH, 9)
        if arm == "pilot":
            self.project = nn.Linear(13, WIDTH)
            self.person = nn.Linear(WIDTH, WIDTH, bias=False)
            self.output = nn.Sequential(
                nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 13)
            )

    def forward(self, d):
        arm = self.arm
        actor = torch.zeros_like(d["actor"]) if arm == "anonymous" else d["actor"]
        context, steps = latest_state(self.encoder, d, actor)
        context = context + self.clock(d["context"])
        temporal = context[:, None] + self.bin.weight
        q = d["joint"]
        if arm == "anonymous":
            spatial = self.zone_prob(temporal).softmax(-1)
            branches = self.base(torch.tanh(temporal[:, :, None] + self.zone.weight))
            logits = (spatial[..., None] * branches).sum(2)
            condition = branches[:, :, None].expand(-1, -1, 11, -1, -1)
        elif arm == "pilot":
            marked = (actor[:, None] == d["roster"][:, :, None]) & (actor[:, None] > 0)
            weight = marked * torch.exp(-d["age"][:, None] / 30)
            person = (weight / weight.sum(2, keepdim=True).clamp_min(1e-8)) @ steps
            candidate = torch.tanh(
                self.person(person)[:, :, None]
                + self.zone.weight
                + self.project(d["profile"])
            )
            pooled = torch.einsum("bkiz,bizd->bkd", q, candidate)
            logits = self.output(
                torch.cat(
                    (context[:, None].expand_as(pooled), pooled + self.bin.weight), -1
                )
            )
            condition = None
        else:
            h = torch.tanh(
                temporal[:, :, None, None]
                + self.role(d["group"])[:, None, :, None]
                + self.zone.weight
            )
            condition = self.base(h)
            if arm != "role":
                gate = 1.0 if arm == "constant" else 2 * self.gate(h).sigmoid()
                condition = (
                    condition + gate * (d["profile"] - d["role_profile"])[:, None]
                )
            if arm == "uniform":
                q = uniform_in_role(q, d["group"], d["roster"] > 0)
            logits = (q[..., None] * condition).sum((2, 3))
        probability = (d["pi"][..., None] * logits.softmax(-1)).sum(1)
        return probability.clamp_min(1e-30).log(), condition


def event_loss(lp, condition, d):
    loss = F.nll_loss(lp, d["action"])
    valid = (d["zone"] >= 0) & (d["slot"] >= 0)
    if condition is not None and valid.any():
        b = torch.where(valid)[0]
        chosen = condition[b, time_bin(d["wait"][b]), d["slot"][b], d["zone"][b]]
        loss = loss + 0.25 * F.cross_entropy(chosen, d["action"][b])
    return loss
