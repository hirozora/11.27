"""Candidate-owned evidence and two normalizations of the same event scores."""
import torch
from torch import nn
from torch.nn import functional as F
from spatial_relation import SpatialRelation
from formal_model import BOUNDS, EventForecast, WIDTH, exposure, time_bin

ARMS = ("team_factor", "person_factor", "team_joint", "person_joint")
INPUTS = ("token", "area", "rank", "age", "actor", "roster", "context", "group",
          "profile", "role_profile", "strict", "rate", "horizon")


class ProbabilityAnchor(EventForecast):
    def __init__(self):
        super().__init__("player")

    def forward(self, d):
        _, scores = super().forward(d)
        prob = torch.einsum("bk,bkiz,bkize->be", d["pi"], d["joint"], scores.softmax(-1))
        return prob.clamp_min(1e-30).log(), scores


def clock_terms(rate, horizon):
    # Conditional within-bin density is truncated exponential in the finite bins.
    left = rate.new_tensor(BOUNDS)
    widths = left.diff()
    full = rate[:, :-1] * widths
    prior = torch.stack([full[:, :k].sum(1) for k in range(6)], dim=1)
    normalizer = F.pad(-torch.expm1(-full), (0, 1), value=1.)
    seen = exposure(horizon)
    before = -torch.expm1(-rate * seen) / normalizer
    # Compute survival directly to avoid subtracting nearly equal probabilities.
    rest = (widths - seen[:, :-1]).clamp_min(0)
    after = torch.exp(-rate * seen) * F.pad(-torch.expm1(-rate[:, :-1] * rest), (0, 1), value=1.) / normalizer
    return normalizer.log() - prior, before, after, rate.log() - normalizer.log()


class Structured(EventForecast):
    def __init__(self, arm, *, personal_profile=True, spatial=False, relation=None):
        assert arm in ARMS
        super().__init__("player")
        self.arm = arm
        self.personal_profile = personal_profile
        self.direction = nn.Embedding(5, WIDTH, padding_idx=0)
        self.read = nn.Linear(WIDTH, 1)
        self.part = nn.Linear(WIDTH, 1)
        self.person = nn.Linear(WIDTH, WIDTH, bias=False)
        self.coeff = nn.Linear(WIDTH, 4, bias=False)
        self.pattern = nn.Parameter(torch.zeros(4, 9, 13))
        self.spatial = nn.Linear(2, WIDTH, bias=False) if spatial else None
        if spatial:
            nn.init.zeros_(self.spatial.weight)
        assert relation is None or spatial
        self.geometry = SpatialRelation(WIDTH, relation) if relation is not None else None

    def forward(self, d):
        extra = self.direction(d["strict"].long())
        if self.spatial is not None:
            extra = extra + self.spatial(d["offset"])
        edges = None
        if self.geometry is not None:
            xy, valid_xy = self.geometry.origins(d["area"], d["offset"])
            edges = self.geometry.history_edges(xy, valid_xy)
        steps = self.encoder(d["token"].long(), d["area"].long(), d["age"], d["rank"].long(),
                             d["actor"], extra, self.geometry, edges)
        latest = d["rank"] == d["rank"][:, -1:]
        scene = (latest[..., None] * steps).sum(1) / latest.sum(1, keepdim=True)
        scene = scene + self.clock(d["context"])
        roster = d["roster"]
        own = (roster[:, :, None] == d["actor"][:, None]) & (roster[:, :, None] > 0) & (d["token"][:, None] > 0)
        score = self.read(steps).squeeze(-1)[:, None]

        def pool(mask):
            weights = score.masked_fill(~mask, -1e9).softmax(-1) * mask
            return weights @ steps

        n = own.sum(2, keepdim=True)
        strength = n / (n + 2.)
        personal = strength * pool(own)
        action_state = personal if self.arm.startswith("person") else strength * pool(own.any(1, keepdim=True))
        personal = F.pad(personal, (0, 0, 0, 1))
        action_state = F.pad(action_state, (0, 0, 0, 1))
        group = F.pad(d["group"], (0, 1), value=self.role.num_embeddings - 1)
        base = (scene[:, None, None, None] + self.bin.weight[None, :, None, None]
                + self.role(group)[:, None, :, None] + self.zone.weight)
        if self.geometry is not None:
            summary = self.geometry.read_zones(scene, self.zone.weight, steps, xy, valid_xy, d["token"] > 0)
            base = base + summary[:, None, None]
        a = self.part((base + self.person(personal)[:, None, :, None]).tanh()).squeeze(-1)
        valid = F.pad(roster > 0, (0, 1), value=True)
        time_mass, before, after, density = clock_terms(d["rate"], d["horizon"])
        a = (a + time_mass[:, :, None, None]).masked_fill(~valid[:, None, :, None], -torch.inf)
        h = base.tanh()
        profile = F.pad(d["profile"] - d["role_profile"], (0, 0, 0, 0, 0, 1))
        if not self.personal_profile:
            profile = torch.zeros_like(profile)
        b = self.base(h) + 2 * self.gate(h).sigmoid() * profile[:, None]
        b = b + torch.einsum("bim,mze->bize", self.coeff(action_state), self.pattern)[:, None]
        conditional = b.softmax(-1)
        if self.arm.endswith("joint"):
            a = a + b.logsumexp(-1)
        mass = a.flatten(1).softmax(1).reshape_as(a)
        censored = (mass.sum((2, 3)) * after).sum(1)
        within = mass * before[:, :, None, None]
        weights = within / within.sum((1, 2, 3), keepdim=True)
        p = torch.einsum("bkiz,bkize->be", weights, conditional)
        return p.clamp_min(1e-30).log(), (mass, weights, conditional, censored, density)


def losses(lp, parts, d):
    mass, _, conditional, censored, density = parts
    row = torch.arange(len(lp), device=lp.device)
    k = time_bin(d["wait"])
    person, zone, action = d["label_slot"], d["zone"], d["action"]
    person_mask = (person[:, None] < 0) | (person[:, None] == torch.arange(mass.size(2), device=lp.device))
    zone_mask = (zone[:, None] < 0) | (zone[:, None] == torch.arange(9, device=lp.device))
    compatible = person_mask[:, :, None] & zone_mask[:, None, :]
    branch = conditional[row, k, :, :, action.clamp_min(0)]
    mark_mass = mass[row, k] * compatible
    prob = (mark_mass * torch.where(action[:, None, None] >= 0, branch, 1.)).sum((1, 2))
    offset = d["wait"] - lp.new_tensor(BOUNDS)[k]
    log_density = density[row, k] - d["rate"][row, k] * offset
    observed = torch.where(d["observed"], prob.clamp_min(1e-30).log() + log_density,
                           censored.clamp_min(1e-30).log())
    event = -lp[row, action.clamp_min(0)] * (action >= 0)
    person_zone = -(mark_mass.sum((1, 2)) / mass[row, k].sum((1, 2)).clamp_min(1e-30)).clamp_min(1e-30).log()
    return .75 * event.mean() - .25 * observed.mean(), event, person_zone
