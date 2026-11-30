"""Task adaptations of the repository baseline families, with fixed participation weights."""

import torch
from torch import nn
from torch.nn import functional as F
from build import VOCAB
from train_seq2event_transfer import Forecast as Seq2Event
from train_nmstpp_transfer import Forecast as NMSTPP
from train_fragments import FragmentHead
from train_pass_direction_heads import DirectionHead, context as direction_context
from train_lem_transfer import LEM

EXTERNAL = ("seq", "seq_person", "nm", "nm_person", "lem", "lem_person")
PASS = (0, 10, 11, 12)


class ExternalForecast(nn.Module):
    def __init__(self, arm, track):
        super().__init__()
        self.arm, self.track = arm, track
        self.family = arm.split("_")[0]
        self.personal = arm.endswith("_person")
        self.net = {
            "seq": lambda: Seq2Event(self.personal),
            "nm": lambda: NMSTPP(self.personal),
            "lem": LEM,
        }[self.family]()
        if self.family == "nm":
            self.time = nn.Linear(36, 1)
            self.net.region[0] = nn.Linear(37, 36)
            self.net.action[0] = nn.Linear(57, 56)
        if self.family != "lem":
            width = 10 if self.family == "seq" else 6
            self.register_buffer("mean", torch.zeros(width))
            self.register_buffer("scale", torch.ones(width))
            if self.personal:
                self.fragment = FragmentHead(transfer=True)
                self.direction = DirectionHead(
                    3 * (1 + 2 * len(VOCAB["sub_event_name"]) + 12) + 3
                )
        self.register_buffer("class_weight", torch.ones(13))
        self.register_buffer("zone_weight", torch.ones(20))

    def stage(self, epoch):
        """Original transfer order within the common 120-epoch budget of recipe zero."""
        phase = 0 if epoch <= 60 else 1 if epoch <= 92 else 2
        self.requires_grad_(False)
        self.eval()
        if phase == 0:
            self.net.requires_grad_(True).train()
            if self.family == "nm":
                self.time.requires_grad_(True).train()
        elif phase == 1:
            self.fragment.requires_grad_(True).train()
        else:
            self.direction.requires_grad_(True).train()

    def table(self, d):
        h = d["history"].float()
        if self.track == "native" and not self.personal:
            h = h.clone()
            h[:, 3:] = -1
        return torch.cat((d["state"], h.flatten(1)), 1)

    def warm_loss(self, d):
        x = self.table(d)
        losses = []
        for field, truth in enumerate(
            (d["action"], d["xy"][:, 0].long(), d["xy"][:, 1].long())
        ):
            raw = self.net(x, "warm")
            loss = F.binary_cross_entropy_with_logits(
                raw, F.one_hot(truth.clamp_min(0), 101).float(), reduction="none"
            )
            losses.append(loss.mean(-1) * (truth >= 0))
            x = x.clone()
            x[:, field + 1] = truth.float()
        return (sum(losses) / (1 + 2 * (d["xy"] >= 0).all(1))).mean()

    def forward(self, d):
        q = (d["pi"][:, :, None, None] * d["joint"]).sum(1) if self.personal else None
        b = torch.arange(len(d["context"]), device=d["context"].device)
        if self.family == "lem":
            x = self.table(d)
            if not self.personal:
                return self.net(x, "B"), {}
            features = torch.cat(
                (
                    F.one_hot(d["group"], 8)[:, :, None].expand(-1, -1, 9, -1),
                    torch.eye(9, device=x.device).expand(len(x), 11, -1, -1),
                    d["profile"],
                    d["hist"].float()[:, :, None].expand(-1, -1, 9, -1),
                    q[..., None],
                ),
                -1,
            )
            return self.net(x, "C", features.flatten(1, 2), q.flatten(1)), {}
        f = self.family
        inp = dict(
            cat=d[f + "_cat"],
            cont=(d[f + "_cont"] - self.mean) / self.scale,
            valid=d[f + "_valid"],
            query=d[f + "_query"],
        )
        if f == "seq":
            logits, xy = self.net(inp, b)
            aux = dict(xy=xy)
        else:
            h = self.net.encoder(
                dict(
                    actions=inp["cat"],
                    zones=d["nm_area"],
                    continuous=inp["cont"],
                    valid=inp["valid"],
                )
            )
            h = torch.cat((h, inp["query"]), 1)
            dt = F.softplus(self.time(h))
            h = torch.cat((h, dt), 1)
            region = self.net.region(h)
            logits = self.net.action(torch.cat((region, h), 1))
            aux = dict(region=region, dt=dt[:, 0])
        if not self.personal:
            return logits.log_softmax(-1), aux
        branch = (
            logits[:, None, None]
            + self.net.area.weight
            + self.net.profile(d["profile"])
        )
        local = dict(d, wzone=d["area"], seconds=d["age"], logits=branch)
        branch = self.fragment(local, b, False, shared=True)
        # Redistribute the total simple-pass probability over its four directions.
        g = self.direction
        ctx = g.context(direction_context(local, d["context"]))
        direction_hist = d["direction"] if f == "seq" else d["role_direction"]
        delta = g.out(
            F.gelu(
                ctx[:, None, None]
                + g.group(d["group"])[:, :, None]
                + g.zone.weight
                + g.hist(direction_hist)
            )
        )
        logp = branch.log_softmax(-1)
        passes = logp[..., list(PASS)]
        updated = logp.clone()
        updated[..., list(PASS)] = passes.logsumexp(-1, keepdim=True) + (
            passes + delta
        ).log_softmax(-1)
        p = (q[..., None] * updated.exp()).sum((1, 2))
        aux["branch"] = updated
        return p.clamp_min(1e-30).log(), aux

    def loss(self, lp, aux, d):
        action = d["action"]
        if "branch" in aux:
            ok = (d["slot"] >= 0) & (d["zone"] >= 0)
            b = torch.arange(len(lp), device=lp.device)
            lp = torch.where(
                ok[:, None],
                aux["branch"][b, d["slot"].clamp_min(0), d["zone"].clamp_min(0)],
                lp,
            )
        ce = F.nll_loss(lp, action, weight=self.class_weight, reduction="none").mean()
        if self.family == "seq":
            use = (d["xy"] >= 0).all(1) & (d["seq_cat"][:, -1] != 1)
            error = aux["xy"][use] - d["xy"][use] / 100
            return 5 * ce + error.norm() / max(1, error.numel()) ** 0.5
        if self.family == "nm":
            valid = d["zone20"] >= 0
            region = F.cross_entropy(
                aux["region"][valid],
                d["zone20"][valid].long(),
                weight=self.zone_weight,
                reduction="sum",
            ) / valid.sum().clamp_min(1)
            # Predict log1p seconds to avoid scaling the spatial/action terms in seconds.
            time = F.mse_loss(aux["dt"], torch.log1p(d["wait"]))
            return ce + region + time
        return ce
