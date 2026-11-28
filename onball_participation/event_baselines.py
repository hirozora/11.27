"""Task adaptations of the three football encoders on our target-blind event window."""

import json

import torch
from torch import nn
from torch.nn import functional as F

from build import K, RELEASE, VOCAB


FAMILIES = ("seq2event", "nmstpp", "lem")
ENCODER_CONFIG = RELEASE / "configs/actor_baselines/england.json"


class EventBaseline(nn.Module):
    def __init__(self, family, classes, arm):
        super().__init__()
        from actor_baselines import LEMHistory, NMSTPPHistory, Seq2EventHistory

        if family not in FAMILIES:
            raise ValueError(f"Unknown encoder {family}")
        self.family = family
        cfg = json.loads(ENCODER_CONFIG.read_text())["encoders"][family]
        tokens = 1 + 2 * len(VOCAB["sub_event_name"])
        if family == "seq2event":
            self.history = Seq2EventHistory(cfg)
            self.history.emb = nn.Embedding(
                tokens, cfg["action_embedding"], padding_idx=0, scale_grad_by_freq=True
            )
            # Ten historical zone codes (including unknown) and elapsed time.
            self.history.lin0 = nn.Linear(11, cfg["continuous_embedding"])
        elif family == "nmstpp":
            self.history = NMSTPPHistory(cfg)
            self.history.emb_act = nn.Embedding(tokens, 5, padding_idx=0, scale_grad_by_freq=True)
            self.history.emb_zone = nn.Embedding(11, 20, padding_idx=0, scale_grad_by_freq=True)
            self.history.lin0 = nn.Linear(1, 6)
            self.next_zone = nn.Linear(self.history.out_width + 3, 9)
        else:
            self.history = LEMHistory(cfg)
            self.event = nn.Embedding(tokens, 8, padding_idx=0)
            self.zone = nn.Embedding(10, 4)
            self.history.model[0] = nn.Linear(3 + K * (8 + 4 + 1), cfg["hidden_sizes"][0])
        width = self.history.out_width
        if family != "lem":
            width += 3  # Known period, clock and length of the visible own-team sequence.
        if family == "nmstpp":
            width += 9  # The action decoder receives the model's predicted zone distribution.
        self.action = nn.Linear(width, classes)
        if arm in ("zone", "role", "personal"):
            self.area = nn.Embedding(9, classes)
            nn.init.zeros_(self.area.weight)
        if arm in ("role", "personal"):
            self.profile = nn.Linear(13, classes, bias=False)
            nn.init.zeros_(self.profile.weight)

    def forward(self, d, rows):
        tokens = d["token"][rows].long()
        zones = d["wzone"][rows].long()
        age = d["age"][rows, :, None].float()
        context = d["context"][rows]
        valid = tokens != 0
        if self.family == "lem":
            fields = torch.cat((self.event(tokens), self.zone(zones), age), dim=-1)
            # LEM orders the tabular rows from most recent to oldest.
            history = (fields * valid[..., None]).flip(1).flatten(1)
            h = self.history({"tabular": torch.cat((context, history), dim=1)})
            return self.action(h), None

        if self.family == "seq2event":
            continuous = torch.cat((F.one_hot(zones, 10).float(), age), dim=-1)
            batch = {"actions": tokens, "continuous": continuous, "valid": valid}
        else:
            batch = {"actions": tokens, "zones": zones + 1, "continuous": age, "valid": valid}
        h = torch.cat((self.history(batch), context), dim=1)
        if self.family == "nmstpp":
            zone_logits = self.next_zone(h)
            features = torch.cat((h, zone_logits.softmax(-1)), dim=1)
            return self.action(features), zone_logits
        return self.action(h), None

    def context_logits(self, d, rows):
        return self(d, rows)[0]
