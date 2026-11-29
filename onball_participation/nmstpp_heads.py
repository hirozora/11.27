"""Fit shared coarse and role direction residuals on NMSTPP's forward predictions."""

import time
from seq2event_fragments import run as fragments
from train_pass_direction_heads import run as direction
from train_seq2event_transfer import arguments, save_json

if __name__ == "__main__":
    a = arguments()
    fragments(a, profile_control=True, fragment_arms=("shared",))
    a.transfer = a.out
    a.out = a.out / "directions"
    start = time.monotonic()
    direction(a, arms=("role",))
    dest = a.out / f"{a.view}_{a.seed}"
    import torch

    weights = torch.load(dest / "role.pt", map_location="cpu", weights_only=True)
    save_json(
        dest / "resources.json",
        dict(
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in weights.values()),
        ),
    )
