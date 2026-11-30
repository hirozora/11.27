"""Score time and participation on all development queries before evaluating event-head gains."""

from pathlib import Path
import numpy as np
import torch
from formal_data import Games, HISTORY
from formal_model import time_bin, Upstream, exposure


@torch.no_grad()
def upstream_report(data, weights, device):
    net = Upstream().to(device).eval()
    net.load_state_dict(torch.load(weights / "upstream266.pt", map_location=device))
    g = Games(data, 266, 323, HISTORY).prepare([266], device)
    counts = np.zeros(6)
    totals = np.zeros(6)
    for j in range(0, len(g.match), 256):
        d = g.batch(slice(j, j + 256))
        b = torch.arange(len(d["wait"]), device=device)
        prediction = net(d)
        pi, q = net.probabilities(prediction, d)
        rate = prediction[0]
        k = time_bin(d["wait"])
        nll = (rate * exposure(d["wait"])).sum(1) - d["observed"] * rate[b, k].log()
        marginal = (pi[:, :, None, None] * q).sum(1)
        p = marginal.sum(-1)
        z = marginal.sum(1)
        person = d["slot"] >= 0
        area = d["zone"] >= 0
        seen = d["observed"]
        terms = [
            nll,
            -pi[b[seen], k[seen]].clamp_min(1e-30).log(),
            -p[b[person], d["slot"][person]].clamp_min(1e-30).log(),
            p[person].argmax(1) == d["slot"][person],
            -z[b[area], d["zone"][area]].clamp_min(1e-30).log(),
            z[area].argmax(1) == d["zone"][area],
        ]
        totals += [t.sum().item() for t in terms]
        counts += [t.numel() for t in terms]
    return dict(
        zip(
            (
                "censored_time_nll",
                "observed_bin_nll",
                "actor_nll",
                "actor_top1",
                "zone9_nll",
                "zone9_top1",
            ),
            (totals / counts).tolist(),
        ),
        queries=int(counts[0]),
        observed=int(counts[1]),
        actor_labels=int(counts[2]),
        zone_labels=int(counts[4]),
    )


if __name__ == "__main__":
    import argparse
    import json
    from formal_data import SEEDS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    report = {}
    for track in ("native", "equal"):
        for view in ("main", "lag"):
            for seed in SEEDS:
                run = a.root / "runs" / track / view / f"upstream_{seed}"
                report[f"{track}/{view}/{seed}"] = upstream_report(
                    a.root / track / view, run, a.device
                )
    (a.root / "participation_time.json").write_text(json.dumps(report, indent=2))
