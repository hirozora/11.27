"""Fixed-budget internal fits and weight/conditional probability replays."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from formal_data import SEEDS
from spatial_relation import MODES
from structured_model import INPUTS, Structured
from train_spatial import dataset
from train_structured_dev import fit, load_net

VIEWS = ("main", "lag")
EPOCHS = {"main": (116, 112, 116), "lag": (116, 112, 112)}


def paths(a):
    epoch = EPOCHS[a.view][SEEDS.index(a.seed)]
    archive = a.archive / a.view / f"team_joint_{a.seed}"
    selected = json.loads((archive / "selection.json").read_text())
    assert (selected["recipe"], selected["epoch"]) == (3, epoch)
    return epoch, archive / "search" / f"r3_e{epoch}.pt", a.out / a.view / str(a.seed)


def train(a):
    epoch, _, root = paths(a)
    dest = root / a.mode
    dest.mkdir(parents=True)
    games = dataset(a, 88, 199)
    start = monotonic()
    net, _ = fit(
        "team_joint",
        a.seed,
        games,
        3,
        epoch,
        dest,
        [epoch],
        spatial=True,
        relation=a.mode,
    )
    info = dict(
        epochs=epoch,
        parameters=sum(p.numel() for p in net.parameters()),
        seconds_per_epoch=(monotonic() - start) / epoch,
    )
    (dest / "fit.json").write_text(json.dumps(info, indent=2))
    print(a.view, a.seed, a.mode, info, flush=True)


@torch.no_grad()
def replay(a):
    epoch, archived, root = paths(a)
    games = dataset(a, 199, 266)
    nets = {"anchor": load_net("team_joint", archived, a.device, spatial=True)}
    for mode in MODES:
        net = Structured("team_joint", spatial=True, relation=mode).to(a.device)
        net.load_state_dict(
            torch.load(
                root / mode / f"r3_e{epoch}.pt",
                map_location=a.device,
                weights_only=True,
            )
        )
        nets[mode] = net.eval()
    rows = np.flatnonzero(games.data["action"] >= 0)
    out = {}
    for index in range(0, len(rows), 256):
        d = games.batch(rows[index : index + 256])
        fields = {k: d[k] for k in (*INPUTS, "offset")}
        parts = {}
        for name, net in nets.items():
            lp, (_, w, r, _, _) = net(fields)
            norm = torch.einsum("bkiz,bkize->be", w, r)
            torch.testing.assert_close(lp.exp(), norm)
            z = w.sum((1, 2))
            torch.testing.assert_close(z.sum(1), torch.ones_like(z[:, 0]))
            out.setdefault(name, []).append(lp.cpu().numpy())
            out.setdefault(name + "_zone", []).append(z.cpu().numpy())
            parts[name] = (w, r)
        for ref in ("anchor", "center"):
            for left, right in ((ref, "both"), ("both", ref)):
                p = torch.einsum("bkiz,bkize->be", parts[left][0], parts[right][1])
                out.setdefault(left + "_w_" + right, []).append(
                    p.clamp_min(1e-30).log().cpu().numpy()
                )
    keys = {
        k: games.data[k][rows]
        for k in ("team", "period", "sec", "target_id", "action", "zone")
    }
    np.savez(
        root / "internal.npz",
        match=games.match[rows],
        **keys,
        **{k: np.concatenate(v) for k, v in out.items()},
    )
    print("replayed", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "archive", "events", "formal"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--view", required=True, choices=VIEWS)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--device", required=True)
    parser.add_argument("--mode", required=True, choices=(*MODES, "replay"))
    args = parser.parse_args()
    (replay if args.mode == "replay" else train)(args)
