"""Prefix audit, initialization equivalence, tie invariance and label isolation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from formal_data import Games
from spatial_relation import MODES
from structured_model import INPUTS, Structured, losses
from structured_train import KEYS
from test_spatial import check
from train_spatial import offsets


def audit(formal, events):
    check(formal, events)
    for view in ("main", "lag"):
        folder = formal / "equal" / view
        g = Games(folder, 199, 200, KEYS).prepare([199], "cpu")
        d = g.batch(slice(0, 32))
        with np.load(folder / "199.npz") as file:
            delta = offsets(
                file["history"][:32],
                file["state"][:32],
                file["token"][:32],
                file["area"][:32],
            )
        d["offset"] = torch.from_numpy(delta)
        d["rate"] = torch.full((32, 6), 0.1)
        inputs = {k: d[k] for k in (*INPUTS, "offset")}
        torch.manual_seed(19)
        anchor = Structured("team_joint", spatial=True)
        original = anchor(inputs)[0].detach()
        for mode in MODES:
            torch.manual_seed(19)
            net = Structured("team_joint", spatial=True, relation=mode)
            geom = net.geometry
            torch.testing.assert_close(net(inputs)[0], original)
            xy, valid = geom.origins(
                torch.tensor([[0, 8, 9]]),
                torch.tensor([[[-0.5, -0.5], [0.5, 0.5], [0.0, 0.0]]]),
            )
            torch.testing.assert_close(
                xy[valid], torch.tensor([[0.0, 0.0], [1.0, 1.0]])
            )
            with torch.no_grad():
                geom.kv.weight.normal_(std=0.1)
                geom.output.weight.normal_(std=0.1)
            lp, parts = net(inputs)
            assert not torch.allclose(lp, original)
            torch.testing.assert_close(lp.exp().sum(-1), torch.ones(32))
            torch.testing.assert_close(parts[1].sum((1, 2, 3)), torch.ones(32))
            changed = dict(
                inputs,
                action=d["action"] + 1,
                zone=d["zone"] + 1,
                label_slot=d["slot"] + 1,
                wait=d["wait"] + 20,
                xy=torch.zeros(32, 2),
            )
            torch.testing.assert_close(net(changed)[0], lp)
            hidden = torch.where(valid[..., None], xy, xy + 40)
            torch.testing.assert_close(
                geom.history_edges(xy, valid), geom.history_edges(hidden, valid)
            )
            for row in range(len(lp)):
                tied = (inputs["rank"][row, 1:] == inputs["rank"][row, :-1]) & (
                    inputs["token"][row, 1:] > 0
                )
                if tied.any():
                    j = int(tied.nonzero()[0])
                    perm = {k: v.clone() for k, v in inputs.items()}
                    for k in (
                        "area",
                        "actor",
                        "offset",
                        "strict",
                        "rank",
                        "age",
                        "token",
                    ):
                        perm[k][row, [j, j + 1]] = inputs[k][row, [j + 1, j]]
                    torch.testing.assert_close(net(perm)[0], lp)
                    break
            else:
                raise AssertionError("expected tied delivered records")
            d["label_slot"] = d["slot"]
            loss = losses(lp, parts, d)[0]
            loss.backward()
            assert all(
                torch.isfinite(p.grad).all()
                for p in net.parameters()
                if p.grad is not None
            )
    print("Four geometry modes passed in both views")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("formal", "events"):
        p.add_argument("--" + field, required=True, type=Path)
    a = p.parse_args()
    audit(a.formal, a.events)
