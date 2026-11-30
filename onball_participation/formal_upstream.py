"""Train and freeze the time and participation distributions on strictly earlier matches."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from formal_data import Games, HISTORY
from formal_model import Upstream
from train import deterministic, rotate_orders


def fit(train, valid, epochs, seed):
    deterministic(seed)
    net = Upstream().to(train.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.0001)
    orders = rotate_orders(train.match, seed, epochs, 128)
    curve = []
    for epoch, order in enumerate(orders, 1):
        net.train()
        opt.param_groups[0]["lr"] = 0.0027 * 0.3 ** ((epoch > 96) + (epoch > 108))
        for i in np.array_split(order, np.arange(256, len(order), 256)):
            d = train.batch(i)
            t, a, z, na, nz = net.terms(net(d), d)
            loss = t / len(i) + a / na.clamp_min(1) + z / nz.clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        if valid is not None and epoch % 4 == 0:
            with torch.no_grad():
                net.eval()
                totals = np.zeros(5)
                for j in range(0, len(valid.match), 256):
                    d = valid.batch(slice(j, j + 256))
                    totals += np.array([v.item() for v in net.terms(net(d), d)])
                score = (
                    totals[0] / len(valid.match)
                    + totals[1] / totals[3]
                    + totals[2] / totals[4]
                )
                curve.append((epoch, score))
                print("upstream calibration", epoch, round(score, 5), flush=True)
    return net, curve


def run(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=False)

    def data(start, end, cut):
        return Games(a.data, start, end, HISTORY).prepare([cut], a.device)

    train = data(0, 70, 70)
    valid = data(70, 88, 70)
    _, curve = fit(train, valid, 120, a.seed)
    epochs = min(curve, key=lambda t: t[1])[0]
    del train, valid
    (out / "selection.json").write_text(json.dumps(dict(curve=curve, epoch=epochs)))
    for cutoff, end in ((88, 199), (199, 266), (266, 323)):
        train = data(0, cutoff, cutoff)
        net, _ = fit(train, None, epochs, a.seed)
        del train
        torch.save(net.state_dict(), out / f"upstream{cutoff}.pt")
        net.eval()
        with torch.no_grad():
            for game in range(cutoff, end):
                g = data(game, game + 1, cutoff)
                pi, joint = [], []
                for j in range(0, len(g.match), 256):
                    d = g.batch(slice(j, j + 256))
                    p, q = net.probabilities(net(d), d)
                    assert torch.allclose(
                        q.sum((2, 3)), torch.ones_like(p), atol=2e-6, rtol=0
                    )
                    assert torch.allclose(
                        p.sum(1), torch.ones_like(p[:, 0]), atol=2e-6, rtol=0
                    )
                    assert not (q * (d["roster"][:, None, :, None] == 0)).any()
                    pi.append(p.cpu().numpy())
                    joint.append(q.cpu().numpy())
                np.savez(
                    out / f"{game:03}.npz",
                    pi=np.concatenate(pi),
                    joint=np.concatenate(joint),
                    target_id=g.data["target_id"],
                    sec=g.data["sec"],
                )
        print("exported", cutoff, end, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    run(p.parse_args())
