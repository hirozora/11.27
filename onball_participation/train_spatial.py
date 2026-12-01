"""Internal 2 x 2 experiment on the precision of delivered historical starts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build import VOCAB
from formal_data import SEEDS
from structured_model import INPUTS
from structured_train import structured_block
from train_structured_dev import fit, load_net


def offsets(history, state, token, area):
    h = history[:, ::-1]
    present = h[..., 1] >= 0
    own = h[..., 0] == state[:, 0, None]
    expected = 1 + h[..., 1] + (~own) * len(VOCAB["sub_event_name"])
    np.testing.assert_array_equal(token, np.where(present, expected, 0))
    xy = h[..., 2:4]
    ok = present & (xy >= 0).all(-1)
    assert ((xy[ok] <= 100).all() and (xy[~ok] == -1).all())
    xy = np.where(own[..., None], xy, 100 - xy).astype(np.int32)
    cell = np.minimum(3 * xy // 100, 2)
    np.testing.assert_array_equal(area, np.where(ok, cell @ [3, 1], 9))
    delta = 3 * xy / 100 - cell - .5
    return np.where(ok[..., None], delta, 0).astype(np.float32)


def dataset(a, start, end):
    g = structured_block(a.formal, a.events, a.view, a.seed, a.device, start, end)
    chunks = []
    for j in range(start, end):
        with np.load(g.folder / f"{j:03}.npz") as f:
            chunks.append(offsets(f["history"], f["state"], f["token"], f["area"]))
    g.data["offset"] = np.concatenate(chunks)
    return g


@torch.no_grad()
def forecasts(coarse, fine, g, directory):
    rows = np.flatnonzero(g.data["action"] >= 0)
    outputs = {key: [] for key in ("coarse", "fine", "coarse_w_fine_actions", "fine_w_coarse_actions")}
    for start in range(0, len(rows), 256):
        ix = rows[start:start + 256]
        batch = g.batch(ix)
        inputs = {k: batch[k] for k in (*INPUTS, "offset")}
        c, (_, cw, cr, _, _) = coarse(inputs)
        f, (_, fw, fr, _, _) = fine(inputs)
        for key, w, r, lp in (("coarse", cw, cr, c), ("fine", fw, fr, f)):
            p = torch.einsum("bkiz,bkize->be", w, r)
            torch.testing.assert_close(p, lp.exp())
            outputs[key].append(lp.cpu().numpy())
        y = batch["action"]
        for key, w, r in (("coarse_w_fine_actions", cw, fr), ("fine_w_coarse_actions", fw, cr)):
            p = torch.einsum("bkiz,bkize->be", w, r)
            outputs[key].append(p.gather(1, y[:, None]).squeeze(1).clamp_min(1e-30).log().cpu().numpy())
    np.savez(directory / "internal.npz", match=g.match[rows],
             **{k: g.data[k][rows] for k in ("team", "period", "sec", "target_id", "action")},
             **{k: np.concatenate(v) for k, v in outputs.items()})


def run(a):
    directory = a.out / f"{a.view}_{a.arm}_{a.seed}"
    directory.mkdir()
    train = dataset(a, 88, 199)
    valid = dataset(a, 199, 266)
    fine, curve = fit(a.arm, a.seed, train, 2, 120, directory, [120], valid, spatial=True)
    (directory / "curve.json").write_text(json.dumps(curve))
    if a.view == "main" and a.arm == "team_joint":
        path = a.pilot / f"{a.arm}_{a.seed}" / "final.pt"
    else:
        path = a.archive / a.view / f"{a.arm}_{a.seed}" / "search/r2_e120.pt"
    forecasts(load_net(a.arm, path, a.device), fine.eval(), valid, directory)
    print("finished", directory, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("formal", "events", "pilot", "archive", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--seed", required=True, choices=SEEDS, type=int)
    p.add_argument("--arm", required=True, choices=("team_joint", "team_joint_no_profile"))
    p.add_argument("--view", required=True, choices=("main", "lag"))
    p.add_argument("--device", required=True)
    run(p.parse_args())
