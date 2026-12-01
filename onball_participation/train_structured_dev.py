"""One model, delivery view and seed for the locked development comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from formal_data import SEEDS
from formal_train import (
    LEARNING_RATES,
    checkpoint_choice,
    evaluate,
    predict,
    select_temp,
)
from structured_model import Structured, losses
from structured_train import audit, structured_block
from train import deterministic, rotate_orders

MODELS = ("team_joint", "team_factor", "team_joint_no_profile")
VIEWS = ("main", "lag")


def model(name, device, *, spatial=False, relation=None):
    assert name in MODELS
    return Structured(
        "team_factor" if name == "team_factor" else "team_joint",
        personal_profile=name != "team_joint_no_profile", spatial=spatial, relation=relation,
    ).to(device)


def fit(name, seed, train, recipe, epochs, directory, snapshots, valid=None, *, spatial=False, relation=None):
    deterministic(seed)
    net = model(name, train.device, spatial=spatial, relation=relation)
    lr = LEARNING_RATES[recipe]
    optimizer = torch.optim.Adam if recipe == 0 else torch.optim.AdamW
    opt = optimizer(net.parameters(), lr=lr, weight_decay=0 if recipe == 0 else 0.0001)
    curve = []
    for epoch, order in enumerate(rotate_orders(train.match, seed, epochs, 128), 1):
        net.train()
        opt.param_groups[0]["lr"] = lr * 0.3 ** ((epoch > 96) + (epoch > 108))
        for j in range(0, len(order), 256):
            d = train.batch(order[j : j + 256])
            lp, parts = net(d)
            loss = losses(lp, parts, d)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
        if valid is not None and epoch % 4 == 0:
            score = evaluate(net, valid)
            curve.append(dict(recipe=recipe, epoch=epoch, **score))
            print(directory.name, name, seed, recipe, epoch, score["nll"], flush=True)
        if epoch in snapshots:
            torch.save(net.state_dict(), directory / f"r{recipe}_e{epoch}.pt")
    return net, curve


def load_net(name, path, device, *, spatial=False):
    net = model(name, device, spatial=spatial)
    net.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    return net.eval()


def save_forecasts(net, dev, temperature, path):
    rows, raw = predict(net, dev)
    lp = F.log_softmax(torch.from_numpy(raw) / temperature, dim=1).numpy()
    np.testing.assert_array_equal(raw.argmax(1), lp.argmax(1))
    np.savez(
        path,
        logp=lp,
        raw=raw,
        match=dev.match[rows],
        **{
            k: dev.data[k][rows]
            for k in ("action", "team", "period", "sec", "target_id")
        },
    )


def select_model(arm, seed, train, valid, dest, reused_curve, reused_last, *, spatial=False, start_recipe=0):
    search = dest / "search"
    epochs = range(4, 121, 4)
    if start_recipe:
        curve = json.loads((dest / "curve.json").read_text())
        expected = [(r, e) for r in range(start_recipe) for e in epochs]
        assert [(r["recipe"], r["epoch"]) for r in curve] == expected
        assert search.is_dir() and not (dest / "selection.json").exists()
    else:
        search.mkdir(parents=True, exist_ok=False)
        curve = []
    for recipe in range(start_recipe, 4):
        if recipe == 2 and reused_curve is not None:
            rows = json.loads(reused_curve.read_text())
            assert [r["epoch"] for r in rows] == list(range(4, 121, 4))
            assert all(r.get("recipe", 2) == 2 for r in rows)
            curve.extend({"recipe": 2, **r} for r in rows)
        else:
            _, rows = fit(
                arm, seed, train, recipe, 120, search, range(4, 121, 4), valid, spatial=spatial
            )
            curve.extend(rows)
        (dest / "curve.json").write_text(json.dumps(curve))
    chosen = checkpoint_choice(curve, "top1")
    recipe, epoch = chosen["recipe"], chosen["epoch"]
    path = search / f"r{recipe}_e{epoch}.pt"
    if reused_curve is not None and recipe == 2:
        if epoch == 120:
            path = reused_last
        else:
            fit(arm, seed, train, recipe, epoch, search, [epoch], spatial=spatial)
    net = load_net(arm, path, train.device, spatial=spatial)
    rows, lp = predict(net, valid)
    labels = valid.data["action"][rows]
    np.testing.assert_allclose(
        -lp[np.arange(len(lp)), labels].mean(), chosen["nll"], rtol=0, atol=2e-6
    )
    temperature = select_temp(lp, labels)
    (dest / "selection.json").write_text(
        json.dumps(
            dict(
                recipe=recipe, epoch=epoch, temperature=temperature, reused_curve=reused_curve is not None
            ),
            indent=2,
        )
    )
    return recipe, epoch, temperature


def refit_model(arm, seed, train, dev, dest, recipe, epoch, temperature, *, fixed, spatial=False):
    final = dest / "refit"
    final.mkdir()
    targets = {recipe: {epoch}}
    if fixed:
        targets.setdefault(2, set()).add(120)
    for index, checkpoints in targets.items():
        fit(arm, seed, train, index, max(checkpoints), final, checkpoints, spatial=spatial)
    net = load_net(arm, final / f"r{recipe}_e{epoch}.pt", train.device, spatial=spatial)
    save_forecasts(net, dev, temperature, dest / "dev_top1.npz")
    if fixed:
        net = load_net(arm, final / "r2_e120.pt", train.device, spatial=spatial)
        save_forecasts(net, dev, 1.0, dest / "dev_fixed.npz")


def run(a):
    dest = a.out / a.view / f"{a.arm}_{a.seed}"

    def data(start, end):
        return structured_block(
            a.formal, a.events, a.view, a.seed, a.device, start, end
        )

    train, valid = data(88, 199), data(199, 266)
    audit(model(a.arm, a.device), valid.batch(slice(0, 64)))
    reuse = a.view == "main" and a.arm in ("team_joint", "team_factor")
    old = a.pilot / f"{a.arm}_{a.seed}"
    recipe, epoch, temperature = select_model(
        a.arm, a.seed, train, valid, dest, old / "curve.json" if reuse else None, old / "final.pt"
    )
    del train, valid
    train, dev = data(88, 266), data(266, 323)
    refit_model(a.arm, a.seed, train, dev, dest, recipe, epoch, temperature, fixed=a.view == "main")
    print("finished", a.view, a.arm, a.seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "pilot", "formal", "events"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--arm", choices=MODELS, required=True)
    p.add_argument("--view", choices=VIEWS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--device", required=True)
    run(p.parse_args())
