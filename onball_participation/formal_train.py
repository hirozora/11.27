"""Internal tuning, chronological refit, and aligned development predictions for one arm."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from formal_data import Games, HISTORY
from formal_model import EventForecast, OUR_ARMS, event_loss
from formal_baselines import ExternalForecast, EXTERNAL
from train import deterministic, rotate_orders

LEARNING_RATES = (0.01, 0.0003, 0.001, 0.0027)


def keys_for(arm):
    keys = list(HISTORY)
    if arm.startswith("seq"):
        keys += ["seq_cat", "seq_cont", "seq_valid", "seq_query", "xy"]
    if arm.startswith("nm"):
        keys += ["nm_cat", "nm_cont", "nm_valid", "nm_query", "nm_area", "zone20"]
    if arm.startswith("lem"):
        keys += ["history", "state", "xy"]
    if arm in ("seq_person", "nm_person"):
        keys += ["local", "suffix", "center", "visible"]
    return keys


def scores(cm):
    n = cm.sum()
    tp = cm.diagonal()
    return float(tp.sum() / n), float(
        (2 * tp / (cm.sum(0) + cm.sum(1)).clip(min=1)).mean()
    )


def prepare(net, train, rows, recipe):
    if not isinstance(net, ExternalForecast) or net.family == "lem":
        return
    f = net.family
    count = 0
    sums = np.zeros(len(net.mean))
    squares = sums.copy()
    for j in range(0, len(rows), 1024):
        i = rows[j : j + 1024]
        x = train.data[f + "_cont"][i][train.data[f + "_valid"][i]].astype("d")
        sums += x.sum(0)
        squares += (x * x).sum(0)
        count += len(x)
    mean = sums / count
    net.mean.copy_(torch.from_numpy(mean))
    net.scale.copy_(
        torch.from_numpy(np.sqrt(np.maximum(squares / count - mean**2, 1e-10)))
    )
    if recipe == 0:
        for key, weight in (("action", net.class_weight), ("zone20", net.zone_weight)):
            if key not in train.data:
                continue
            y = train.data[key][rows]
            counts = np.bincount(y[y >= 0], minlength=len(weight))
            assert counts.min() > 0
            weight.copy_(torch.from_numpy(counts.sum() / (len(weight) * counts)))


@torch.no_grad()
def predict(net, g, temperature=1.0):
    net.eval()
    rows = np.flatnonzero(g.data["action"] >= 0)
    chunks = []
    for j in range(0, len(rows), 256):
        d = g.batch(rows[j : j + 256])
        lp, _ = net(d)
        chunks.append((lp / temperature).log_softmax(-1).cpu().numpy())
    lp = np.concatenate(chunks)
    assert np.isfinite(lp).all()
    return rows, lp


def evaluate(net, g):
    rows, lp = predict(net, g)
    y = g.data["action"][rows]
    loss = -lp[np.arange(len(y)), y]
    game = g.match[rows] - g.match[0]
    by_game = np.bincount(game, weights=loss) / np.bincount(game)
    pred = lp.argmax(1)
    acc, f1 = scores(np.bincount(13 * y + pred, minlength=169).reshape(13, 13))
    return dict(
        nll=float(loss.mean()),
        top1=acc,
        macro=f1,
        games=by_game.tolist(),
        counts=np.bincount(game).tolist(),
    )


def checkpoint_choice(curve, metric):
    best = min(curve, key=lambda r: r["nll"])
    counts = np.array(best["counts"])
    eligible = []
    for r in curve:
        delta = np.array(r["games"]) - best["games"]
        # Paired, match-clustered SE of the difference in query-weighted means.
        residual = counts * (delta - np.average(delta, weights=counts)) / counts.mean()
        se = residual.std(ddof=1) / len(counts) ** 0.5
        if r["nll"] - best["nll"] <= se + 1e-9:
            eligible.append(r)
    return max(eligible, key=lambda r: (r[metric], -r["nll"], -r["epoch"]))


def fit(a, train, valid, recipe, epochs, warm=None, warmup=False, snapshot=()):
    deterministic(a.seed)
    net = (
        EventForecast(a.arm) if a.arm in OUR_ARMS else ExternalForecast(a.arm, a.track)
    ).to(a.device)
    if warm is not None:
        net.load_state_dict(warm)
    rows = np.flatnonzero(train.data["action"] >= 0)
    prepare(net, train, rows, recipe)
    optimizer = torch.optim.Adam if recipe == 0 else torch.optim.AdamW
    lr = 0.001 if warmup else LEARNING_RATES[recipe]
    opt = optimizer(net.parameters(), lr=lr, weight_decay=0 if recipe == 0 else 0.0001)
    orders = rotate_orders(train.match[rows], a.seed, epochs, 128)
    curve = []
    for epoch, order in enumerate(orders, 1):
        net.train()
        if recipe == 0 and a.arm in ("seq_person", "nm_person"):
            net.stage(epoch)
        opt.param_groups[0]["lr"] = lr * (0.3 ** ((epoch > 96) + (epoch > 108)))
        for j in range(0, len(order), 256):
            d = train.batch(rows[order[j : j + 256]])
            if warmup:
                loss = net.warm_loss(d)
            else:
                lp, c = net(d)
                loss = event_loss(lp, c, d) if a.arm in OUR_ARMS else net.loss(lp, c, d)
            if not torch.isfinite(loss):
                raise FloatingPointError((a.arm, epoch, j))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        if valid is not None and epoch % 4 == 0:
            r = evaluate(net, valid) if not warmup else warm_score(net, valid)
            curve.append(dict(r, epoch=epoch, recipe=recipe))
            print(
                a.arm,
                "warm" if warmup else recipe,
                epoch,
                round(r["nll"], 5),
                flush=True,
            )
        if epoch in snapshot:
            torch.save(net.state_dict(), a.out / f"fit_{recipe}_{epoch}.pt")
    return net, curve


@torch.no_grad()
def warm_score(net, g):
    net.eval()
    rows = np.flatnonzero(g.data["action"] >= 0)
    total = 0
    for j in range(0, len(rows), 256):
        i = rows[j : j + 256]
        total += net.warm_loss(g.batch(i)).item() * len(i)
    return dict(nll=total / len(rows))


def select_temp(lp, y):
    # Positive scalar temperature preserves every class decision.
    x = torch.from_numpy(lp)
    labels = torch.from_numpy(y).long()
    return min(
        (2 ** (k / 32) for k in range(-32, 33)),
        key=lambda t: F.cross_entropy(x / t, labels).item(),
    )


def run(a):
    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=False)
    keys = keys_for(a.arm)

    def block(start, end, banks, up=True):
        return Games(
            a.data,
            start,
            end,
            keys,
            (
                a.weights
                if up and (a.arm in OUR_ARMS or a.arm.endswith("_person"))
                else None
            ),
        ).prepare(banks, a.device)

    warm = None
    if a.arm.startswith("lem"):
        early = block(0, 70, [70], False)
        late = block(70, 88, [70], False)
        _, curve = fit(a, early, late, 2, 120, warmup=True)
        del early, late
        epoch = min(curve, key=lambda r: r["nll"])["epoch"]
        warm = fit(a, block(0, 88, [88], False), None, 2, epoch, warmup=True)[
            0
        ].state_dict()
        (a.out / "warm.json").write_text(json.dumps(curve))
    train = block(88, 199, [88])
    cal = block(199, 266, [199])
    curve = []
    for recipe in range(4):
        _, part = fit(a, train, cal, recipe, 120, warm)
        curve.extend(part)
        (a.out / "curve.json").write_text(json.dumps(curve))
    selected = {}
    for metric in ("top1", "macro"):
        r = checkpoint_choice(curve, metric)
        selected[metric] = dict(recipe=r["recipe"], epoch=r["epoch"])
    for recipe, epoch in sorted({(r["recipe"], r["epoch"]) for r in selected.values()}):
        net, _ = fit(a, train, None, recipe, epoch, warm)
        i, lp = predict(net, cal)
        temperature = select_temp(lp, cal.data["action"][i])
        for r in selected.values():
            if (r["recipe"], r["epoch"]) == (recipe, epoch):
                r["temperature"] = temperature
    del train, cal
    (a.out / "selection.json").write_text(json.dumps(selected, indent=2))
    train = block(88, 266, [88, 199])
    dev = block(266, 323, [266])
    for recipe, epoch in sorted({(r["recipe"], r["epoch"]) for r in selected.values()}):
        net, _ = fit(a, train, None, recipe, epoch, warm, snapshot=[epoch])
        for metric, r in selected.items():
            if (r["recipe"], r["epoch"]) != (recipe, epoch):
                continue
            i, lp = predict(net, dev, r["temperature"])
            np.savez(
                a.out / f"dev_{metric}.npz",
                logp=lp,
                match=dev.match[i],
                **{
                    k: dev.data[k][i]
                    for k in (
                        "action",
                        "target_id",
                        "sec",
                        "team",
                        "period",
                        "slot",
                        "zone",
                        "wait",
                    )
                },
            )
    (a.out / "cost.json").write_text(
        json.dumps(
            dict(
                event_parameters=sum(p.numel() for p in net.parameters()),
                elapsed_seconds=time.monotonic() - started,
                device=torch.cuda.get_device_name(a.device),
            ),
            indent=2,
        )
    )
    print(a.arm, a.seed, "development predictions saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--track", choices=["native", "equal"], required=True)
    p.add_argument("--arm", choices=(*OUR_ARMS, *EXTERNAL), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    run(p.parse_args())
