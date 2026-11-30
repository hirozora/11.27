"""Train fixed-budget comparisons of causal history encoders on identical unknown-time queries."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from build import VOCAB
from encoder_pilot import EventModel, MODELS, OriginalMLP, upstream
from train import deterministic, rotate_orders


def run(a):
    snapshots = set(a.snapshots) | {a.epochs}
    if min(snapshots) < 1 or max(snapshots) > a.epochs:
        raise ValueError("Each scoring epoch must be within the fitting schedule")
    with np.load(a.data) as f:
        source = {k: f[k] for k in ("token", "area", "actor", "roster", "age", "rank", "context", "slot", "zone",
                                    "fold", "wait", "observed", "action", "match")}
    time_p, rates, recency, last_area = upstream(source)
    as_tensor = lambda x: torch.as_tensor(x, device=a.device)
    data = {k: as_tensor(source[k]).long() for k in ("token", "area", "actor", "roster", "rank")}
    target, slot, zone = [as_tensor(source[key]).long() for key in ("action", "slot", "zone")]
    data.update(age=as_tensor(source["age"]), context=as_tensor(source["context"]), time=as_tensor(time_p),
                rates=as_tensor(rates), last_area=as_tensor(last_area).long(), recency=as_tensor(recency).long())
    data["log_age"] = torch.log1p(data["age"].clamp(max=3600)) / 8
    with np.load(a.bank) as bank:
        data["profile"] = as_tensor(bank["profile"])
        data["role_profile"] = as_tensor(bank["role_profile"])
    training = np.flatnonzero((source["fold"] == 1) & (source["action"] >= 0))
    held = np.flatnonzero((source["fold"] == 2) & (source["action"] >= 0))
    evaluation = as_tensor(held)
    vocab = 1 + 2 * len(VOCAB["sub_event_name"])
    a.out.mkdir(exist_ok=True, parents=True)
    for seed in a.seeds:
        orders = as_tensor(training[rotate_orders(source["match"][training], seed, a.epochs, a.per_match)])
        for mode in a.models:
            start = time.monotonic()
            deterministic(seed)
            if mode in ("context", "personal", "personal_branch"):
                net = OriginalMLP(mode)
            else:
                net = EventModel(mode, vocab)
                # Give parameters present in the plain encoder identical starting values.
                torch.manual_seed(seed)
                net.load_state_dict(EventModel("plain", vocab).state_dict(), strict=False)
            net = net.to(a.device)
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.0001)
            for epoch, order in enumerate(orders, 1):
                net.train()
                opt.param_groups[0]["lr"] = a.lr * (0.3 if epoch > .8 * a.epochs else 1)
                for rows in order.split(a.batch):
                    if mode == "personal_branch":
                        logp = net.fit_conditionals(data, rows, slot[rows], zone[rows])
                    else:
                        logp = net(data, rows)
                    loss = F.nll_loss(logp, target[rows])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                    opt.step()
                if epoch not in snapshots:
                    continue
                net.eval()
                with torch.no_grad():
                    sample = evaluation[:16]
                    perm = torch.arange(10, -1, -1, device=a.device)
                    check = {**data, "roster": data["roster"][sample][:, perm], "recency": data["recency"][sample][:, perm]}
                    for key in ("token", "area", "actor", "rank", "age", "time", "last_area", "log_age", "context"):
                        check[key] = data[key][sample]
                    torch.testing.assert_close(net(data, sample), net(check, torch.arange(len(sample), device=a.device)),
                                               atol=2e-5, rtol=1e-5)
                    logp = torch.cat([net(data, ix) for ix in evaluation.split(a.batch)])
                    assert torch.isfinite(logp).all()
                    torch.testing.assert_close(logp.logsumexp(-1), torch.zeros(len(held), device=a.device), atol=2e-6, rtol=0)
                    nll = F.nll_loss(logp, target[evaluation], reduction="none").cpu().numpy()
                    pred = logp.argmax(-1).cpu().numpy().astype(np.int8)
                dest = a.out / f"epoch_{epoch}"
                dest.mkdir(parents=True, exist_ok=True)
                stem = dest / f"{a.data.stem}_{mode}_{seed}"
                np.savez(stem.with_suffix(".npz"), row=held, match=source["match"][held], target=source["action"][held],
                         loss=nll, prediction=pred)
                ledger = dict(view=a.data.stem, mode=mode, seed=seed, epoch=epoch, epochs=a.epochs, per_match=a.per_match,
                              batch=a.batch, lr=a.lr, train_matches=111, parameters=sum(p.numel() for p in net.parameters()),
                              seconds=round(time.monotonic() - start, 2), nll=float(nll.mean()))
                stem.with_suffix(".json").write_text(json.dumps(ledger, indent=2))
                print(ledger, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "bank", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=MODELS, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--snapshots", nargs="+", type=int, default=[12])
    p.add_argument("--per-match", type=int, default=96)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--device", required=True)
    run(p.parse_args())
