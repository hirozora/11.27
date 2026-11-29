"""Calibrate native forecasts, fit two matched fragment heads, and export development probabilities."""

import copy
import time
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from build import GROUP_OF, GROUPS, RELEASE
from build_model_data import history
from train_seq2event_transfer import arguments, save_json
from train_fragments import FragmentHead, calibration
from train import deterministic, rotate_orders, lr_at
from train_residual_actions import mix, SCHEDULE


def step_roles(root, prefix, later, match, actors):
    """Resolve each visible actor from static GK metadata and the frozen training prefix."""
    roles = json.loads((root / "model/summary.json").read_text())["roles"]
    matches = pd.read_parquet(root / "model/matches.parquet")
    m = matches[matches.match_id.isin(np.r_[prefix, later])].copy()
    m["block"] = np.where(m.match_id.isin(prefix), "model_train", "model_validation")
    players = json.loads((RELEASE / "data/raw/entities/players.json").read_text())
    goalkeepers = {p["wyId"] for p in players if p["role"]["code2"] == "GK"}
    # The lookup key is the actor already recorded in the visible fragment. An
    # eventual entry in this match's candidate table must never determine its presence.
    by_match = [(mid, np.flatnonzero(match == mid)) for mid in later]
    pairs = pd.DataFrame(
        [(mid, pid) for mid, ix in by_match for pid in np.unique(actors[ix])],
        columns=["match_id", "player_id"],
    )
    h = history(
        pairs,
        pd.read_parquet(
            root / "player_match.parquet", filters=[("match_id", "in", list(prefix))]
        ),
        m,
        roles,
        goalkeepers,
    )
    groups = {
        (r.match_id, r.player_id): GROUPS.index(GROUP_OF[roles[r.prior_role]])
        for r in h.itertuples()
        if r.prior_role >= 0
    }
    out = np.empty_like(actors, dtype=np.uint8)
    for mid, idx in by_match:
        ids, inv = np.unique(actors[idx], return_inverse=True)
        out[idx] = np.array([groups.get((mid, p), 7) for p in ids])[inv].reshape(
            len(idx), 32
        )
    return out


def load(a):
    dest = a.out / f"{a.view}_{a.seed}"
    blocks = []
    with np.load(a.data) as data, np.load(
        a.runs / "player_fragments" / f"{a.view}.npz"
    ) as frag:
        match, val = data["match"], data["val"]
        fragments = {
            k: frag[k]
            for k in (
                "actor",
                "marker",
                "center",
                "seconds",
                "local",
                "suffix",
                "visible",
            )
        }
        fields = {
            k: data[k]
            for k in ("token", "wzone", "slot", "zone", "action13", "player", "event")
        }
        np.testing.assert_array_equal(frag["event"], fields["event"])
    days = (
        pd.read_parquet(a.matches).set_index("match_id").loc[match, "date"].to_numpy()
    )
    for n in (88, 199, 266):
        folder = dest / str(n)
        with np.load(folder / "inputs.npz") as f:
            rows = f["rows"]
            np.testing.assert_array_equal(f["player"], fields["player"][rows])
            np.testing.assert_array_equal(f["event"], fields["event"][rows])
            b = dict(joint=f["joint"], group=f["group"])
        b.update({k: v[rows] for k, v in (fields | fragments).items()})
        earlier = np.unique(match[(days < days[rows].min()) & ~val])
        assert len(earlier) == n
        b["step_role"] = step_roles(
            a.model_root, earlier, np.unique(match[rows]), match[rows], b["actor"]
        )
        b["match"], b["rows"] = match[rows], rows
        b["logits"] = np.load(folder / "B.npy", mmap_mode="r")
        b["pure"] = np.load(folder / "A.npy", mmap_mode="r")
        blocks.append(b)
    match = np.concatenate([b.pop("match") for b in blocks])
    splits = np.split(
        np.arange(len(match)), np.cumsum([len(b["rows"]) for b in blocks])[:-1]
    )
    d = {
        k: torch.as_tensor(np.concatenate([b[k] for b in blocks]), device=a.device)
        for k in blocks[0]
    }
    known = d["marker"] >= 0
    expected = d["group"].gather(1, d["marker"].long().clamp_min(0))
    torch.testing.assert_close(
        d["step_role"][known].long(), expected[known].long(), rtol=0, atol=0
    )
    return d, splits, match


@torch.no_grad()
def probabilities(d, ix, arm, temperature, net=None):
    result = []
    if net is not None:
        net.eval()
    for i in ix.split(256):
        if arm == "A":
            p = (d["pure"][i] / temperature).softmax(-1)
        else:
            l = (
                net(d, i, False, shared=arm == "shared")
                if net is not None
                else d["logits"][i]
            )
            p = mix(l / temperature, d["joint"][i])
        result.append(p)
    return torch.cat(result)


def train_head(d, match, rows, cal, arm, seed, epochs):
    deterministic(seed)
    net = FragmentHead(transfer=True).to(d["joint"].device)
    opt = torch.optim.AdamW(net.parameters(), lr=SCHEDULE["lr"], weight_decay=0.0001)
    orders = rotate_orders(match[rows], seed, 120, 128)
    curve, best, weights = [], float("inf"), None
    probe = torch.as_tensor(rows[:32], device=net.classes.device)
    baseline = d["logits"][probe].clone()
    joint = d["joint"][probe].clone()
    with torch.no_grad():
        torch.testing.assert_close(
            net(d, probe, False, shared=arm == "shared"), baseline, rtol=0, atol=0
        )
    for epoch, order in enumerate(orders[:epochs], 1):
        net.train()
        opt.param_groups[0]["lr"] = lr_at(SCHEDULE, epoch)
        for i in torch.as_tensor(rows[order], device=net.classes.device).split(256):
            l = net(d, i, False, observed=True, shared=arm == "shared")
            coarse = torch.cat(
                (l[:, [0, 10, 11, 12]].logsumexp(1, keepdim=True), l[:, 1:10]), 1
            )
            loss = F.cross_entropy(coarse, net.classes[d["action13"][i].long()])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            if epoch == 1 and i[0] == rows[order[0]]:
                with torch.no_grad():
                    assert not torch.equal(
                        net(d, probe, False, shared=arm == "shared"), baseline
                    )
                    torch.testing.assert_close(
                        d["logits"][probe], baseline, rtol=0, atol=0
                    )
                    torch.testing.assert_close(d["joint"][probe], joint, rtol=0, atol=0)
        if cal is not None and epoch % 4 == 0:
            p = probabilities(d, cal, arm, 1.0, net)
            score = float(
                -p.gather(1, d["action13"][cal, None].long()).double().log().mean()
            )
            assert np.isfinite(score)
            curve.append((epoch, score))
            if score < best:
                best, weights = score, copy.deepcopy(net.state_dict())
    if weights is not None:
        net.load_state_dict(weights)
    return net, curve


def run(a, *, profile_control=False, fragment_arms=("shared", "role")):
    dest = a.out / f"{a.view}_{a.seed}"
    d, (first, cal, dev), match = load(a)
    assert len(dev) == {"main": 64975, "lag": 64966}[a.view]
    tune, valid = [torch.as_tensor(i, device=a.device) for i in (cal, dev)]
    y = d["action13"][tune].long()
    selection = {}

    def archive(arm, raw, scaled, final):
        np.savez(
            dest / f"{arm}_development.npz",
            match=match[dev],
            event=d["event"][valid].cpu(),
            action=d["action13"][valid].cpu(),
            raw=raw.cpu(),
            temperature=scaled.cpu(),
            predicted=final.cpu(),
        )

    for arm in (("A", "Bgroup", "B") if profile_control else ("A", "B")):
        if arm == "Bgroup":
            group_logits = []
            for n in (88, 199, 266):
                group_logits.append(np.load(dest / str(n) / "Bgroup.npy", mmap_mode="r"))
            d["logits"], personal_logits = torch.as_tensor(
                np.concatenate(group_logits), device=a.device), d["logits"]
        curve = []
        for k in range(-32, 33):
            t = 2 ** (k / 32)
            p = probabilities(d, tune, arm, t)
            loss = float(-p.gather(1, y[:, None]).double().log().mean())
            curve.append((loss, abs(t - 1), t))
        temperature = min(curve)[2]
        raw = probabilities(d, valid, arm, 1.0)
        scaled = probabilities(d, valid, arm, temperature)
        archive(arm, raw, scaled, scaled)
        selection[arm] = dict(temperature=temperature, grid=curve)
        if arm == "Bgroup":
            d["logits"] = personal_logits
    base = scaled
    base_cal = probabilities(d, tune, "B", temperature)
    for arm in fragment_arms:
        start = time.monotonic()
        selected, curve = train_head(d, match, first, tune, arm, a.seed, 120)
        epoch = min(curve, key=lambda x: x[1])[0]
        calibrated = probabilities(d, tune, arm, temperature, selected)
        weight = calibration(base_cal, calibrated, y)
        net, _ = train_head(d, match, np.r_[first, cal], None, arm, a.seed, epoch)
        raw = probabilities(d, valid, arm, 1.0, net)
        scaled = probabilities(d, valid, arm, temperature, net)
        pred = torch.lerp(base, scaled, weight)
        torch.testing.assert_close(torch.lerp(base, scaled, 0.0), base, rtol=0, atol=0)
        archive(arm, raw, scaled, pred)
        torch.save(net.state_dict(), dest / f"{arm}.pt")
        selection[arm] = dict(
            epoch=epoch,
            curve=curve,
            temperature=temperature,
            weight=weight,
            parameters=sum(p.numel() for p in net.parameters()),
            seconds=time.monotonic() - start,
        )
    save_json(dest / "calibration.json", selection)


if __name__ == "__main__":
    run(arguments())
