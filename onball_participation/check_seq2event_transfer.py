"""Preflight causal replay, real candidate alignment and isolation of all four heads."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from build_seq2event import native_window
from build_fragments import fragments
from train_seq2event_transfer import Forecast
from train_fragments import FragmentHead
from train_residual_actions import mix
from train import deterministic
from evaluate import SEEDS


def check(a, view):
    deterministic(SEEDS[0])
    root = a.model_root / "model"
    query = pd.read_parquet(root / "targets_meta.parquet")
    events = pd.read_parquet(root / "events_in.parquet")
    old = a.runs / "action_ownership" / f"{view}_{SEEDS[0]}" / "88" / "inputs.npz"
    tensor = lambda x: torch.as_tensor(x, device=a.device)
    with np.load(old) as f, np.load(a.runs / f"{view}.npz") as data, np.load(
        a.out / f"{view}.npz"
    ) as native, np.load(a.runs / "player_fragments" / f"{view}.npz") as frag:
        ix = f["rows"][:32]
        roster = f["player"][:32]
        np.testing.assert_array_equal(roster, data["player"][ix])
        d = {k: tensor(f[k][:32]) for k in ("joint", "group")}
        d.update(
            {
                k: tensor(data[k][ix])
                for k in ("slot", "zone", "action13", "token", "wzone")
            }
        )
        d.update(
            {
                k: tensor(frag[k][ix])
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
        )
        d.update({k: tensor(native[k][ix]) for k in ("cat", "cont", "xy", "query")})
        d["valid"] = tensor(native["source"][ix] >= 0)
        d["cont"] = d["cont"].clone()
        d["cont"][:, :, [0, 6]] /= 3600.0
        marker = d["marker"].long()
        d["step_role"] = torch.where(
            marker >= 0, d["group"].gather(1, marker.clamp_min(0)), 7
        )
        source = native["source"]
        fragment_source = native["fragment"]
        saved_cat = native["cat"]
        # Both an empty prefix and one with substantial preceding play.
        for i in (0, int(ix[5])):
            q = query.iloc[[i]].copy()
            mid, team, period, sec = q.iloc[0][["match_id", "team_id", "period", "sec"]]
            e = events[events.match_id == mid].copy()
            roster_row = data["player"][i : i + 1]
            stamped = e.period.to_numpy() * 10000 + e.sec.to_numpy()
            t = period * 10000 + sec
            from build import ON_BALL

            legal = (stamped < t - 2) | (
                (view == "main")
                & (stamped < t)
                & (e.team_id == team)
                & (
                    e.event_name.isin(ON_BALL)
                    | e.sub_event_name.eq("Ground attacking duel")
                )
            )
            hidden = e.copy()
            hidden.loc[~legal, ["x", "y", "player_id"]] = [13.0, 27.0, -99]
            # Mutate the action payload of future records. Early visibility in the
            # inner two seconds depends on the type, so keep its delivery mask fixed.
            hidden.loc[stamped >= t, ["event_name", "sub_event_name"]] = [
                "Shot",
                "Shot",
            ]

            def inputs(stream):
                return next(native_window(stream, q, team, view == "lag"))[
                    1
                ], fragments(
                    stream,
                    team,
                    q.period.to_numpy(),
                    q.sec.to_numpy(),
                    roster_row,
                    view == "lag",
                )

            h, (frag_fields, tok) = inputs(e)
            other, (frag_new, new_tok) = inputs(hidden)
            assert h == other
            np.testing.assert_array_equal(tok, new_tok)
            for k, v in frag_fields.items():
                np.testing.assert_array_equal(v, frag_new[k])
            np.testing.assert_array_equal([x[0] for x in h], source[i, source[i] >= 0])
            np.testing.assert_array_equal(
                [x[1] for x in h], saved_cat[i, source[i] >= 0]
            )
            visible_ids = e.loc[legal, "event_id"]
            assert np.isin(
                fragment_source[i, fragment_source[i] >= 0], visible_ids
            ).all()
            assert np.isin(source[i, source[i] >= 0], visible_ids).all()
    batch = torch.arange(len(ix), device=a.device)
    q = d["joint"].clone()
    assert not q[tensor(roster == 0)].any()
    torch.testing.assert_close(
        q.sum((1, 2)), torch.ones_like(q[:, 0, 0]), rtol=0, atol=2e-6
    )
    nets = [Forecast(p).to(a.device).eval() for p in (False, True)]
    # Fixed profiles here exercise only the wiring. Formal fits build a dated table.
    profile = torch.zeros(len(ix), 11, 9, 13, device=a.device)

    def base_scores():
        direct, _ = nets[0](d, batch)
        context, _ = nets[1](d, batch)
        return direct, context[:, None, None] + nets[1].area.weight + nets[1].profile(
            profile
        )

    with torch.no_grad():
        direct, l = base_scores()
        d["logits"] = l.detach()
    base = mix(l, q)
    for arm in ("shared", "role"):
        net = FragmentHead(transfer=True).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0027)
        before = net(d, batch, False, shared=arm == "shared")
        torch.testing.assert_close(before, l, rtol=0, atol=0)
        observed = net(d, batch, False, observed=True, shared=arm == "shared")
        torch.testing.assert_close(
            observed, before[batch, d["slot"].long(), d["zone"].long()]
        )
        F.cross_entropy(observed, d["action13"].long()).backward()
        opt.step()
        after = net(d, batch, False, shared=arm == "shared")
        assert not torch.equal(after, before)
        torch.testing.assert_close(mix(d["logits"], d["joint"]), base, rtol=0, atol=0)
        original = {k: d[k] for k in ("slot", "zone", "action13", "xy")}
        # Arbitrary new target labels, including unreachable actor index, must
        # leave every unconditional forecast identical on this fixed cohort.
        for k in original:
            d[k] = torch.zeros_like(d[k])
        with torch.no_grad():
            fresh, branch = base_scores()
            torch.testing.assert_close(fresh, direct, rtol=0, atol=0)
            torch.testing.assert_close(branch, l, rtol=0, atol=0)
            torch.testing.assert_close(
                net(d, batch, False, shared=arm == "shared"), after, rtol=0, atol=0
            )
        d.update(original)
    print(view, len(ix), "real training targets passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "model-root", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    for v in ("main", "lag"):
        check(a, v)
