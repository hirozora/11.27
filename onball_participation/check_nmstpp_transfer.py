"""Audit real and synthetic query cutoffs before training the dependent readout."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build import ON_BALL
from build_nmstpp import native_window
from build_fragments import fragments
from train_nmstpp_transfer import Forecast
from train_residual_actions import mix
from train_fragments import FragmentHead
from train_pass_direction_heads import (
    DirectionHead,
    context,
    freeze_mass,
    predict as direction_predict,
    PASS,
)


def check(root, runs, out, view, device):
    events = pd.read_parquet(root / "model/events_in.parquet")
    queries = pd.read_parquet(root / "model/targets_meta.parquet")
    with np.load(runs / f"{view}.npz") as data, np.load(out / f"{view}.npz") as native:
        np.testing.assert_array_equal(queries.event_id, native["event"])
        rows = np.flatnonzero(~data["val"] & (data["slot"] >= 0))[::5000]
        source = native["source"][rows]
        roster = data["player"][rows]
        batch = {
            k: torch.as_tensor(native[k][rows], device=device)
            for k in ("cat", "cont", "area", "query")
        }
        batch["valid"] = torch.as_tensor(source >= 0, device=device)
    for n, ix in enumerate(rows):
        query = queries.iloc[[ix]]
        q = query.iloc[0]
        stream = events[events.match_id == q.match_id]
        age = (q.period - stream.period) * 10000 + (q.sec - stream.sec)
        near = (
            (age > 0)
            & (stream.team_id == q.team_id)
            & (
                stream.event_name.isin(ON_BALL)
                | stream.sub_event_name.eq("Ground attacking duel")
            )
        )
        visible = (age > 2) | (near & (view == "main"))
        assert np.isin(source[n][source[n] >= 0], stream.loc[visible, "event_id"]).all()

        # Drop the entire hidden payload, including the actual target and future.
        def replay(e):
            _, h, c = next(native_window(e, query, q.team_id, view == "lag"))
            fields, token = fragments(
                e,
                q.team_id,
                query.period.to_numpy(),
                query.sec.to_numpy(),
                roster[n : n + 1],
                view == "lag",
            )
            return h, c, fields, token

        h, ctx, fields, token = replay(stream)
        # fragments indexes arrays even for empty windows; compare the empty native history directly.
        if visible.any():
            other, other_ctx, other_fields, other_token = replay(stream[visible])
            assert (h, ctx) == (other, other_ctx)
            np.testing.assert_array_equal(token, other_token)
            for key in fields:
                np.testing.assert_array_equal(fields[key], other_fields[key])
        else:
            assert not h
        np.testing.assert_array_equal([x[0] for x in h], source[n][source[n] >= 0])
        np.testing.assert_allclose(ctx, batch["query"][n].cpu())
        if h:
            for field, col in (("cat", 1), ("area", 2), ("cont", 3)):
                np.testing.assert_allclose(
                    batch[field][n, -len(h) :].cpu(), [x[col] for x in h], rtol=1e-6
                )
    with np.load(runs / f"{view}.npz") as data, np.load(
        runs / "player_fragments" / f"{view}.npz"
    ) as frag:
        np.testing.assert_array_equal(data["event"][rows], frag["event"][rows])
        head = {
            k: torch.as_tensor(frag[k][rows], device=device)
            for k in (
                "marker",
                "local",
                "suffix",
                "seconds",
                "actor",
                "center",
                "visible",
            )
        }
        head.update(
            {
                k: torch.as_tensor(data[k][rows], device=device)
                for k in ("group", "token", "wzone", "context")
            }
        )
    i = torch.arange(len(rows), device=device)
    torch.manual_seed(20260715)
    with torch.no_grad():
        for kind in (False, "role", "personal"):
            model = Forecast(kind).to(device).eval()
            scores, region = model(batch, i)
            assert region.shape == (len(rows), 20) and scores.isfinite().all()
            weights = (
                torch.as_tensor(roster != 0, device=device)[..., None]
                .expand(-1, -1, 9)
                .float()
            )
            weights /= weights.sum((1, 2), keepdim=True)
            profile = torch.randn(len(i), 11, 9, 13, device=device)

            def predict(s):
                return (
                    mix(
                        s[:, None, None] + model.area.weight + model.profile(profile),
                        weights,
                    )
                    if kind
                    else s.softmax(-1)
                )

            perturbed = dict(
                batch, slot=-1, target20=-1, zone=-1, action13=-1, end_x=-1
            )
            torch.testing.assert_close(
                predict(scores), predict(model(perturbed, i)[0]), atol=0, rtol=0
            )
        # Use the same readouts as the formal run, exercising nonzero corrections
        # on genuine visible histories without fitting any development outcomes.
        head["logits"] = (
            scores[:, None, None] + model.area.weight + model.profile(profile)
        )
        head["joint"] = weights
        marker = head["marker"].long()
        head["step_role"] = torch.where(
            marker >= 0, head["group"].gather(1, marker.clamp_min(0)), 7
        )
        shared = FragmentHead(transfer=True).to(device).eval()
        torch.testing.assert_close(shared(head, i, False, shared=True), head["logits"])
        shared.head[-1].weight.normal_(std=0.02)
        head.update(
            base4=head["logits"][..., PASS],
            reference=torch.zeros(len(i), 13, device=device),
            weighted_pass=torch.zeros_like(weights),
            fold=torch.zeros_like(i),
            pid=torch.arange(11, device=device).expand(len(i), -1),
            role_hist=torch.full((1, 8, 9, 10), 0.1, device=device),
        )
        head["ctx"] = context(head, head["context"].float())
        freeze_mass(head, i, shared, 1.0, 0.75)
        direction = DirectionHead(head["ctx"].shape[1]).to(device).eval()
        torch.testing.assert_close(
            direction_predict(direction, head, i, False, 1.0)[0],
            head["reference"],
            atol=2e-6,
            rtol=0,
        )
        direction.out.bias.copy_(torch.tensor([0.2, -0.2, 0.4, -0.4], device=device))
        actual = direction_predict(direction, head, i, False, 1.0)[0]
        changed = dict(head, slot=-1, zone=-1, action13=-1, target20=-1, end_x=-1)
        freeze_mass(changed, i, shared, 1.0, 0.75)
        torch.testing.assert_close(
            actual,
            direction_predict(direction, changed, i, False, 1.0)[0],
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            actual[:, 1:10], head["reference"][:, 1:10], atol=2e-6, rtol=0
        )
        torch.testing.assert_close(
            actual[:, PASS].sum(1), head["reference"][:, PASS].sum(1), atol=2e-6, rtol=0
        )
    print(view, len(rows), "real target-blind queries checked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model-root", "runs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", required=True)
    a = p.parse_args()
    e = pd.DataFrame(
        dict(
            period=[1, 1, 1],
            sec=[99.0, 100.0, 101.0],
            team_id=[2, 1, 1],
            event_name=["Pass"] * 3,
            sub_event_name=["Simple pass"] * 3,
            event_id=[7, 8, 9],
            xy_valid=[True] * 3,
            x=[15, 35, 85],
            y=[50] * 3,
        )
    )
    q = pd.DataFrame(dict(period=[1], sec=[101.0]))
    assert [s[0] for s in next(native_window(e, q, 1, False))[1]] == [8]
    assert not next(native_window(e, q, 1, True))[1]
    for v in ("main", "lag"):
        check(a.model_root, a.runs, a.out, v, a.device)
