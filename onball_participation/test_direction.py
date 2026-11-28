import unittest
import numpy as np
import pandas as pd
import torch
from build import inputs as base_inputs
from build_direction import history, raw_directions
from train_direction import pass_tokens
from train_events import EventModel
from train_marked import MarkedActor


class Timing(unittest.TestCase):
    def test_visibility_and_source(self):
        e = pd.DataFrame(
            dict(
                period=[1] * 3,
                sec=[100.0, 101.0, 102.0],
                team_id=[1] * 3,
                event_name=["Pass", "Others on the ball", "Shot"],
                sub_event_name=["Simple pass", "Touch", "Shot"],
                player_id=[4, 5, 5],
                event_id=[1, 2, 3],
                direction=[1, 0, 0],
                xy_valid=[True] * 3,
                x=[32, 18, 22],
                y=[42, 59, 70],
            )
        )

        records = [
            dict(
                id=j + 1,
                matchId=9,
                subEventName=e.sub_event_name[j],
                positions=[dict(x=e.x[j], y=e.y[j]), dict(x=48, y=42)],
            )
            for j in range(3)
        ]

        def recode():
            e["direction"] = e.event_id.map(raw_directions(records, {9})).fillna(0)

        recode()

        def inputs(sec=101.0, lag=False):
            return history(e, 1, np.array([1]), np.array([sec]), np.array([[4, 5, 0]]), lag)

        before, tokens = inputs()
        self.assertEqual(before["previous"][0], 1)
        self.assertEqual(before["marker"][0, -1], 0)
        self.assertEqual(before["delivered"][0], 1)
        self.assertFalse(before["strict"].any())
        self.assertFalse(inputs(lag=True)[1].any())
        self.assertFalse(inputs(102.0, True)[1].any())
        self.assertEqual(inputs(102.0)[0]["strict"][0, -2], 1)
        with torch.no_grad():
            model = EventModel(13).eval()

            def ordinary():
                query = pd.DataFrame(dict(team_id=[1], period=[1], sec=[101.0], clock=[101.0]))
                roster = pd.DataFrame(dict(player_id=[4, 5], card_period=[-1, -1], card_sec=[0, 0]))
                return base_inputs(e, query, roster, pd.DataFrame(), False)

            def prediction(raw):
                return model.context_logits({k: torch.as_tensor(v) for k, v in raw.items()}, [0])

            base = ordinary()
            np.testing.assert_array_equal(base["token"], tokens)
            # Original pass starts at (32,42) in zone 1; the target starts elsewhere.
            self.assertEqual(base["wzone"][0, -1], 1)
            fixed = prediction(base)
            e.loc[1:, ["player_id", "x", "y"]] = [88, 99, 99]
            e.loc[1:, "sub_event_name"] = "High pass"
            after, tok = inputs()
            for k in before:
                np.testing.assert_array_equal(before[k], after[k])
            np.testing.assert_array_equal(tok, tokens)
            updated = ordinary()
            for key in base:
                np.testing.assert_array_equal(base[key], updated[key])
            torch.testing.assert_close(fixed, prediction(updated))
        records[0]["positions"][1] = dict(x=32, y=42)
        recode()
        changed, _ = inputs()
        self.assertEqual(changed["delivered"][0], 4)
        self.assertFalse(changed["strict"].any())
        base = torch.tensor(tokens)
        unknown = torch.zeros(1, dtype=torch.uint8)
        masked = pass_tokens(base, unknown, 200)
        known = pass_tokens(base, torch.tensor(changed["delivered"]), 200)
        torch.testing.assert_close(base, masked)
        torch.testing.assert_close(masked[:, :-1], known[:, :-1])
        self.assertEqual(known[0, -1].item(), 203)
        e.loc[1, "sec"] = 100.0
        self.assertFalse(inputs(101.0)[0]["strict"].any())

    def test_candidate_reordering(self):
        torch.manual_seed(42)
        n = 4
        d = dict(
            token=torch.randint(1, 6, (n, 32)),
            wzone=torch.randint(0, 9, (n, 32)),
            age=torch.rand(n, 32),
            strict=torch.randint(0, 5, (n, 32)),
            marker=torch.randint(-1, 10, (n, 32)),
            context=torch.randn(n, 3),
            role=torch.randn(n, 11, 8),
            hist=torch.randn(n, 11, 22),
            mask=torch.ones(n, 11, dtype=torch.bool),
        )
        d["token"][0] = 0
        d["mask"][:, -1] = False
        model = MarkedActor().eval()
        perm = torch.randperm(11)
        with torch.no_grad():
            logits, state = model(d, torch.arange(n), 1, 1)
            shifted = {**d, **{k: d[k][:, perm] for k in ("role", "hist", "mask")}}
            shifted["marker"] = torch.where(d["marker"] >= 0, perm.argsort()[d["marker"]], -1)
            actual, h = model(shifted, torch.arange(n), 1, 1)
            torch.testing.assert_close(actual, logits[:, perm])
            torch.testing.assert_close(h, state[:, perm])
            baseline, _ = model(d, torch.arange(n), 0, 0)
            blank = {
                **d,
                "marker": torch.full_like(d["marker"], -1),
                "strict": torch.zeros_like(d["strict"]),
            }
            control, _ = model(blank, torch.arange(n), 1, 1)
            torch.testing.assert_close(control, baseline)


if __name__ == "__main__":
    unittest.main()
