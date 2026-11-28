import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build import inputs
from build_team_position import build, window_stats
from train_team_position import candidate_features


class TeamPosition(unittest.TestCase):
    def test_counts_boundary_and_team_leave_one_out(self):
        times = np.array([10.0, 98.0, 99.0, 100.0])
        obs = np.eye(9)[[1, 2, 3, 4]]
        ids = np.array([1, 2, 1, 2])
        typical = {1: np.eye(9)[0], 2: np.eye(9)[2]}
        x = window_stats(
            times,
            obs,
            ids,
            1,
            typical,
            np.array([0.0, 0.0, 99.0]),
            np.array([100.0, 98.0, 100.0]),
        )
        np.testing.assert_array_equal(x[:, 18:], [[2, 1], [1, 0], [1, 0]])
        np.testing.assert_array_equal(
            x[:, :9], 0
        )  # The only visible peer acted in his usual zone.
        np.testing.assert_allclose(x[0, 9:18], (obs[0] + obs[2]) / 2 - typical[1])
        np.testing.assert_array_equal(x[1:, 9:18], 0)

    def test_swap_retains_recipient_evidence(self):
        x = torch.zeros(1, 2, 38)
        x[0, :, 27] = torch.tensor([1.0, -1.0])
        x[0, :, 36] = torch.tensor([10.0, 30.0])
        x[0, :, 37] = 1.0
        role = torch.zeros(1, 2, 8)
        perm = torch.tensor([[1, 0]])
        swapped = candidate_features(x, role, "D", perm)
        torch.testing.assert_close(swapped[0, :, 35], torch.tensor([-0.5, 0.75]))
        torch.testing.assert_close(
            swapped[..., -2:], candidate_features(x, role, "C")[..., -2:]
        )

    def test_full_builder_and_candidate_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()

            def save(name, df):
                df.to_parquet(model / (name + ".parquet"), index=False)

            save(
                "matches",
                pd.DataFrame(
                    dict(
                        match_id=[1, 2],
                        date=[1, 2],
                        block=["model_train", "model_validation"],
                    )
                ),
            )
            save(
                "history",
                pd.DataFrame(
                    [(m, p, 0) for m in [1, 2] for p in [1, 2, 3]],
                    columns=["match_id", "player_id", "prior_role"],
                ),
            )
            (model / "summary.json").write_text(json.dumps({"roles": ["GK"]}))
            subs = pd.DataFrame(
                [[2, 7, 3, 2, 0]],
                columns=["match_id", "team_id", "player_in", "player_out", "minute"],
            )
            save("substitutions", subs)
            e = pd.DataFrame(
                [
                    (m, 100 * m + i, 7, p, 0, t, t, "Pass", "Simple pass", x, 10, True)
                    for m in [1, 2]
                    for i, (p, t, x) in enumerate(
                        [
                            (1, 1.0, 10),
                            (2, 10.0, 40),
                            (1, 30.0, 10),
                            (3, 61.0, 50),
                            (1, 98.0, 20),
                            (3, 99.0, 80),
                            (1, 100.0, 20),
                            (3, 101.0, 30),
                        ]
                    )
                ],
                columns=[
                    "match_id",
                    "event_id",
                    "team_id",
                    "player_id",
                    "period",
                    "sec",
                    "clock",
                    "event_name",
                    "sub_event_name",
                    "x",
                    "y",
                    "xy_valid",
                ],
            )
            q = e[e.sec == 100][
                ["match_id", "event_id", "team_id", "period", "sec", "clock"]
            ]
            save("targets_meta", q)
            roster = pd.DataFrame(
                dict(player_id=[1, 2, 3], card_period=[-1] * 3, card_sec=[0] * 3)
            )

            def visible(stream, lag):
                return inputs(
                    stream[stream.match_id == 2].reset_index(drop=True),
                    q[q.match_id == 2],
                    roster,
                    subs,
                    lag,
                )

            changed = e.copy()
            mask = (changed.match_id == 2) & (changed.sec >= 100)
            changed.loc[mask, ["x", "player_id", "sub_event_name"]] = [82, 2, "Cross"]
            for view in ("main", "lag"):
                before = visible(e, view == "lag")
                after = visible(changed, view == "lag")
                for k in before:
                    np.testing.assert_array_equal(before[k], after[k])
                players = np.vstack(([1, 2, 3] + [0] * 8, before["player"][0]))
                archive = root / "view.npz"
                np.savez(
                    archive,
                    match=q.match_id,
                    event=q.event_id,
                    player=players,
                    group=np.ones_like(players),
                )
                features = []
                for i, stream in enumerate((e, changed)):
                    save("events_in", stream)
                    out = root / (view + str(i))
                    build(root, archive, view, out)
                    features.append(np.load(out / "match.npy"))
                np.testing.assert_array_equal(*features)
                slot = np.flatnonzero(players[1] == 3)[0]
                # Substitute's teammate evidence begins at the minute boundary (60s).
                expected = [2, 1] if view == "main" else [1, 0]
                np.testing.assert_array_equal(features[0][1, slot, -2:], expected)
                np.testing.assert_array_equal(
                    features[0][1, slot, :9].sum().round(5), 1.0
                )
                np.testing.assert_allclose(
                    features[0][0, :, :18][0, :9], np.full(9, 1 / 9)
                )


if __name__ == "__main__":
    unittest.main()
