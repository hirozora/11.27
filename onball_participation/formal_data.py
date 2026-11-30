"""Explicit chronological data blocks. No target fields are needed to run a forecast."""

from pathlib import Path
import numpy as np
import torch

HISTORY = (
    "token",
    "area",
    "actor",
    "rank",
    "age",
    "context",
    "roster",
    "hist",
    "marker",
    "strict",
)
TARGETS = (
    "wait",
    "observed",
    "tied",
    "action",
    "slot",
    "zone",
    "sec",
    "target_id",
    "team",
    "period",
)
FOLDS = (88, 199, 266)
SEEDS = (20260715, 20260716, 20260717)


class Games:
    def __init__(self, folder, start, end, keys, weights=None):
        arrays = {k: [] for k in dict.fromkeys((*keys, *TARGETS))}
        self.offsets = [0]
        self.folder = Path(folder)
        for game in range(start, end):
            with np.load(self.folder / f"{game:03}.npz") as f:
                for k in arrays:
                    arrays[k].append(f[k])
                self.offsets.append(self.offsets[-1] + len(f["sec"]))
        self.data = {k: np.concatenate(v) for k, v in arrays.items()}
        self.match = np.repeat(np.arange(start, end), np.diff(self.offsets))
        self.data["horizon"] = (2700 - self.data["sec"] + 1e-7).astype("f")
        assert (self.data["horizon"] > 0).all()
        if weights:
            for k in ("pi", "joint"):
                parts = []
                for game in range(start, end):
                    with np.load(Path(weights) / f"{game:03}.npz") as f:
                        j = game - start
                        np.testing.assert_array_equal(
                            f["target_id"],
                            self.data["target_id"][
                                self.offsets[j] : self.offsets[j + 1]
                            ],
                        )
                        np.testing.assert_array_equal(
                            f["sec"],
                            self.data["sec"][self.offsets[j] : self.offsets[j + 1]],
                        )
                        parts.append(f[k])
                self.data[k] = np.concatenate(parts)
        del arrays
        self.banks = {}
        self.device = None

    def bank(self, sizes, device):
        self.device = device
        self.sizes = tuple(sizes)
        for n in sizes:
            with np.load(self.folder / f"bank{n}.npz") as b:
                self.banks[n] = {
                    k: torch.as_tensor(b[k], device=device)
                    for k in ("profile", "role_profile", "group")
                }
            if "local" in self.data:
                self.banks[n]["role_direction"] = torch.as_tensor(
                    np.load(self.folder / f"role_direction{n}.npy"), device=device
                )
            self.banks[n]["direction"] = torch.as_tensor(
                np.load(self.folder / f"direction{n}.npy"), device=device
            )

    def batch(self, rows):
        d = {
            k: torch.as_tensor(v[rows], device=self.device)
            for k, v in self.data.items()
        }
        for k in ("slot", "zone", "action", "roster"):
            d[k] = d[k].long()
        for k in ("wait", "age", "context"):
            d[k] = d[k].float()
        fold = np.searchsorted(self.sizes, self.match[rows], side="right") - 1
        # A single fitting bank supplies prefix roles for upstream fitting.
        if len(self.sizes) == 1:
            fold.fill(0)
        assert (fold >= 0).all()
        for key in self.banks[self.sizes[0]]:
            bank = self.table[key]
            values = bank[
                torch.as_tensor(fold, device=self.device)[:, None], d["roster"]
            ]
            d[key] = values.long() if key == "group" else values.float()
        if "local" in self.data:
            d["step_role"] = self.table["group"][
                torch.as_tensor(fold, device=self.device)[:, None], d["actor"].long()
            ].long()
        return d

    def prepare(self, sizes, device):
        self.bank(sizes, device)
        self.table = {
            k: torch.stack([self.banks[n][k] for n in sizes])
            for k in self.banks[sizes[0]]
        }
        return self
