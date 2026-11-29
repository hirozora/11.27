"""Refit the two affected NMSTPP heads on the original chronological logits in a new directory."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluate import SEEDS
from run_ownership import run


def main(a):
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "directions").mkdir()
    jobs = [(v, s) for s in SEEDS for v in ("main", "lag")]
    for view in ("main", "lag"):
        (a.out / f"{view}.npz").symlink_to(
            os.path.relpath(a.source / f"{view}.npz", a.out)
        )
    for view, seed in jobs:
        folder = a.out / f"{view}_{seed}"
        folder.mkdir()
        for n in ("88", "199", "266"):
            path = a.source / folder.name / n
            assert path.is_dir()
            (folder / n).symlink_to(
                os.path.relpath(path, folder), target_is_directory=True
            )

    def lane(device, runs):
        for view, seed in runs:
            run(
                a.out / f"heads_{view}_{seed}.log",
                "nmstpp_heads.py",
                "--model-root",
                a.data,
                "--runs",
                a.runs,
                "--out",
                a.out,
                "--view",
                view,
                "--seed",
                seed,
                "--device",
                f"cuda:{device}",
            )

    assert len(set(a.devices)) == len(a.devices)
    with ThreadPoolExecutor(len(a.devices)) as pool:
        futures = [
            pool.submit(lane, gpu, jobs[i :: len(a.devices)])
            for i, gpu in enumerate(a.devices)
        ]
        for f in futures:
            f.result()
    run(
        a.out / "score.log",
        "score_nmstpp_transfer.py",
        "--out",
        a.out,
        "--participants",
        a.participants,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "runs", "source", "participants", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--devices", type=int, nargs="+", required=True)
    main(p.parse_args())
