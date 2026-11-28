"""Run the 36 paired configurations, then write the two tables and decision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import subprocess
from evaluate import SEEDS

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("runs", "features", "matches", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--devices", type=int, nargs="+", required=True)
    a = p.parse_args()
    assert len(set(a.devices)) == len(a.devices)
    a.out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    jobs = [
        (w, v, s, arm)
        for w, arms in [("match", "ABCD"), ("recent", "CD")]
        for s in SEEDS
        for v in ("main", "lag")
        for arm in arms
    ]

    def lane(device, items):
        for window, view, seed, arm in items:
            dest = a.out / f"{window}_{view}_{seed}_{arm}"
            print("start", dest.name, device, flush=True)
            with dest.with_suffix(".log").open("x") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        str(here / "train_team_position.py"),
                        "--data",
                        a.runs / f"{view}.npz",
                        "--features",
                        a.features / f"features_{view}",
                        "--matches",
                        a.matches,
                        "--runs",
                        a.runs,
                        "--out",
                        dest,
                        "--seed",
                        str(seed),
                        "--view",
                        view,
                        "--window",
                        window,
                        "--arm",
                        arm,
                        "--device",
                        f"cuda:{device}",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print("done", dest.name, flush=True)

    with ThreadPoolExecutor(len(a.devices)) as pool:
        futures = [
            pool.submit(lane, g, jobs[i :: len(a.devices)])
            for i, g in enumerate(a.devices)
        ]
        for future in futures:
            future.result()
    subprocess.run(
        [sys.executable, "-B", str(here / "score_team_position.py"), "--runs", a.out],
        check=True,
    )
