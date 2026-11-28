"""Run six matched jobs and score them only after all six exit successfully."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from evaluate import SEEDS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "matches", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--devices", type=int, nargs="+", required=True)
    a = p.parse_args()
    jobs = [(view, s) for s in SEEDS for view in ("main", "lag")]
    assert len(set(a.devices)) == len(a.devices)
    a.out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent

    def lane(gpu, tasks):
        for view, seed in tasks:
            name = f"{view}_{seed}"
            print("start", name, gpu, flush=True)
            with (a.out / (name + ".log")).open("x") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        str(here / "train_residual_actions.py"),
                        "--data",
                        str(a.runs / f"{view}.npz"),
                        "--history",
                        str(a.runs / "direction/inputs" / f"{view}.npz"),
                        "--view",
                        view,
                        "--seed",
                        str(seed),
                        "--runs",
                        str(a.runs),
                        "--matches",
                        str(a.matches),
                        "--device",
                        f"cuda:{gpu}",
                        "--out",
                        str(a.out / name),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print("done", name, flush=True)

    with ThreadPoolExecutor(len(a.devices)) as pool:
        futures = [
            pool.submit(lane, gpu, jobs[i :: len(a.devices)]) for i, gpu in enumerate(a.devices)
        ]
        for future in futures:
            future.result()
    subprocess.run(
        [sys.executable, "-B", str(here / "score_residual_actions.py"), "--runs", str(a.out)],
        check=True,
    )
    print("completed six jobs and paired scoring", flush=True)
