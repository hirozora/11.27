"""Build the two views, validate inputs, run both heads and score the completed study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from build_fragments import build
from evaluate import SEEDS
from run_ownership import HERE, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model-root", "out", "runs"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    a = p.parse_args()
    assert len(a.devices) == len(set(a.devices))
    subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "test_direction", "test_fragments"],
        cwd=HERE,
        check=True,
    )
    a.out.mkdir(parents=True, exist_ok=False)
    for view in ("main", "lag"):
        build(a.model_root / "model", a.runs, view, a.out / f"{view}.npz")
        print("prepared", view, flush=True)
    jobs = [(v, s) for s in SEEDS for v in ("main", "lag")]

    def lane(device, assigned):
        for v, s in assigned:
            run(
                a.out / f"train_{v}_{s}.log",
                "train_fragments.py",
                "--runs",
                a.runs,
                "--out",
                a.out,
                "--view",
                v,
                "--seed",
                s,
                "--device",
                f"cuda:{device}",
            )

    with ThreadPoolExecutor(len(a.devices)) as pool:
        work = [
            pool.submit(lane, dev, jobs[i :: len(a.devices)])
            for i, dev in enumerate(a.devices)
        ]
        for job in work:
            job.result()
    run(a.out / "score.log", "score_fragments.py", "--out", a.out, "--runs", a.runs)


if __name__ == "__main__":
    main()
