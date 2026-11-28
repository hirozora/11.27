"""Run the shared chronological preparation and 24 action-head configurations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from evaluate import SEEDS

HERE = Path(__file__).resolve().parent


def run(log, script, *args):
    print(log.stem, flush=True)
    with log.open("x") as stream:
        subprocess.run(
            [sys.executable, "-B", "-u", HERE / script, *map(str, args)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "model-root", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--devices", type=int, nargs="+", required=True)
    a = p.parse_args()
    assert len(a.devices) == len(set(a.devices))
    a.out.mkdir(parents=True, exist_ok=False)
    common = ["--runs", a.runs, "--model-root", a.model_root]
    views = ("main", "lag")
    jobs = [(v, s) for s in SEEDS for v in views]

    def spatial(v):
        run(
            a.out / f"spatial_{v}.log",
            "prepare_ownership.py",
            "spatial",
            *common,
            "--view",
            v,
            "--out",
            a.out / f"folds_{v}",
        )

    def lane(device, assigned, stage):
        for view, seed in assigned:
            label = f"{view}_{seed}"
            dest = a.out / label
            args = ["--view", view, "--seed", seed, "--device", f"cuda:{device}", "--out", dest]
            if stage == "train":
                run(a.out / f"train_{label}.log", "train_ownership.py", "--runs", a.runs, *args)
            else:
                run(
                    a.out / f"{stage}_{label}.log",
                    "prepare_ownership.py",
                    stage,
                    *common,
                    "--folds",
                    a.out / f"folds_{view}",
                    *args,
                )

    with ThreadPoolExecutor(len(a.devices) + 2) as pool:
        folds = [pool.submit(spatial, v) for v in views]
        for stage in ("development", "prefixes", "train"):
            if stage == "prefixes":
                for f in folds:
                    f.result()
            tasks = [
                pool.submit(lane, dev, jobs[j :: len(a.devices)], stage)
                for j, dev in enumerate(a.devices)
            ]
            for f in tasks:
                f.result()
    run(a.out / "score.log", "score_ownership.py", "--runs", a.runs, "--out", a.out)
