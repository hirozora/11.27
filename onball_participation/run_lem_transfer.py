"""Build, fit, and score the four matched Unified-LEM experiments on non-test England matches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from evaluate import SEEDS
from run_ownership import run


def main(a):
    flags = [
        "--model-root",
        a.model_root,
        "--runs",
        a.runs,
        "--raw-root",
        a.raw_root,
        "--out",
        a.out,
    ]
    if a.stage == "all":
        a.out.mkdir(parents=True, exist_ok=False)
        run(a.out / "preflight.log", "test_lem_transfer.py")
        run(a.out / "build.log", "build_lem_transfer.py", *flags)
    assert len(a.devices) == len(set(a.devices))

    def lane(gpu, jobs):
        for view, seed in jobs:
            run(
                a.out / f"train_{view}_{seed}.log",
                "train_lem_transfer.py",
                *flags,
                "--view",
                view,
                "--seed",
                seed,
                "--device",
                f"cuda:{gpu}",
            )

    with ThreadPoolExecutor(len(a.devices)) as pool:
        for seeds in (SEEDS[1:],) if a.stage == "confirm" else (SEEDS[:1], SEEDS[1:]):
            jobs = [(v, s) for s in seeds for v in ("main", "lag")]
            futures = [
                pool.submit(lane, gpu, jobs[i :: len(a.devices)])
                for i, gpu in enumerate(a.devices)
            ]
            for future in futures:
                future.result()
    run(a.out / "score.log", "score_lem_transfer.py", "--out", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model-root", "runs", "raw-root", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    p.add_argument("--stage", choices=("all", "train", "confirm"), default="all")
    main(p.parse_args())
