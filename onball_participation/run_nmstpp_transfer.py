"""Run the five chronological NMSTPP arms, development only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from run_ownership import run
from evaluate import SEEDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model-root", "runs", "out", "participants"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    a = p.parse_args()
    assert len(set(a.devices)) == len(a.devices)
    common = ["--model-root", a.model_root, "--runs", a.runs, "--out", a.out]
    a.out.mkdir(parents=True, exist_ok=False)
    run(a.out / "build.log", "build_nmstpp.py", *common)
    run(
        a.out / "acceptance.log",
        "check_nmstpp_transfer.py",
        *common,
        "--device",
        f"cuda:{a.devices[0]}",
    )
    run(a.out / "direction_tests.log", "test_pass_direction_heads.py")
    (a.out / "directions").mkdir()

    def lane(device, jobs):
        for view, seed in jobs:
            name = f"{view}_{seed}"
            flags = ["--view", view, "--seed", seed, "--device", f"cuda:{device}"]
            run(
                a.out / f"base_{name}.log",
                "train_nmstpp_transfer.py",
                *common,
                "--participants",
                a.participants,
                *flags,
            )
            run(a.out / f"heads_{name}.log", "nmstpp_heads.py", *common, *flags)

    with ThreadPoolExecutor(len(a.devices)) as pool:
        for seeds in (SEEDS[:1], SEEDS[1:]):
            jobs = [(v, s) for s in seeds for v in ("main", "lag")]
            futures = [
                pool.submit(lane, gpu, jobs[k :: len(a.devices)])
                for k, gpu in enumerate(a.devices)
            ]
            for future in futures:
                future.result()
    run(
        a.out / "score.log",
        "score_nmstpp_transfer.py",
        "--out",
        a.out,
        "--participants",
        a.participants,
    )


if __name__ == "__main__":
    main()
