"""Run the four paired models after both query-visible input archives have been built."""

from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
from evaluate import SEEDS
from run_ownership import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model-root", "runs", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    a = p.parse_args()
    assert len(set(a.devices)) == len(a.devices)
    common = ["--out", a.out, "--model-root", a.model_root, "--runs", a.runs]
    run(
        a.out / "acceptance.log",
        "check_seq2event_transfer.py",
        *common,
        "--device",
        f"cuda:{a.devices[0]}",
    )

    def lane(device, jobs):
        for view, seed in jobs:
            label = f"{view}_{seed}"
            flags = [
                *common,
                "--view",
                view,
                "--seed",
                seed,
                "--device",
                f"cuda:{device}",
            ]
            run(a.out / f"base_{label}.log", "train_seq2event_transfer.py", *flags)
            run(a.out / f"heads_{label}.log", "seq2event_fragments.py", *flags)

    with ThreadPoolExecutor(len(a.devices)) as pool:
        for seeds in (SEEDS[:1], SEEDS[1:]):
            jobs = [(v, s) for s in seeds for v in ("main", "lag")]
            futures = [
                pool.submit(lane, d, jobs[i :: len(a.devices)])
                for i, d in enumerate(a.devices)
            ]
            for f in futures:
                f.result()
    run(a.out / "score.log", "score_seq2event_transfer.py", "--out", a.out)


if __name__ == "__main__":
    main()
