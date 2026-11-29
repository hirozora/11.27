"""Run the two paired direction heads and score the complete chronological study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

from evaluate import SEEDS
from run_ownership import HERE, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model-root", "runs", "transfer", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    a = p.parse_args()
    assert len(set(a.devices)) == len(a.devices)
    a.out.mkdir(parents=True, exist_ok=False)
    copyfile(HERE / "PASS_DIRECTION_HEADS.md", a.out / "PROTOCOL.md")
    run(
        a.out / "visibility.log",
        "check_seq2event_transfer.py",
        "--model-root",
        a.model_root,
        "--runs",
        a.runs,
        "--out",
        a.transfer,
        "--device",
        f"cuda:{a.devices[0]}",
    )
    run(a.out / "acceptance.log", "test_pass_direction_heads.py")
    jobs = [(v, s) for s in SEEDS for v in ("main", "lag")]

    def lane(device, jobs):
        for view, seed in jobs:
            run(
                a.out / f"{view}_{seed}.log",
                "train_pass_direction_heads.py",
                "--model-root",
                a.model_root,
                "--runs",
                a.runs,
                "--transfer",
                a.transfer,
                "--out",
                a.out,
                "--device",
                f"cuda:{device}",
                "--view",
                view,
                "--seed",
                seed,
            )

    with ThreadPoolExecutor(len(a.devices)) as pool:
        futures = [
            pool.submit(lane, g, jobs[j :: len(a.devices)])
            for j, g in enumerate(a.devices)
        ]
        for f in futures:
            f.result()
    run(a.out / "score.log", "score_pass_direction_heads.py", "--out", a.out)


if __name__ == "__main__":
    main()
