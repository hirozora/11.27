"""Run diagnostics and development scoring after the four training workers finish."""

import argparse
from pathlib import Path
import subprocess
import sys
import time
from score_formal import TRACKS, VIEWS


def finish(a):
    workers = [
        (t, v, pid)
        for (t, v), pid in zip(
            ((t, v) for t in TRACKS for v in VIEWS), a.pids, strict=True
        )
    ]
    for t, v, pid in workers:
        final = a.root / "runs" / t / v / "uniform_20260717" / "dev_macro.npz"
        while True:
            stat = Path(f"/proc/{pid}/stat")
            try:
                live = stat.read_text().split(") ")[1][0] != "Z"
            except FileNotFoundError:
                live = False
            if not live:
                break
            time.sleep(30)
        if not final.is_file():
            raise RuntimeError(f"{t}/{v} exited without completing its event runs")

    def invoke(script, *args):
        subprocess.run(
            [sys.executable, "-Bu", script, "--root", str(a.root), *args], check=True
        )

    invoke("formal_diagnostics.py", "--device", a.device)
    invoke("score_formal.py", "--split", "dev")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--pids", nargs=4, type=int, required=True)
    finish(p.parse_args())
