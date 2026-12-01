"""Select the full spatial model internally and forecast the 57 development matches."""
import argparse
from pathlib import Path

from formal_data import SEEDS
from train_spatial import dataset
from train_structured_dev import VIEWS, fit, refit_model, save_forecasts, select_model


def run(a):
    full = a.arm == "team_joint"
    assert full or (a.view == "main" and a.start_recipe == 0)
    dest = a.out / a.view / f"{a.arm}_{a.seed}"
    if full:
        train, valid = dataset(a, 88, 199), dataset(a, 199, 266)
        old = a.internal / f"{a.view}_{a.arm}_{a.seed}"
        recipe, epoch, temperature = select_model(
            a.arm, a.seed, train, valid, dest, old / "curve.json", old / "r2_e120.pt",
            spatial=True, start_recipe=a.start_recipe
        )
        del train, valid
    train, dev = dataset(a, 88, 266), dataset(a, 266, 323)
    if full:
        refit_model(a.arm, a.seed, train, dev, dest, recipe, epoch, temperature,
                    fixed=a.view == "main", spatial=True)
    else:
        final = dest / "refit"
        final.mkdir(parents=True)
        net, _ = fit(a.arm, a.seed, train, 2, 120, final, [120], spatial=True)
        save_forecasts(net.eval(), dev, 1., dest / "dev_fixed.npz")
    print("finished", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("formal", "events", "internal", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--view", required=True, choices=VIEWS)
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.add_argument("--arm", required=True, choices=("team_joint", "team_joint_no_profile"))
    p.add_argument("--start-recipe", type=int, choices=range(4), default=0,
                   help="Resume after the explicitly completed search recipes in this run directory.")
    p.add_argument("--device", required=True)
    run(p.parse_args())
