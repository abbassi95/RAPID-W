"""Synthetic walk-through of RAPID vs RAPID-W (no measurement data needed).

Reproduces qualitatively paper Fig. 2a (random SDCs -> RAPID peaks where
ellipses intersect) and Fig. 3 (beta dependency of P, W and P_W).

    python examples/01_synthetic_demo.py --out results/example_synthetic
"""

import argparse
from pathlib import Path

import numpy as np

from rapidw import OGW_DAMAGES, damage_map, elliptical_distributions, localize
from rapidw.experiment import beta_sensitivity
from rapidw.plotting import plot_beta_sensitivity, plot_map
from rapidw.synthetic import random_sdc, synthetic_sdc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/example_synthetic")
    ap.add_argument("--beta", type=float, default=1.02)
    args = ap.parse_args()
    out = Path(args.out)

    dist = elliptical_distributions(beta=args.beta)

    # 1) non-diagnostic random SDCs
    sdc = random_sdc(rng=0)
    for m in ("RAPID", "RAPID-W"):
        s = damage_map(sdc, m, distributions=dist)
        plot_map(s, predicted_xy=localize(s), title=f"{m}, random SDC", path=out / f"random_sdc_{m}.png")

    # 2) synthetic damage D13
    xy = OGW_DAMAGES[12]
    sdc = synthetic_sdc(xy, noise=0.02, rng=1)
    for m in ("RAPID", "E-RAPID", "RAPID-W"):
        s = damage_map(sdc, m, distributions=dist)
        pred = localize(s)
        print(f"{m:8s} predicted {pred}, error {np.hypot(*(pred - xy)):.2f} cm")
        plot_map(s, true_xy=xy, predicted_xy=pred, title=f"{m}, synthetic D13", path=out / f"D13_{m}.png")

    # 3) beta sensitivity at three points (grid indices = cm)
    pts = [(8, 8), (16, 16), (25, 25)]
    res = beta_sensitivity(random_sdc(rng=2), pts, np.linspace(1.005, 1.1, 20))
    plot_beta_sensitivity(res, [f"({i},{j}) cm" for i, j in pts], path=out / "beta_sensitivity.png")
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
