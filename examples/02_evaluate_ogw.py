"""Compare RAPID, E-RAPID, RAPID-W and RAPID-W/Q on the OGW measurements.

Requires the pre-processed arrays (see docs/DATA.md):

    python examples/02_evaluate_ogw.py --data-dir path/to/arrays --frequency 40

Equivalent CLI: ``rapidw evaluate --data-dir ... --frequency 40 --out results/ogw --plot``
"""

import argparse

from rapidw.data import load_ogw
from rapidw.experiment import ExperimentConfig, run_experiment
from rapidw.plotting import plot_error_comparison


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--frequency", type=int, default=40)
    ap.add_argument("--beta", type=float, default=1.009)
    ap.add_argument("--out", default="results/example_ogw")
    args = ap.parse_args()

    data = load_ogw(args.frequency, args.data_dir)
    res = run_experiment(data.healthy, data.damaged, ExperimentConfig(beta=args.beta))
    for m, s in res.summary().items():
        print(f"{m:10s} mean error {s['mean_error_cm']:6.2f} cm | region A {s['acc_region_A_pct']:5.1f}% "
              f"| region B {s['acc_region_B_pct']:5.1f}%")
    print("min. distance vs. top-area fraction:")
    for m, curve in res.area_curves.items():
        print(f"  {m:10s}", " ".join(f"{v:5.2f}" for v in curve))
    out = res.save(args.out)
    plot_error_comparison(res.errors, out / "error_comparison.png")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
