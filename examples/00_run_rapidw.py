"""Localise one OGW damage case with RAPID or RAPID-W.

    python examples/00_run_rapidw.py --data-dir D:/path/to/arrays --damage D21 --method RAPID-W
    python examples/00_run_rapidw.py --damage 13 --method RAPID --beta 1.02

The folder must contain all_X_damaged.npy plus all_X_healthy.npy (raw) or
all_train_images.npy (processed); see docs/DATA.md.
"""

import argparse

from rapidw import OGW_DAMAGES, elliptical_distributions, localization_error, localize, pearson_sdc, rapid, rapid_w
from rapidw.data import damage_index, load_ogw
from rapidw.plotting import plot_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--damage", default="D21", help="D1..D28")
    ap.add_argument("--method", choices=("RAPID", "RAPID-W"), default="RAPID-W")
    ap.add_argument("--frequency", type=int, default=40)
    ap.add_argument("--beta", type=float, default=1.009)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--plot", default=None, help="optional output PNG")
    args = ap.parse_args()

    k = damage_index(args.damage)
    data = load_ogw(args.frequency, args.data_dir)

    # 1) signal difference coefficient of every path: 1 - |Pearson correlation|
    sdc = pearson_sdc(data.healthy[0], data.damaged[k])
    # 2)-3) elliptical distribution E_ij of every path on the 50 x 50 cm grid
    dist = elliptical_distributions(beta=args.beta)
    # 4) damage likelihood: RAPID  P = sum SDC*E   or   RAPID-W  P_W = P / (c + sum E)
    score = rapid(sdc, dist) if args.method == "RAPID" else rapid_w(sdc, dist, c=args.c)

    pred, true = localize(score), OGW_DAMAGES[k]
    print(f"{args.method} | D{k + 1} | true ({true[0]:g}, {true[1]:g}) cm | predicted ({pred[0]:g}, {pred[1]:g}) cm "
          f"| error {localization_error(true, pred):.2f} cm")
    if args.plot:
        plot_map(score, true_xy=true, predicted_xy=pred, title=f"{args.method}, D{k + 1}", path=args.plot)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
