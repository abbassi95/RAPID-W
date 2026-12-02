"""Command-line interface.

    rapidw run      --data-dir DIR --damage D13 --method RAPID-W   # one damage case
    rapidw evaluate --data-dir DIR --frequency 40                  # all 28 cases, all methods
    rapidw figures  --data-dir DIR --out docs/figures              # README figures
    rapidw gifs     --data-dir DIR --out docs/figures              # README animations
    rapidw demo                                                    # synthetic, no data needed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .core import DEFAULT_BETA, DEFAULT_C, damage_map, elliptical_distributions, localize
from .geometry import OGW_DAMAGES
from .metrics import localization_error

RUN_METHODS = ("RAPID", "RAPID-W", "E-RAPID", "RAPID-W/Q")


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", default=None, help="folder with the .npy arrays (or set RAPIDW_DATA_DIR)")
    p.add_argument("--healthy", choices=("auto", "processed", "raw"), default="auto",
                   help="baseline file: all_train_images.npy (processed) or all_X_healthy.npy (raw)")
    p.add_argument("--frequency", type=int, default=40, help="excitation frequency in kHz (40-260, step 20)")
    p.add_argument("--beta", type=float, default=DEFAULT_BETA, help="ellipse shape parameter (> 1)")
    p.add_argument("--c", type=float, default=DEFAULT_C, help="offset of the weighting function W")
    p.add_argument("--baseline-index", type=int, default=0, help="healthy baseline used for the Pearson SDC")


def _method_name(s: str) -> str:
    key = s.strip().upper()
    aliases = {"RAPIDW": "RAPID-W", "RAPID_W": "RAPID-W", "ERAPID": "E-RAPID", "E_RAPID": "E-RAPID",
               "RAPID-WQ": "RAPID-W/Q", "RAPIDWQ": "RAPID-W/Q", "RAPID-W-Q": "RAPID-W/Q", "RAPID_W_Q": "RAPID-W/Q"}
    key = aliases.get(key, key)
    if key not in RUN_METHODS:
        raise argparse.ArgumentTypeError(f"unknown method {s!r}; choose from {', '.join(RUN_METHODS)}")
    return key


def _run(args: argparse.Namespace) -> int:
    from .data import damage_index, load_ogw
    from .sdc import QIndexSDC, pearson_sdc

    k = damage_index(args.damage)
    data = load_ogw(args.frequency, args.data_dir, args.healthy)
    true_xy = OGW_DAMAGES[k]
    dist = elliptical_distributions(beta=args.beta)
    test = data.damaged[k]
    maps = {}
    for m in args.method:
        if m == "RAPID-W/Q":
            sdc = QIndexSDC(args.q_components).fit(data.healthy).transform(test)
            maps[m] = damage_map(sdc, "RAPID-W", distributions=dist, c=args.c)
        else:
            sdc = pearson_sdc(data.healthy[args.baseline_index], test)
            maps[m] = damage_map(sdc, m, distributions=dist, c=args.c, blur_sigma=args.blur_sigma)

    print(f"D{k + 1} at {data.frequency_khz} kHz, beta={args.beta}, true position = "
          f"({true_xy[0]:g}, {true_xy[1]:g}) cm   [healthy: {data.healthy_source}]")
    for m, s in maps.items():
        pred = localize(s)
        print(f"  {m:10s} predicted ({pred[0]:g}, {pred[1]:g}) cm   error {localization_error(true_xy, pred):6.2f} cm")
    if args.plot:
        from .plotting import plot_maps_side_by_side

        out = Path(args.plot)
        plot_maps_side_by_side(maps, true_xy=true_xy, title=f"D{k + 1}, {data.frequency_khz} kHz, beta={args.beta}",
                               path=out)
        print(f"Figure saved to {out}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from .data import load_ogw
    from .experiment import ExperimentConfig, run_experiment

    data = load_ogw(args.frequency, args.data_dir, args.healthy)
    cfg = ExperimentConfig(beta=args.beta, c=args.c, baseline_index=args.baseline_index,
                           e_rapid_blur_sigma=args.blur_sigma, q_components=args.q_components)
    res = run_experiment(data.healthy, data.damaged, cfg)
    print(f"OGW evaluation at {data.frequency_khz} kHz, beta={args.beta}, c={args.c}")
    print(f"{'method':10s} {'mean':>7s} {'median':>7s} {'accA%':>6s} {'accB%':>6s}")
    for m, s in res.summary().items():
        print(f"{m:10s} {s['mean_error_cm']:7.2f} {s['median_error_cm']:7.2f} "
              f"{s['acc_region_A_pct']:6.1f} {s['acc_region_B_pct']:6.1f}")
    if args.out:
        out = res.save(Path(args.out) / f"f{data.frequency_khz:03d}kHz")
        if args.plot:
            from .plotting import plot_error_comparison, plot_map

            plot_error_comparison(res.errors, out / "error_comparison.png")
            for m, maps in res.maps.items():
                for k in range(len(maps)):
                    plot_map(maps[k], true_xy=OGW_DAMAGES[k], predicted_xy=res.predictions[m][k],
                             title=f"{m} D{k + 1}", path=out / "maps" / f"{m.replace('/', '_')}_D{k + 1:02d}.png")
        print(f"Results written to {out}")
    return 0


def _figures(args: argparse.Namespace) -> int:
    from .figures import make_all

    files = make_all(args.out, data_dir=args.data_dir, frequency_khz=args.frequency, beta=args.beta,
                     healthy=args.healthy)
    for f in files:
        print(f"wrote {f}")
    return 0


def _gifs(args: argparse.Namespace) -> int:
    from .animations import make_gifs

    for f in make_gifs(args.out, data_dir=args.data_dir, frequency_khz=args.frequency, beta=args.beta,
                       damage=args.damage, healthy=args.healthy, explain_damage=args.explain_damage):
        print(f"wrote {f} ({f.stat().st_size / 1e6:.1f} MB)")
    return 0


def _demo(args: argparse.Namespace) -> int:
    from .synthetic import synthetic_sdc

    dist = elliptical_distributions(beta=args.beta)
    rows = []
    for k, xy in enumerate(OGW_DAMAGES):
        sdc = synthetic_sdc(xy, noise=args.noise, rng=args.seed + k)
        row = {"damage": f"D{k + 1}"}
        for m in ("RAPID", "E-RAPID", "RAPID-W"):
            row[m] = float(localization_error(xy, localize(damage_map(sdc, m, distributions=dist, c=args.c))))
        rows.append(row)
    means = {m: float(np.mean([r[m] for r in rows])) for m in ("RAPID", "E-RAPID", "RAPID-W")}
    print("Synthetic demo (synthetic SDCs, no measurement data)")
    print(f"beta={args.beta}, c={args.c}, noise={args.noise}")
    for m, v in means.items():
        print(f"  {m:8s} mean localisation error: {v:6.2f} cm")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "demo_summary.json").write_text(json.dumps({"mean_error_cm": means, "cases": rows}, indent=2))
        print(f"Results written to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rapidw", description="RAPID / RAPID-W guided-wave damage localisation")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="localise one damage case with the chosen method(s)")
    _add_data_args(r)
    r.add_argument("--damage", default="D1", help="damage case D1..D28 (or 1..28), numbering as in the paper")
    r.add_argument("--method", nargs="+", type=_method_name, default=["RAPID-W"],
                   help="one or more of RAPID, RAPID-W, E-RAPID, RAPID-W/Q")
    r.add_argument("--blur-sigma", type=float, default=0.0, help="E-RAPID Gaussian blur (grid cells)")
    r.add_argument("--q-components", type=int, default=None, help="PCA components for RAPID-W/Q")
    r.add_argument("--plot", default=None, metavar="FILE.png", help="save a side-by-side figure")
    r.set_defaults(func=_run)

    e = sub.add_parser("evaluate", help="compare all methods on all 28 damage cases")
    _add_data_args(e)
    e.add_argument("--blur-sigma", type=float, default=0.0)
    e.add_argument("--q-components", type=int, default=None)
    e.add_argument("--out", default=None)
    e.add_argument("--plot", action="store_true")
    e.set_defaults(func=_evaluate)

    f = sub.add_parser("figures", help="regenerate the figures shown in the README")
    _add_data_args(f)
    f.add_argument("--out", default="docs/figures")
    f.set_defaults(func=_figures)

    g = sub.add_parser("gifs", help="regenerate the animated GIFs shown in the README")
    _add_data_args(g)
    g.add_argument("--damage", default="D27", help="damage case for the path and beta animations")
    g.add_argument("--explain-damage", default="D21", help="damage case for the step-by-step animation")
    g.add_argument("--out", default="docs/figures")
    g.set_defaults(func=_gifs)

    d = sub.add_parser("demo", help="synthetic SDCs on the OGW geometry (no data needed)")
    d.add_argument("--beta", type=float, default=DEFAULT_BETA)
    d.add_argument("--c", type=float, default=DEFAULT_C)
    d.add_argument("--noise", type=float, default=0.02)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", default=None)
    d.set_defaults(func=_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
