"""Generate the figures shown in the README (``rapidw figures``).

Method figures need no data; result figures need the OGW arrays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .core import DEFAULT_BETA, elliptical_distributions, localize, rapid, rapid_w
from .geometry import OGW_DAMAGES, Grid, ogw_network
from .plotting import _plt, plot_area_curves, plot_beta_sensitivity, plot_error_comparison
from .synthetic import random_sdc

# one case where the weighting helps, one easy case, one failure case of RAPID-W
EXAMPLE_DAMAGES = ("D21", "D27", "D13")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    _plt().close(fig)
    return path


def _plate(ax, net, damages=True, labels=True):
    t = net.transducers
    ax.scatter(t[:6, 0], t[:6, 1], c="tab:blue", marker="o", s=45, label="actuators T1-T6", zorder=3)
    ax.scatter(t[6:, 0], t[6:, 1], c="tab:green", marker="D", s=40, label="sensors T7-T12", zorder=3)
    if labels:
        for k, (x, y) in enumerate(t, start=1):
            ax.annotate(f"T{k}", (x, y), textcoords="offset points", xytext=(0, 7 if y > 25 else -13),
                        ha="center", fontsize=7)
    if damages:
        ax.scatter(OGW_DAMAGES[:, 0], OGW_DAMAGES[:, 1], c="red", marker="x", s=25, label="damages D1-D28", zorder=3)
    ax.set(xlim=(0, 50), ylim=(0, 50), xlabel="x (cm)", ylabel="y (cm)", aspect="equal")


def fig_geometry(out: Path) -> Path:
    plt = _plt()
    net = ogw_network()
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    a, s = net.path_endpoints()
    for p, q in zip(a, s):
        ax.plot([p[0], q[0]], [p[1], q[1]], c="0.75", lw=0.7, zorder=1)
    _plate(ax, net)
    for k in (0, 4, 12, 20, 24):
        ax.annotate(f"D{k + 1}", OGW_DAMAGES[k], textcoords="offset points", xytext=(5, 3), fontsize=7, color="red")
    ax.set_title("OGW CFRP plate: 36 actuator-sensor paths")
    ax.legend(loc="center right", fontsize=7, framealpha=0.9)
    return _save(fig, out / "geometry.png")


def fig_principle(out: Path, beta: float = 1.05) -> Path:
    """E for one path, sum of E (intersection bias), and RAPID vs RAPID-W with equal SDCs."""
    plt = _plt()
    net, grid = ogw_network(), Grid()
    dist = elliptical_distributions(net, grid, beta)
    sdc = np.full(net.n_paths, 0.5)
    panels = [
        (dist[0 * 6 + 3], f"(a) $E_{{1,10}}$ of path T1-T10, β={beta}"),
        (dist.sum(axis=0), r"(b) $\sum_{ij} E_{ij}$ (path overlap)"),
        (rapid(sdc, dist), "(c) RAPID $P$, all SDC = 0.5"),
        (rapid_w(sdc, dist, c=1.0), "(d) RAPID-W $P_W$, all SDC = 0.5"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), layout="constrained")
    for n, (ax, (img, title)) in enumerate(zip(axes, panels)):
        im = ax.imshow(img.T, origin="lower", extent=(0, 49, 0, 49), cmap="viridis")
        _plate(ax, net, damages=False, labels=False)
        ax.set_title(title, fontsize=10)
        if n:
            ax.set_ylabel("")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Without any damage information, RAPID favours regions where many ellipses overlap; RAPID-W does not",
                 fontsize=11)
    return _save(fig, out / "principle.png")


def fig_random_sdc(out: Path, beta: float = DEFAULT_BETA, n_trials: int = 500) -> Path:
    """Where does the maximum land for random (non-diagnostic) SDCs?  (paper Fig. 2a)"""
    plt = _plt()
    net, grid = ogw_network(), Grid()
    dist = elliptical_distributions(net, grid, beta)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    for ax, (name, fn) in zip(axes, (("RAPID", rapid), ("RAPID-W", lambda s, d: rapid_w(s, d, 1.0)))):
        hits = np.zeros(grid.shape)
        for _ in range(n_trials):
            i, j = np.unravel_index(np.argmax(fn(random_sdc(rng=rng), dist)), grid.shape)
            hits[i, j] += 1
        im = ax.imshow(np.log1p(hits).T, origin="lower", extent=(0, 49, 0, 49), cmap="magma")
        _plate(ax, net, damages=False, labels=False)
        ax.set_title(f"{name}: location of the maximum\nfor {n_trials} random SDC vectors", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log(1 + count)")
    return _save(fig, out / "random_sdc_maxima.png")


def fig_beta(out: Path) -> Path:
    from .experiment import beta_sensitivity

    pts = [(8, 8), (16, 16), (25, 25)]
    res = beta_sensitivity(random_sdc(rng=2), pts, np.linspace(1.005, 1.1, 20))
    fig = plot_beta_sensitivity(res, [f"({i}, {j}) cm" for i, j in pts])
    fig.axes[0].set_title("(a) RAPID score P")
    fig.axes[1].set_title("(b) weight W")
    fig.axes[2].set_title(r"(c) RAPID-W score $P_W$")
    return _save(fig, out / "beta_sensitivity.png")


def fig_results(out: Path, data_dir=None, frequency_khz: int = 40, beta: float = DEFAULT_BETA,
                healthy: str = "auto") -> list[Path]:
    from .data import damage_index, load_ogw
    from .experiment import ExperimentConfig, run_experiment

    plt = _plt()
    data = load_ogw(frequency_khz, data_dir, healthy)
    cfg = ExperimentConfig(beta=beta)
    res = run_experiment(data.healthy, data.damaged, cfg)
    files = []

    # localisation examples: rows = damages, cols = methods
    methods = ("RAPID", "RAPID-W", "RAPID-W/Q")
    net = ogw_network()
    fig, axes = plt.subplots(len(EXAMPLE_DAMAGES), len(methods), figsize=(4.1 * len(methods), 3.9 * len(EXAMPLE_DAMAGES)))
    for r, dname in enumerate(EXAMPLE_DAMAGES):
        k = damage_index(dname)
        for c, m in enumerate(methods):
            ax = axes[r, c]
            s = res.maps[m][k]
            ax.imshow((s / s.max()).T, origin="lower", extent=(0, 49, 0, 49), cmap="viridis", vmin=0, vmax=1)
            _plate(ax, net, damages=False, labels=False)
            pred = res.predictions[m][k]
            ax.scatter(*OGW_DAMAGES[k], c="red", marker="x", s=120, linewidths=2.5, zorder=4)
            ax.scatter(*pred, facecolors="none", edgecolors="orange", s=180, linewidths=2, zorder=4)
            ax.set_title(f"{dname}, {m}: error {res.errors[m][k]:.1f} cm", fontsize=10)
            if r < len(EXAMPLE_DAMAGES) - 1:
                ax.set_xlabel("")
            if c > 0:
                ax.set_ylabel("")
    fig.suptitle(f"Damage maps at {frequency_khz} kHz, β = {beta}  (red cross: true damage, orange circle: prediction)")
    files.append(_save(fig, out / "localization_examples.png"))

    # per-damage errors
    fig, ax = plt.subplots(figsize=(12, 3.8))
    order = ("RAPID", "E-RAPID", "RAPID-W", "RAPID-W/Q")
    w = 0.2
    x = np.arange(28)
    for n, m in enumerate(order):
        ax.bar(x + (n - 1.5) * w, res.errors[m], width=w, label=f"{m} (mean {np.mean(res.errors[m]):.2f} cm)")
    ax.set_xticks(x, [f"D{i + 1}" for i in x], fontsize=8)
    ax.set_ylabel("localisation error (cm)")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    files.append(_save(fig, out / "errors_per_damage.png"))

    fig = plot_error_comparison({m: res.errors[m] for m in order})
    fig.axes[0].set_title(f"Localisation error over D1-D28 ({frequency_khz} kHz)")
    files.append(_save(fig, out / "error_comparison.png"))

    fig = plot_area_curves({m: res.area_curves[m] for m in order}, cfg.area_fractions)
    files.append(_save(fig, out / "area_curves.png"))

    summary = {"frequency_khz": frequency_khz, "beta": beta, "summary": res.summary(),
               "area_fractions": list(cfg.area_fractions), "area_curves": res.area_curves}
    (out / "results_summary.json").write_text(json.dumps(summary, indent=2))
    files.append(out / "results_summary.json")
    return files


def make_all(out_dir="docs/figures", data_dir=None, frequency_khz: int = 40, beta: float = DEFAULT_BETA,
             healthy: str = "auto") -> list[Path]:
    out = Path(out_dir)
    files = [fig_geometry(out), fig_principle(out), fig_random_sdc(out, beta), fig_beta(out)]
    try:
        files += fig_results(out, data_dir, frequency_khz, beta, healthy)
    except FileNotFoundError as exc:
        print(f"skipping result figures: {exc}")
    return files
