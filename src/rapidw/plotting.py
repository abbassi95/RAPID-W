"""Matplotlib figures (optional dependency: ``pip install rapidw[plot]``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import Grid, SensorNetwork, ogw_network


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting requires matplotlib: pip install 'rapidw[plot]'") from exc
    return plt


def plot_map(
    score: np.ndarray,
    *,
    true_xy=None,
    predicted_xy=None,
    title: str = "",
    network: SensorNetwork | None = None,
    grid: Grid | None = None,
    path: str | Path | None = None,
):
    plt = _plt()
    network = network or ogw_network()
    grid = grid or Grid()
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    m = np.max(score)
    extent = (grid.x_coords[0], grid.x_coords[-1], grid.y_coords[0], grid.y_coords[-1])
    im = ax.imshow((score / m if m > 0 else score).T, origin="lower", extent=extent, cmap="viridis")
    act_ids = sorted({a for a, _ in network.pairs})
    sen_ids = sorted({s for _, s in network.pairs})
    t = network.transducers
    ax.scatter(t[np.array(act_ids) - 1, 0], t[np.array(act_ids) - 1, 1], c="tab:blue", marker="o", label="Actuator")
    ax.scatter(t[np.array(sen_ids) - 1, 0], t[np.array(sen_ids) - 1, 1], c="tab:green", marker="D", label="Sensor")
    if true_xy is not None:
        ax.scatter(*true_xy, c="red", marker="x", s=110, label="Damage")
    if predicted_xy is not None:
        ax.scatter(*predicted_xy, facecolors="none", edgecolors="orange", marker="o", s=140, label="Prediction")
    ax.set(xlabel="x (cm)", ylabel="y (cm)", title=title)
    ax.legend(loc="upper right", fontsize=7)
    fig.colorbar(im, ax=ax, label="normalised score")
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_maps_side_by_side(
    maps: dict[str, np.ndarray],
    *,
    true_xy=None,
    title: str = "",
    network: SensorNetwork | None = None,
    grid: Grid | None = None,
    path: str | Path | None = None,
):
    """One panel per method (each normalised to its own maximum)."""
    plt = _plt()
    from .core import localize

    network = network or ogw_network()
    grid = grid or Grid()
    n = len(maps)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0), squeeze=False)
    extent = (grid.x_coords[0], grid.x_coords[-1], grid.y_coords[0], grid.y_coords[-1])
    t = network.transducers
    for ax, (name, score) in zip(axes[0], maps.items()):
        m = np.max(score)
        ax.imshow((score / m if m > 0 else score).T, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=1)
        ax.scatter(t[:6, 0], t[:6, 1], c="tab:blue", marker="o", s=25)
        ax.scatter(t[6:, 0], t[6:, 1], c="tab:green", marker="D", s=25)
        pred = localize(score, grid)
        if true_xy is not None:
            ax.scatter(*true_xy, c="red", marker="x", s=110, linewidths=2.5, label="true damage")
            err = float(np.hypot(*(pred - np.asarray(true_xy))))
            ax.set_title(f"{name}  (error {err:.1f} cm)", fontsize=10)
        else:
            ax.set_title(name, fontsize=10)
        ax.scatter(*pred, facecolors="none", edgecolors="orange", marker="o", s=160, linewidths=2, label="prediction")
        ax.set_xlabel("x (cm)")
    axes[0][0].set_ylabel("y (cm)")
    axes[0][0].legend(loc="center left", fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_area_curves(curves: dict[str, list[float]], fractions, path: str | Path | None = None):
    """Mean min. distance vs. size of the top-scoring area (paper Fig. 5b)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, vals in curves.items():
        ax.plot(np.asarray(fractions) * 100, vals, marker="o", label=name)
    ax.set(xlabel="top-scoring area (% of plate)", ylabel="mean min. distance (cm)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_error_comparison(errors: dict[str, np.ndarray], path: str | Path | None = None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(errors)
    ax.boxplot([errors[n] for n in names], showmeans=True)
    ax.set_xticks(range(1, len(names) + 1), names)
    ax.set_ylabel("localisation error (cm)")
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_beta_sensitivity(result: dict[str, np.ndarray], labels: list[str], path: str | Path | None = None):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key in zip(axes, ("P", "W", "P_W")):
        for k, lab in enumerate(labels):
            ax.plot(result["beta"], result[key][:, k], label=lab)
        ax.set(xlabel="beta", title=key)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
