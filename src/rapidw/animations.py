"""Animated GIFs for the README (``rapidw gifs``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import DEFAULT_BETA, elliptical_distributions, localize, rapid, rapid_w
from .geometry import OGW_DAMAGES, OGW_PAIRS, ogw_network
from .metrics import localization_error
from .plotting import _plt

EXTENT = (0, 49, 0, 49)
DPI = 110
LEGEND = "red cross: true damage position, white circle: predicted position (maximum of the map)"


def _writer(fps: int):
    from matplotlib.animation import PillowWriter

    return PillowWriter(fps=fps)


def _plate(ax, small=False):
    t = ogw_network().transducers
    s = 18 if small else 28
    ax.scatter(t[:6, 0], t[:6, 1], c="tab:blue", marker="o", s=s, zorder=3)
    ax.scatter(t[6:, 0], t[6:, 1], c="tab:green", marker="D", s=s * 0.8, zorder=3)
    ax.set(xlim=(0, 50), ylim=(0, 50), aspect="equal")
    ax.set_xticks([0, 25, 50])
    ax.set_yticks([0, 25, 50])
    ax.tick_params(labelsize=8)
    ax.set_xlabel("x (cm)", fontsize=9)
    ax.set_ylabel("y (cm)", fontsize=9)


def _markers(ax, true_xy, pred_xy):
    a = ax.scatter(*true_xy, c="#ff1a1a", marker="X", s=140, edgecolors="black", linewidths=0.8, zorder=6)
    b = ax.scatter(*pred_xy, facecolors="none", edgecolors="white", s=260, linewidths=3, zorder=5)
    return a, b


def _norm(img):
    m = img.max()
    return img / m if m > 0 else img


def gif_path_buildup(sdc: np.ndarray, damage: int, out: Path, beta: float = DEFAULT_BETA, fps: int = 4) -> Path:
    """Add the 36 paths one by one and show P, W and P_W = P / W."""
    plt = _plt()
    dist = elliptical_distributions(beta=beta)
    p_final = rapid(sdc, dist)
    w_final = 1.0 + dist.sum(axis=0)
    pw_final = p_final / w_final
    true_xy = OGW_DAMAGES[damage]
    t = ogw_network().transducers

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.3), dpi=DPI, layout="constrained")
    titles = ("RAPID score P", "weight W = 1 + sum of E", "RAPID-W score P / W")
    ims = []
    for ax, title in zip(axes, titles):
        ims.append(ax.imshow(np.zeros((50, 50)), origin="lower", extent=EXTENT, cmap="viridis", vmin=0, vmax=1))
        _plate(ax)
        ax.set_title(title, fontsize=11)
    (line,) = axes[0].plot([], [], c="white", lw=1.5, zorder=4)
    map_axes = (axes[0], axes[2])
    for ax in map_axes:
        ax.scatter(*true_xy, c="#ff1a1a", marker="X", s=140, edgecolors="black", linewidths=0.8, zorder=6)
    preds = [ax.scatter([], [], facecolors="none", edgecolors="white", s=260, linewidths=3, zorder=5) for ax in map_axes]
    fig.supxlabel(LEGEND, fontsize=9)
    sup = fig.suptitle("")

    n = len(OGW_PAIRS)
    frames = list(range(1, n + 1)) + [n] * 8
    writer = _writer(fps)
    path = out / "rapid_w_path_buildup.gif"
    with writer.saving(fig, str(path), dpi=DPI):
        for k in frames:
            p = np.tensordot(sdc[:k], dist[:k], axes=(0, 0))
            w = 1.0 + dist[:k].sum(axis=0)
            pw = p / w
            ims[0].set_data((p / p_final.max()).T)
            ims[1].set_data((w / w_final.max()).T)
            ims[2].set_data(_norm(pw).T)
            a, s = OGW_PAIRS[k - 1]
            line.set_data([t[a - 1, 0], t[s - 1, 0]], [t[a - 1, 1], t[s - 1, 1]])
            if k == n:
                line.set_data([], [])
                for ax_pred, img in zip(preds, (p, pw)):
                    ax_pred.set_offsets([localize(img)])
                err_p = localization_error(true_xy, localize(p))
                err_w = localization_error(true_xy, localize(pw))
                sup.set_text(f"Damage D{damage + 1}, all 36 paths: error RAPID {err_p:.1f} cm, RAPID-W {err_w:.1f} cm")
            else:
                sup.set_text(f"Damage D{damage + 1}, path T{a}-T{s} added ({k} of {n}), SDC = {sdc[k - 1]:.3f}")
            writer.grab_frame()
    plt.close(fig)
    return path


def gif_beta_sweep(sdc: np.ndarray, damage: int, out: Path, betas=None, fps: int = 5) -> Path:
    """RAPID and RAPID-W maps of one damage case while beta changes."""
    plt = _plt()
    betas = np.linspace(1.003, 1.08, 34) if betas is None else np.asarray(betas)
    true_xy = OGW_DAMAGES[damage]
    maps = {"RAPID": [], "RAPID-W": []}
    for b in betas:
        dist = elliptical_distributions(beta=float(b))
        maps["RAPID"].append(rapid(sdc, dist))
        maps["RAPID-W"].append(rapid_w(sdc, dist))
    errs = {m: [localization_error(true_xy, localize(v)) for v in maps[m]] for m in maps}

    fig = plt.figure(figsize=(11, 4.3), dpi=DPI, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])
    ax_r, ax_w, ax_e = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    ims, preds = {}, {}
    for ax, m in ((ax_r, "RAPID"), (ax_w, "RAPID-W")):
        ims[m] = ax.imshow(np.zeros((50, 50)), origin="lower", extent=EXTENT, cmap="viridis", vmin=0, vmax=1)
        _plate(ax)
        _, preds[m] = _markers(ax, true_xy, true_xy)
    colors = {"RAPID": "tab:blue", "RAPID-W": "tab:red"}
    lines = {m: ax_e.plot([], [], c=colors[m], lw=2, marker="o", ms=3, label=m)[0] for m in maps}
    ax_e.set(xlim=(betas[0], betas[-1]), ylim=(0, max(max(v) for v in errs.values()) * 1.15),
             xlabel="shape parameter beta", ylabel="localisation error (cm)")
    ax_e.grid(alpha=0.3)
    ax_e.legend(loc="center right")
    vline = ax_e.axvline(betas[0], c="0.5", ls="--", lw=1)
    fig.supxlabel(LEGEND, fontsize=9)
    sup = fig.suptitle("")

    frames = list(range(len(betas))) + [len(betas) - 1] * 6
    writer = _writer(fps)
    path = out / "beta_sweep.gif"
    with writer.saving(fig, str(path), dpi=DPI):
        for i in frames:
            for ax, m in ((ax_r, "RAPID"), (ax_w, "RAPID-W")):
                ims[m].set_data(_norm(maps[m][i]).T)
                preds[m].set_offsets([localize(maps[m][i])])
                ax.set_title(f"{m}: error {errs[m][i]:.1f} cm", fontsize=11)
            for m in maps:
                lines[m].set_data(betas[: i + 1], errs[m][: i + 1])
            vline.set_xdata([betas[i], betas[i]])
            sup.set_text(f"Damage D{damage + 1}, 40 kHz, beta = {betas[i]:.3f}")
            writer.grab_frame()
    plt.close(fig)
    return path


def gif_all_damages(sdc: np.ndarray, out: Path, beta: float = DEFAULT_BETA, fps: int = 1) -> Path:
    """RAPID and RAPID-W maps for D1 to D28 with the running mean error."""
    plt = _plt()
    dist = elliptical_distributions(beta=beta)
    p_all, pw_all = rapid(sdc, dist), rapid_w(sdc, dist)
    e_p = localization_error(OGW_DAMAGES, localize(p_all))
    e_w = localization_error(OGW_DAMAGES, localize(pw_all))

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.8), dpi=DPI, layout="constrained")
    ims, trues, preds = [], [], []
    for ax in axes:
        ims.append(ax.imshow(np.zeros((50, 50)), origin="lower", extent=EXTENT, cmap="viridis", vmin=0, vmax=1))
        _plate(ax)
        tr, pr = _markers(ax, OGW_DAMAGES[0], OGW_DAMAGES[0])
        trues.append(tr)
        preds.append(pr)
    ax_r, ax_w = axes
    fig.supxlabel(LEGEND, fontsize=9)
    sup = fig.suptitle("")

    writer = _writer(fps)
    path = out / "all_damages.gif"
    with writer.saving(fig, str(path), dpi=DPI):
        for k in range(28):
            for ax, im, tr, pr, maps, err, name in ((ax_r, ims[0], trues[0], preds[0], p_all, e_p, "RAPID"),
                                                     (ax_w, ims[1], trues[1], preds[1], pw_all, e_w, "RAPID-W")):
                im.set_data(_norm(maps[k]).T)
                tr.set_offsets([OGW_DAMAGES[k]])
                pr.set_offsets([localize(maps[k])])
                ax.set_title(f"{name}: error {err[k]:.1f} cm, mean so far {err[: k + 1].mean():.1f} cm", fontsize=10)
            sup.set_text(f"Damage D{k + 1} of 28, 40 kHz, beta = {beta}")
            writer.grab_frame()
    plt.close(fig)
    return path


def make_gifs(out_dir="docs/figures", data_dir=None, frequency_khz: int = 40, beta: float = DEFAULT_BETA,
              damage: str = "D27", healthy: str = "auto") -> list[Path]:
    from .data import damage_index, load_ogw
    from .sdc import pearson_sdc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_ogw(frequency_khz, data_dir, healthy)
    sdc = pearson_sdc(data.healthy[0], data.damaged)  # (28, 36)
    k = damage_index(damage)
    return [
        gif_path_buildup(sdc[k], k, out, beta),
        gif_beta_sweep(sdc[k], k, out),
        gif_all_damages(sdc, out, beta),
    ]
