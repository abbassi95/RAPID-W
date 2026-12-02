"""Animated GIFs for the README (``rapidw gifs``)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

from .core import DEFAULT_BETA, elliptical_distributions, localize, rapid, rapid_w
from .geometry import OGW_DAMAGES, OGW_PAIRS, ogw_network
from .metrics import localization_error
from .plotting import _plt

EXTENT = (0, 49, 0, 49)
DPI = 110
LEGEND = "red cross: true damage position, white circle: predicted position (maximum of the map)"


# colours that must survive the 256-colour GIF palette exactly
KEY_COLOURS = ("#ff1a1a", "#ffffff", "#000000", "#1f77b4", "#2ca02c", "#d62728")


class _GifWriter:
    """Collect matplotlib frames and save them as a GIF with one shared palette.

    A shared palette avoids flicker between frames, and the colours in
    KEY_COLOURS are reserved so that small markers keep their colour.
    """

    def __init__(self, fps: int):
        self.duration = int(round(1000 / fps))
        self.frames: list[np.ndarray] = []

    def saving(self, fig, path, dpi):
        from contextlib import contextmanager

        @contextmanager
        def ctx():
            self.fig = fig
            fig.set_dpi(dpi)
            yield self
            self._save(Path(path))

        return ctx()

    def grab_frame(self):
        self.fig.canvas.draw()
        self.frames.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())

    def _save(self, path: Path):
        from PIL import Image
        from matplotlib.colors import to_rgb

        sample = np.concatenate([f[::3, ::3].reshape(-1, 3) for f in self.frames[:: max(1, len(self.frames) // 12)]])
        keys = (np.array([to_rgb(c) for c in KEY_COLOURS]) * 255).round().astype(np.uint8)
        rest = Image.fromarray(sample[None]).quantize(256 - len(keys), method=Image.Quantize.MEDIANCUT)
        colours = np.concatenate([keys, np.array(rest.getpalette()[: 3 * (256 - len(keys))]).reshape(-1, 3)])
        colours = colours.astype(np.int32)
        flat_pal = colours.astype(np.uint8).ravel().tolist()

        def to_p(frame):
            codes = (frame[..., 0].astype(np.int64) << 16) | (frame[..., 1].astype(np.int64) << 8) | frame[..., 2]
            uniq, inv = np.unique(codes.ravel(), return_inverse=True)
            rgb = np.stack([uniq >> 16, (uniq >> 8) & 255, uniq & 255], axis=1)
            nearest = np.empty(len(uniq), dtype=np.uint8)
            for i in range(0, len(uniq), 4096):
                d = ((rgb[i:i + 4096, None, :] - colours[None]) ** 2).sum(axis=2)
                nearest[i:i + 4096] = d.argmin(axis=1)
            img = Image.fromarray(nearest[inv].reshape(frame.shape[:2]), mode="P")
            img.putpalette(flat_pal)
            return img

        imgs, durs = [], []
        for f in self.frames:
            if imgs and np.array_equal(f, self._last):
                durs[-1] += self.duration
                continue
            self._last = f
            imgs.append(to_p(f))
            durs.append(self.duration)
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durs, loop=0, optimize=False)


def _writer(fps: int):
    return _GifWriter(fps)


def _plate(ax, small=False):
    t = ogw_network().transducers
    s = 18 if small else 28
    ax.scatter(t[:6, 0], t[:6, 1], c="tab:blue", marker="o", s=s, zorder=3)
    ax.scatter(t[6:, 0], t[6:, 1], c="tab:green", marker="D", s=s * 0.8, zorder=3)
    ax.set(xlim=(0, 50), ylim=(0, 50), aspect="equal")
    ax.set_xticks([0, 25, 50])
    ax.set_yticks([0, 25, 50])
    ax.tick_params(labelsize=10)
    ax.set_xlabel("x (cm)", fontsize=11)
    ax.set_ylabel("y (cm)", fontsize=11)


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
    true_xy = OGW_DAMAGES[damage]
    t = ogw_network().transducers

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), dpi=DPI, layout="constrained")
    titles = ("RAPID score P", "weight W = 1 + sum of E", "RAPID-W score P / W")
    ims = []
    for ax, title in zip(axes, titles):
        ims.append(ax.imshow(np.zeros((50, 50)), origin="lower", extent=EXTENT, cmap="viridis", vmin=0, vmax=1))
        _plate(ax)
        ax.set_title(title, fontsize=12)
    (line,) = axes[0].plot([], [], c="white", lw=1.5, zorder=4)
    map_axes = (axes[0], axes[2])
    for ax in map_axes:
        ax.scatter(*true_xy, c="#ff1a1a", marker="X", s=140, edgecolors="black", linewidths=0.8, zorder=6)
    preds = [ax.scatter([], [], facecolors="none", edgecolors="white", s=260, linewidths=3, zorder=5)
             for ax in map_axes]
    fig.supxlabel(LEGEND, fontsize=10)
    sup = fig.suptitle("", fontsize=13)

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

    fig = plt.figure(figsize=(12, 5.2), dpi=DPI, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])
    ax_r, ax_w, ax_e = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    ims, preds = {}, {}
    for ax, m in ((ax_r, "RAPID"), (ax_w, "RAPID-W")):
        ims[m] = ax.imshow(np.zeros((50, 50)), origin="lower", extent=EXTENT, cmap="viridis", vmin=0, vmax=1)
        _plate(ax)
        _, preds[m] = _markers(ax, true_xy, true_xy)
    colors = {"RAPID": "tab:blue", "RAPID-W": "tab:red"}
    lines = {m: ax_e.plot([], [], c=colors[m], lw=2.5, marker="o", ms=4,
                          label=f"{m}: {min(errs[m]):.1f} to {max(errs[m]):.1f} cm")[0] for m in maps}
    ax_e.set_xlim(betas[0], betas[-1])
    ax_e.set_ylim(0, max(max(v) for v in errs.values()) * 1.15)
    ax_e.set_xlabel("shape parameter beta", fontsize=11)
    ax_e.set_ylabel("localisation error (cm)", fontsize=11)
    ax_e.set_title("error against beta", fontsize=12)
    ax_e.tick_params(labelsize=10)
    ax_e.grid(alpha=0.3)
    ax_e.legend(loc="center right", fontsize=10, title="range of the error", title_fontsize=10)
    vline = ax_e.axvline(betas[0], c="0.5", ls="--", lw=1)
    fig.supxlabel(LEGEND, fontsize=10)
    sup = fig.suptitle("", fontsize=13)

    frames = list(range(len(betas))) + [len(betas) - 1] * 6
    writer = _writer(fps)
    path = out / "beta_sweep.gif"
    with writer.saving(fig, str(path), dpi=DPI):
        for i in frames:
            for ax, m in ((ax_r, "RAPID"), (ax_w, "RAPID-W")):
                ims[m].set_data(_norm(maps[m][i]).T)
                preds[m].set_offsets([localize(maps[m][i])])
                ax.set_title(f"{m}: error {errs[m][i]:.1f} cm", fontsize=12)
            for m in maps:
                lines[m].set_data(betas[: i + 1], errs[m][: i + 1])
            vline.set_xdata([betas[i], betas[i]])
            sup.set_text(f"Damage D{damage + 1}, 40 kHz, beta = {betas[i]:.3f}\n"
                         "Changing beta moves the RAPID maximum away from the damage. "
                         "The RAPID-W maximum stays at the damage.")
            writer.grab_frame()
    plt.close(fig)
    return path


def gif_explainer(sdc: np.ndarray, damage: int, out: Path, beta: float = DEFAULT_BETA, fps: int = 2) -> Path:
    """Step-by-step explanation of RAPID and RAPID-W for one damage case."""
    from matplotlib.collections import LineCollection

    plt = _plt()
    net = ogw_network()
    t = net.transducers
    a_xy, s_xy = net.path_endpoints()
    dist = elliptical_distributions(beta=beta)
    p_final = rapid(sdc, dist)
    w_final = 1.0 + dist.sum(axis=0)
    pw_final = p_final / w_final
    true_xy = OGW_DAMAGES[damage]
    pred_p, pred_w = localize(p_final), localize(pw_final)
    err_p, err_w = localization_error(true_xy, pred_p), localization_error(true_xy, pred_w)
    one = 3  # path T1-T10
    cmap = plt.get_cmap("plasma")
    s_norm = sdc / sdc.max()

    fig = plt.figure(figsize=(13, 6.9), dpi=DPI)
    ax_n = fig.add_axes((0.045, 0.32, 0.27, 0.56))
    ax_p = fig.add_axes((0.375, 0.32, 0.27, 0.56))
    ax_w = fig.add_axes((0.705, 0.32, 0.27, 0.56))
    for k, (x, y) in enumerate(t, start=1):
        ax_n.annotate(f"T{k}", (x, y), textcoords="offset points", xytext=(0, 8 if y > 25 else -16),
                      ha="center", fontsize=10)
    _plate(ax_n)
    ax_n.set_ylim(-3, 53)
    segs = np.stack([a_xy, s_xy], axis=1)
    lines = LineCollection(segs, colors="0.8", linewidths=0.8, zorder=2)
    ax_n.add_collection(lines)
    (hl,) = ax_n.plot([], [], c="black", lw=2.5, zorder=4)
    xx, yy = np.meshgrid(np.arange(50), np.arange(50), indexing="ij")
    ell = ax_n.contour(xx, yy, dist[one], levels=[1e-9], colors="black", linewidths=1.5, linestyles="--")
    true_n = ax_n.scatter(*true_xy, c="#ff1a1a", marker="X", s=170, edgecolors="black", linewidths=0.8, zorder=6)
    true_n.set_visible(False)
    pred_n = {m: ax_n.scatter(*xy, facecolors="none", edgecolors=c, s=300, linewidths=2.5, zorder=5)
              for m, xy, c in (("RAPID", pred_p, "tab:blue"), ("RAPID-W", pred_w, "tab:green"))}
    for (m, h), xy, dy in zip(pred_n.items(), (pred_p, pred_w), (-14, 14)):
        h.label = ax_n.annotate(f"{m} maximum", xy, textcoords="offset points", xytext=(-14, dy), ha="right",
                                va="center", fontsize=10, fontweight="bold", color=h.get_edgecolor()[0],
                                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=7)
        h.set_visible(False)
        h.label.set_visible(False)

    ims, preds, trues = {}, {}, {}
    for ax, key in ((ax_p, "P"), (ax_w, "W")):
        ims[key] = ax.imshow(np.zeros((50, 50)), origin="lower", extent=EXTENT, cmap="viridis", vmin=0, vmax=1)
        _plate(ax)
        trues[key], preds[key] = _markers(ax, true_xy, true_xy)
        trues[key].set_visible(False)
        preds[key].set_visible(False)
    cax = fig.add_axes((0.705, 0.215, 0.27, 0.022))
    cb = fig.colorbar(ims["W"], cax=cax, orientation="horizontal")
    cb.set_label("map value, scaled to its maximum", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    sax = fig.add_axes((0.045, 0.215, 0.27, 0.022))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, sdc.max()))
    sb = fig.colorbar(sm, cax=sax, orientation="horizontal")
    sb.set_label("SDC of the path (line colour and width)", fontsize=10)
    sb.ax.tick_params(labelsize=9)
    sb.locator = plt.MaxNLocator(4)
    sb.update_ticks()
    sax.set_visible(False)
    note = fig.text(0.51, 0.225, "red cross: true damage\ncircle: maximum of the map (predicted position)",
                    ha="center", va="center", fontsize=10)
    note.set_visible(False)
    sup = fig.suptitle("", fontsize=14, fontweight="bold", y=0.975)
    cap = fig.text(0.5, 0.065, "", ha="center", va="center", fontsize=12.5, linespacing=1.4)

    def say(text):
        cap.set_text(textwrap.fill(text, 120))

    def show_sdc(upto=36, current=()):
        cols = [cmap(v) if k < upto else (0.85, 0.85, 0.85, 1) for k, v in enumerate(s_norm)]
        widths = [0.8 + 4 * v if k < upto else 0.6 for k, v in enumerate(s_norm)]
        lines.set_colors(cols)
        lines.set_linewidths(widths)
        if current:
            hl.set_data(*np.array([[a_xy[k], s_xy[k], [np.nan, np.nan]] for k in current]).reshape(-1, 2).T)
        else:
            hl.set_data([], [])

    def set_map(key, img, title):
        ims[key].set_data(_norm(img).T)
        (ax_p if key == "P" else ax_w).set_title(title, fontsize=12)

    frames = []

    def stage(n, **kw):
        frames.extend([kw] * n)

    blank = np.zeros((50, 50))
    stage(10, step=1)
    stage(10, step=2)
    for k in range(3, 37, 3):
        stage(1, step=3, k=k)
    stage(10, step=4)
    stage(10, step=5)
    stage(10, step=6)
    stage(12, step=7)

    writer = _writer(fps)
    path = out / "rapid_and_rapid_w_explained.gif"
    title = f"How RAPID and RAPID-W localise a damage (OGW plate, damage D{damage + 1}, 40 kHz, beta = {beta})"
    with writer.saving(fig, str(path), dpi=DPI):
        for f in frames:
            step = f["step"]
            sup.set_text(title)
            ax_n.set_title("sensor network: 6 actuators, 6 sensors, 36 paths", fontsize=12)
            if step == 1:
                ell.set_visible(True)
                lines.set_colors("0.8")
                lines.set_linewidths(0.8)
                hl.set_data([a_xy[one][0], s_xy[one][0]], [a_xy[one][1], s_xy[one][1]])
                set_map("P", dist[one], "E for path T1-T10")
                set_map("W", blank, "RAPID-W score (steps 5 and 6)")
                say("1. Each actuator-sensor path gets an elliptical distribution E. It is 1 on the direct "
                    "path and falls to 0 at the edge of an ellipse (dashed) whose width is set by beta.")
                writer.grab_frame()
                continue
            ell.set_visible(False)
            sax.set_visible(True)
            true_n.set_visible(True)
            if step == 2:
                show_sdc()
                set_map("P", blank, "RAPID score P (step 3)")
                say("2. A damage changes the waves on the paths that pass near it. The signal difference "
                    "coefficient SDC = 1 - |correlation with the healthy signal| is large on those paths.")
            elif step == 3:
                k = f["k"]
                show_sdc(k, range(k - 3, k))
                ims["P"].set_data((np.tensordot(sdc[:k], dist[:k], axes=(0, 0)) / p_final.max()).T)
                ax_p.set_title(f"RAPID score P ({k} of 36 paths)", fontsize=12)
                say("3. RAPID spreads the SDC of every path over its ellipse and adds them up: "
                    "P = sum over all paths of SDC x E.")
            elif step == 4:
                show_sdc()
                set_map("P", p_final, f"RAPID score P: error {err_p:.1f} cm")
                trues["P"].set_visible(True)
                preds["P"].set_visible(True)
                preds["P"].set_offsets([pred_p])
                pred_n["RAPID"].set_visible(True)
                pred_n["RAPID"].label.set_visible(True)
                note.set_visible(True)
                say("4. Points where many ellipses cross, for example next to a transducer, collect SDC "
                    "from many paths. The maximum of P is pulled there, away from the damage.")
            elif step == 5:
                set_map("W", w_final, "weight W = 1 + sum of E")
                say("5. RAPID-W measures this overlap with the weight W = 1 + sum of E, which counts how "
                    "many ellipses cover each point. It depends only on the geometry, not on the damage.")
            elif step == 6:
                set_map("W", pw_final, "RAPID-W score P / W")
                trues["W"].set_visible(True)
                preds["W"].set_visible(True)
                preds["W"].set_offsets([pred_w])
                pred_n["RAPID-W"].set_visible(True)
                pred_n["RAPID-W"].label.set_visible(True)
                say("6. RAPID-W divides P by W. Each point then holds a weighted mean of the SDCs of the "
                    "paths through it, so the overlap no longer counts and the maximum moves "
                    "to the damage.")
            else:
                ax_p.set_title(f"RAPID: error {err_p:.1f} cm", fontsize=12)
                ax_w.set_title(f"RAPID-W: error {err_w:.1f} cm", fontsize=12)
                say(f"Result for D{damage + 1}: RAPID misses the damage by {err_p:.1f} cm, "
                    f"RAPID-W by {err_w:.1f} cm.")
            writer.grab_frame()
    plt.close(fig)
    return path


def make_gifs(out_dir="docs/figures", data_dir=None, frequency_khz: int = 40, beta: float = DEFAULT_BETA,
              damage: str = "D27", healthy: str = "auto", explain_damage: str = "D21") -> list[Path]:
    from .data import damage_index, load_ogw
    from .sdc import pearson_sdc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_ogw(frequency_khz, data_dir, healthy)
    sdc = pearson_sdc(data.healthy[0], data.damaged)  # (28, 36)
    k, e = damage_index(damage), damage_index(explain_damage)
    return [
        gif_explainer(sdc[e], e, out, beta),
        gif_path_buildup(sdc[k], k, out, beta),
        gif_beta_sweep(sdc[k], k, out),
    ]
