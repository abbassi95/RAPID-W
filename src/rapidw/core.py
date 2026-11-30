"""RAPID, RAPID-W and E-RAPID damage-likelihood maps.

Notation follows Abbassi et al., EWSHM 2024 (equation numbers of the paper):

* Eq. (2)  R_ij(x, y)  = (|P - A_i| + |P - S_j|) / |A_i - S_j|
* Eq. (1)  E_ij(x, y)  = (beta - R_ij) / (beta - 1)  if beta > R_ij else 0
* Eq. (3)  P(x, y)     = sum_ij SDC_ij * E_ij(x, y)                 (RAPID)
* Eq. (6)  W(x, y)     = c + sum_ij E_ij(x, y)
* Eq. (7)  P_W(x, y)   = P(x, y) / W(x, y)                          (RAPID-W)

The default offset ``c = 1`` keeps W > 0 everywhere on the plate.
"""

from __future__ import annotations

import numpy as np

from .geometry import Grid, SensorNetwork, ogw_network

DEFAULT_BETA = 1.009  # shape parameter used for the OGW results
DEFAULT_C = 1.0  # offset of the weighting function W (Eq. 6)


def _check_beta(beta: float) -> None:
    if not beta > 1.0:
        raise ValueError(f"beta must be > 1, got {beta}")


def ratio_maps(network: SensorNetwork, grid: Grid) -> np.ndarray:
    """Eq. (2) for every path.  Returns an array of shape (n_paths, nx, ny)."""
    x, y = grid.mesh()
    act, sen = network.path_endpoints()
    ax, ay = act[:, 0, None, None], act[:, 1, None, None]
    sx, sy = sen[:, 0, None, None], sen[:, 1, None, None]
    path_len = np.hypot(sx - ax, sy - ay)
    return (np.hypot(x - ax, y - ay) + np.hypot(x - sx, y - sy)) / path_len


def elliptical_distributions(
    network: SensorNetwork | None = None,
    grid: Grid | None = None,
    beta: float = DEFAULT_BETA,
) -> np.ndarray:
    """Eq. (1): elliptical spatial distribution E_ij for every path.

    Returns an array of shape (n_paths, nx, ny) with values in [0, 1].
    """
    _check_beta(beta)
    network = network or ogw_network()
    grid = grid or Grid()
    r = ratio_maps(network, grid)
    return np.maximum((beta - r) / (beta - 1.0), 0.0)


def _as_sdc_vector(sdc: np.ndarray, n_paths: int) -> np.ndarray:
    sdc = np.asarray(sdc, dtype=float)
    if sdc.ndim == 2 and sdc.size == n_paths:
        # (n_actuators, n_sensors) matrix in actuator-major order
        sdc = sdc.reshape(-1)
    if sdc.shape[-1] != n_paths:
        raise ValueError(f"expected {n_paths} SDC values per case, got shape {sdc.shape}")
    if not np.all(np.isfinite(sdc)):
        raise ValueError("SDC values must be finite")
    return sdc


def rapid(sdc: np.ndarray, distributions: np.ndarray) -> np.ndarray:
    """Original RAPID score, Eq. (3).

    ``sdc`` has shape (n_paths,) or (batch, n_paths); ``distributions`` is the
    output of :func:`elliptical_distributions`.  The result has shape
    (nx, ny) or (batch, nx, ny).
    """
    sdc = _as_sdc_vector(sdc, distributions.shape[0])
    return np.tensordot(sdc, distributions, axes=([-1], [0]))


def weighting_function(distributions: np.ndarray, c: float = DEFAULT_C) -> np.ndarray:
    """Eq. (6): W = c + sum of all elliptical distributions."""
    if c < 0:
        raise ValueError("c must be non-negative")
    return c + distributions.sum(axis=0)


def rapid_w(sdc: np.ndarray, distributions: np.ndarray, c: float = DEFAULT_C) -> np.ndarray:
    """RAPID-W score, Eq. (7): P / (c + sum E).

    With ``c = 0`` points not covered by any ellipse are set to 0 instead of
    dividing by zero.
    """
    p = rapid(sdc, distributions)
    w = weighting_function(distributions, c)
    return np.divide(p, w, out=np.zeros_like(p), where=w > 0)


def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3 * sigma)))
    t = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur over the last two axes (edge-replicated)."""
    if sigma <= 0:
        return np.asarray(image, dtype=float)
    k = _gaussian_kernel(sigma)
    r = len(k) // 2
    out = np.asarray(image, dtype=float)
    for axis in (-2, -1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        padded = np.pad(out, pad, mode="edge")
        out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), axis, padded)
    return out


def e_rapid(
    sdc: np.ndarray,
    distributions: np.ndarray,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    """E-RAPID (Gonzalez-Jimenez et al., 2021).

    The RAPID score is divided by the number of paths whose elliptical
    distribution is non-zero at a point (averaging).  Optionally the image is
    smoothed with a Gaussian filter (``blur_sigma`` in grid cells).
    """
    p = rapid(sdc, distributions)
    count = (distributions > 0).sum(axis=0).astype(float)
    out = np.divide(p, count, out=np.zeros_like(p), where=count > 0)
    return gaussian_blur(out, blur_sigma) if blur_sigma > 0 else out


METHODS = ("RAPID", "RAPID-W", "E-RAPID")


def damage_map(
    sdc: np.ndarray,
    method: str = "RAPID-W",
    *,
    network: SensorNetwork | None = None,
    grid: Grid | None = None,
    beta: float = DEFAULT_BETA,
    c: float = DEFAULT_C,
    blur_sigma: float = 0.0,
    distributions: np.ndarray | None = None,
) -> np.ndarray:
    """Convenience front-end computing the map of ``method`` for ``sdc``."""
    if distributions is None:
        distributions = elliptical_distributions(network, grid, beta)
    key = method.upper()
    if key == "RAPID":
        return rapid(sdc, distributions)
    if key == "RAPID-W":
        return rapid_w(sdc, distributions, c)
    if key == "E-RAPID":
        return e_rapid(sdc, distributions, blur_sigma)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def localize(score: np.ndarray, grid: Grid | None = None) -> np.ndarray:
    """Coordinates of the maximum damage-likelihood score.

    Works on a single (nx, ny) map (returns shape (2,)) or a batch
    (batch, nx, ny) (returns shape (batch, 2)).
    """
    grid = grid or Grid()
    score = np.asarray(score)
    flat = score.reshape(*score.shape[:-2], -1)
    idx = np.argmax(flat, axis=-1)
    i, j = np.unravel_index(idx, score.shape[-2:])
    return np.stack([grid.x_coords[i], grid.y_coords[j]], axis=-1)
