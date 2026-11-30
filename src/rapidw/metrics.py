"""Evaluation criteria used in the paper and dissertation.

* :func:`localization_error` -- Euclidean distance between true and
  predicted damage position (paper, "Results").
* :func:`top_area_min_distance` -- minimum distance between the true damage
  and the highest-scoring points covering a given fraction of the plate area
  (paper Fig. 5b).
* :func:`region_accuracy` -- the plate is split into 5 x 5 squares; region A
  is the square containing the damage, region B the square plus its
  neighbours (dissertation Eq. 7.1 / Fig. 7.4).
"""

from __future__ import annotations

import numpy as np

from .geometry import Grid


def localization_error(true_xy: np.ndarray, predicted_xy: np.ndarray) -> np.ndarray:
    """Euclidean distance(s); inputs of shape (2,) or (n, 2)."""
    d = np.asarray(true_xy, dtype=float) - np.asarray(predicted_xy, dtype=float)
    return np.hypot(d[..., 0], d[..., 1])


def top_area_min_distance(
    score: np.ndarray, true_xy: np.ndarray, area_fraction: float, grid: Grid | None = None
) -> float:
    """Min. distance from ``true_xy`` to the top-``area_fraction`` points."""
    if not 0 <= area_fraction <= 1:
        raise ValueError("area_fraction must be in [0, 1]")
    grid = grid or Grid()
    score = np.asarray(score, dtype=float)
    n = max(1, int(np.ceil(area_fraction * score.size)))
    flat = score.ravel()
    # stable sort: ties are resolved like np.argmax (first index wins)
    top = np.argsort(-flat, kind="stable")[:n]
    i, j = np.unravel_index(top, score.shape)
    x, y = grid.x_coords[i], grid.y_coords[j]
    return float(np.min(np.hypot(x - true_xy[0], y - true_xy[1])))


def region_index(xy: np.ndarray, extent: float = 50.0, n_regions: int = 5) -> np.ndarray:
    """(row, col) index of the square containing ``xy`` (clipped to the plate)."""
    size = extent / n_regions
    idx = np.floor(np.asarray(xy, dtype=float) / size).astype(int)
    return np.clip(idx, 0, n_regions - 1)


def region_accuracy(
    true_xy: np.ndarray, predicted_xy: np.ndarray, extent: float = 50.0, n_regions: int = 5
) -> tuple[float, float]:
    """Accuracy (in %) for region A and region B over all cases."""
    t = region_index(np.atleast_2d(true_xy), extent, n_regions)
    p = region_index(np.atleast_2d(predicted_xy), extent, n_regions)
    diff = np.abs(t - p)
    acc_a = np.mean(np.all(diff == 0, axis=1)) * 100
    acc_b = np.mean(np.all(diff <= 1, axis=1)) * 100
    return float(acc_a), float(acc_b)
