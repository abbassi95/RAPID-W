"""Reproducible comparison of RAPID variants (paper section "Results").

Methods compared:

* ``RAPID``      -- Eq. (3) with Pearson SDC
* ``E-RAPID``    -- averaged RAPID, see :func:`rapidw.core.e_rapid`
* ``RAPID-W``    -- Eq. (7) with Pearson SDC
* ``RAPID-W/Q``  -- Eq. (7) with PCA Q-index SDC (Eqs. 8-9)

RAPID-G (Azuara et al., 2019) is not included in this package.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .core import DEFAULT_BETA, DEFAULT_C, e_rapid, elliptical_distributions, localize, rapid, rapid_w
from .geometry import OGW_DAMAGES, Grid, SensorNetwork, ogw_network
from .metrics import localization_error, region_accuracy, top_area_min_distance
from .sdc import QIndexSDC, pearson_sdc

ALL_METHODS = ("RAPID", "E-RAPID", "RAPID-W", "RAPID-W/Q")


@dataclass
class ExperimentConfig:
    beta: float = DEFAULT_BETA
    c: float = DEFAULT_C
    baseline_index: int = 0
    e_rapid_blur_sigma: float = 0.0
    q_components: int | None = None
    q_explained_variance: float = 0.95
    area_fractions: tuple[float, ...] = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05)
    methods: tuple[str, ...] = ALL_METHODS


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    predictions: dict[str, np.ndarray]
    errors: dict[str, np.ndarray]
    maps: dict[str, np.ndarray]
    sdc: dict[str, np.ndarray]
    area_curves: dict[str, list[float]] = field(default_factory=dict)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for m, err in self.errors.items():
            acc_a, acc_b = region_accuracy(OGW_DAMAGES[: len(err)], self.predictions[m])
            out[m] = {
                "mean_error_cm": float(np.mean(err)),
                "median_error_cm": float(np.median(err)),
                "max_error_cm": float(np.max(err)),
                "acc_region_A_pct": acc_a,
                "acc_region_B_pct": acc_b,
            }
        return out

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "summary.json").open("w", encoding="utf-8") as fh:
            cfg = asdict(self.config)
            json.dump({"config": cfg, "summary": self.summary(), "area_curves": self.area_curves}, fh, indent=2)
        with (out / "per_damage.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["damage", "true_x", "true_y", "method", "pred_x", "pred_y", "error_cm"])
            for m, preds in self.predictions.items():
                for k, (px, py) in enumerate(preds):
                    tx, ty = OGW_DAMAGES[k]
                    w.writerow([f"D{k + 1}", tx, ty, m, px, py, f"{self.errors[m][k]:.4f}"])
        np.savez_compressed(out / "maps.npz", **{m.replace("/", "_"): v for m, v in self.maps.items()})
        return out


def run_experiment(
    healthy: np.ndarray,
    damaged: np.ndarray,
    config: ExperimentConfig | None = None,
    *,
    true_xy: np.ndarray | None = None,
    network: SensorNetwork | None = None,
    grid: Grid | None = None,
) -> ExperimentResult:
    """Localise every damage case with every configured method.

    ``healthy``: (n_baselines, n_samples, n_paths); ``damaged``:
    (n_cases, n_samples, n_paths).
    """
    config = config or ExperimentConfig()
    network = network or ogw_network()
    grid = grid or Grid()
    true_xy = OGW_DAMAGES[: damaged.shape[0]] if true_xy is None else np.asarray(true_xy)
    if len(true_xy) != damaged.shape[0]:
        raise ValueError("true_xy must have one row per damage case")
    unknown = set(config.methods) - set(ALL_METHODS)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}")

    dist = elliptical_distributions(network, grid, config.beta)
    sdc: dict[str, np.ndarray] = {"pearson": pearson_sdc(healthy[config.baseline_index], damaged)}
    if "RAPID-W/Q" in config.methods:
        q = QIndexSDC(config.q_components, config.q_explained_variance).fit(healthy)
        sdc["q_index"] = q.transform(damaged)

    maps: dict[str, np.ndarray] = {}
    for m in config.methods:
        if m == "RAPID":
            maps[m] = rapid(sdc["pearson"], dist)
        elif m == "E-RAPID":
            maps[m] = e_rapid(sdc["pearson"], dist, config.e_rapid_blur_sigma)
        elif m == "RAPID-W":
            maps[m] = rapid_w(sdc["pearson"], dist, config.c)
        elif m == "RAPID-W/Q":
            maps[m] = rapid_w(sdc["q_index"], dist, config.c)

    preds = {m: localize(v, grid) for m, v in maps.items()}
    errors = {m: localization_error(true_xy, p) for m, p in preds.items()}
    curves = {
        m: [
            float(np.mean([top_area_min_distance(v[k], true_xy[k], f, grid) for k in range(len(v))]))
            for f in config.area_fractions
        ]
        for m, v in maps.items()
    }
    return ExperimentResult(config, preds, errors, maps, sdc, curves)


def beta_sensitivity(
    sdc: np.ndarray,
    points: list[tuple[int, int]],
    betas: np.ndarray,
    c: float = DEFAULT_C,
    network: SensorNetwork | None = None,
    grid: Grid | None = None,
) -> dict[str, np.ndarray]:
    """P, W and P_W at fixed grid indices as a function of beta (paper Fig. 3)."""
    p_vals, w_vals, pw_vals = [], [], []
    for b in betas:
        dist = elliptical_distributions(network, grid, float(b))
        p = rapid(sdc, dist)
        w = c + dist.sum(axis=0)
        p_vals.append([p[i, j] for i, j in points])
        w_vals.append([w[i, j] for i, j in points])
        pw_vals.append([p[i, j] / w[i, j] for i, j in points])
    return {"beta": np.asarray(betas), "P": np.array(p_vals), "W": np.array(w_vals), "P_W": np.array(pw_vals)}
