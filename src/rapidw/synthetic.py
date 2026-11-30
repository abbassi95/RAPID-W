"""Synthetic SDC generator for demonstrations and tests.

No measurement data are needed: the SDC of each path decays with the
normalised detour ratio R (Eq. 2) of the damage position with respect to
that path, plus uniform noise.  It is meant for demos and tests,
not as a physical wave-propagation model.
"""

from __future__ import annotations

import numpy as np

from .geometry import SensorNetwork, ogw_network


def synthetic_sdc(
    damage_xy: np.ndarray,
    network: SensorNetwork | None = None,
    *,
    amplitude: float = 0.1,
    width: float = 0.02,
    noise: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """SDC_ij = amplitude * exp(-(R_ij(damage) - 1) / width) + U(0, noise)."""
    network = network or ogw_network()
    rng = np.random.default_rng(rng)
    act, sen = network.path_endpoints()
    d = np.asarray(damage_xy, dtype=float)
    r = (np.hypot(*(d - act).T) + np.hypot(*(d - sen).T)) / np.hypot(*(act - sen).T)
    sdc = amplitude * np.exp(-(r - 1.0) / width)
    if noise > 0:
        sdc = sdc + rng.uniform(0.0, noise, size=sdc.shape)
    return sdc


def random_sdc(n_paths: int = 36, high: float = 0.1, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Uniform random SDCs on [0, high] -- the non-diagnostic case of paper Fig. 2a/3."""
    return np.random.default_rng(rng).uniform(0.0, high, size=n_paths)
