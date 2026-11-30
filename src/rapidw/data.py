"""Loading the Open Guided Waves (OGW) measurement arrays.

The measurement data are **not** distributed with this project (see
``docs/DATA.md``).  Two NumPy files are needed in one folder:

``all_X_damaged.npy`` (required)
    Damaged measurements, shape (12, 28, 636, 36, 1, 1):
    frequency (40-260 kHz, step 20) x damage D1-D28 x time sample x path.
    Already downsampled (block mean of 20 samples, 10 blocks cropped per side).

Healthy baselines -- either of:

``all_train_images.npy`` (pre-processed, preferred if present)
    shape (12, 60, 636, 36, 1): frequency x baseline x time sample x path.
``all_X_healthy.npy`` (raw, ~5 GB)
    shape (12, 865128, 60): frequency x (66 paths * 13,108 samples) x baseline.
    The 66 transducer pairs are stored in ``itertools.combinations`` order;
    the loader extracts the 36 RAPID paths and applies the same block-mean
    downsampling.  This reproduces ``all_train_images.npy`` exactly
    (verified to 1e-16).

Paths are returned in the actuator-major order of
:data:`rapidw.geometry.OGW_PAIRS`.  The data directory is resolved from (1) the
explicit argument, (2) the ``RAPIDW_DATA_DIR`` environment variable, (3)
``./data`` in the project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .geometry import OGW_PAIRS

DAMAGED_FILE = "all_X_damaged.npy"
HEALTHY_FILE = "all_train_images.npy"
RAW_HEALTHY_FILE = "all_X_healthy.npy"
FREQUENCIES_KHZ = tuple(range(40, 261, 20))
RAW_SAMPLES = 13108
N_ALL_PAIRS = 66
ENV_VAR = "RAPIDW_DATA_DIR"


def resolve_data_dir(data_dir: str | os.PathLike | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    if os.environ.get(ENV_VAR):
        return Path(os.environ[ENV_VAR])
    return Path(__file__).resolve().parents[2] / "data"


def frequency_index(frequency_khz: int) -> int:
    try:
        return FREQUENCIES_KHZ.index(int(frequency_khz))
    except ValueError:
        raise ValueError(f"frequency must be one of {FREQUENCIES_KHZ} kHz") from None


def damage_index(damage: int | str) -> int:
    """Convert 'D13', 'd13' or 13 (1-based, as in the paper) to 0-based index 12."""
    s = str(damage).strip().upper().lstrip("D")
    try:
        k = int(s)
    except ValueError:
        raise ValueError(f"invalid damage label {damage!r}; use D1..D28") from None
    if not 1 <= k <= 28:
        raise ValueError(f"damage must be D1..D28, got {damage!r}")
    return k - 1


@dataclass
class OGWData:
    """Healthy and damaged signals of one excitation frequency.

    ``healthy`` has shape (n_baselines, n_samples, 36) and ``damaged`` has
    shape (28, n_samples, 36).
    """

    frequency_khz: int
    healthy: np.ndarray
    damaged: np.ndarray
    healthy_source: str = ""


def downsample_and_crop(signals: np.ndarray, step: int = 20, crop: int = 10) -> np.ndarray:
    """Block-average along the last axis and crop ``crop`` blocks per side.

    Used to build the 636-sample signals from the raw 13,108-sample traces
    (an incomplete last block is averaged over its samples).
    """
    signals = np.asarray(signals, dtype=float)
    n = signals.shape[-1]
    padded_n = int(np.ceil(n / step) * step)
    pad = [(0, 0)] * (signals.ndim - 1) + [(0, padded_n - n)]
    padded = np.pad(signals, pad, constant_values=np.nan)
    reduced = np.nanmean(padded.reshape(*signals.shape[:-1], -1, step), axis=-1)
    return reduced[..., crop:-crop] if crop else reduced


def raw_pair_indices() -> list[int]:
    """Position of every RAPID path within the 66 stored transducer pairs."""
    all_pairs = list(combinations(range(1, 13), 2))
    return [all_pairs.index(p) for p in OGW_PAIRS]


def healthy_from_raw(raw: np.ndarray, f: int) -> np.ndarray:
    """Extract and downsample the 36 RAPID paths from ``all_X_healthy.npy``.

    ``raw`` has shape (12, 66 * 13108, n_baselines) (memory-mapped is fine:
    only the 36 needed path blocks are read).  Returns (n_baselines, 636, 36).
    """
    if raw.ndim != 3 or raw.shape[1] != N_ALL_PAIRS * RAW_SAMPLES:
        raise ValueError(f"unexpected raw healthy array shape {raw.shape}")
    paths = []
    for p in raw_pair_indices():
        block = np.asarray(raw[f, p * RAW_SAMPLES:(p + 1) * RAW_SAMPLES, :], dtype=float)  # (13108, n_b)
        paths.append(downsample_and_crop(block.T))  # (n_b, 636)
    return np.stack(paths, axis=-1)


def load_ogw(
    frequency_khz: int = 40,
    data_dir: str | os.PathLike | None = None,
    healthy: str = "auto",
) -> OGWData:
    """Load one frequency.

    ``healthy`` selects the baseline file: ``"processed"``
    (``all_train_images.npy``), ``"raw"`` (``all_X_healthy.npy``) or
    ``"auto"`` (processed if present, otherwise raw).
    """
    root = resolve_data_dir(data_dir)
    f = frequency_index(frequency_khz)
    d_path = root / DAMAGED_FILE
    if not d_path.is_file():
        raise FileNotFoundError(f"{d_path} not found. Pass --data-dir or set {ENV_VAR}; see docs/DATA.md.")
    proc, raw = root / HEALTHY_FILE, root / RAW_HEALTHY_FILE
    if healthy not in ("auto", "processed", "raw"):
        raise ValueError("healthy must be 'auto', 'processed' or 'raw'")
    use_raw = healthy == "raw" or (healthy == "auto" and not proc.is_file())
    h_path = raw if use_raw else proc
    if not h_path.is_file():
        raise FileNotFoundError(
            f"healthy baselines not found in {root} (need {HEALTHY_FILE} or {RAW_HEALTHY_FILE}); see docs/DATA.md."
        )

    damaged = np.load(d_path, mmap_mode="r")
    if damaged.ndim != 6 or damaged.shape[0] != len(FREQUENCIES_KHZ) or damaged.shape[3] != 36:
        raise ValueError(f"unexpected damaged array shape {damaged.shape}")
    h = np.load(h_path, mmap_mode="r")
    if use_raw:
        healthy_arr = healthy_from_raw(h, f)
    else:
        if h.ndim != 5 or h.shape[0] != len(FREQUENCIES_KHZ) or h.shape[3] != 36:
            raise ValueError(f"unexpected healthy array shape {h.shape}")
        healthy_arr = np.array(h[f, :, :, :, 0], dtype=float)
    damaged_arr = np.array(damaged[f, :, :, :, 0, 0], dtype=float)
    if healthy_arr.shape[1] != damaged_arr.shape[1]:
        raise ValueError("healthy and damaged signals have different lengths")
    return OGWData(int(frequency_khz), healthy_arr, damaged_arr, h_path.name)
