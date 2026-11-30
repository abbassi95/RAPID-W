"""Sensor-network geometry and analysis grid.

The default layout reproduces the Open Guided Waves (OGW) CFRP plate used in
the paper: a 500 x 500 mm plate with 12 PZT transducers in two parallel rows
and 28 reversible-damage positions (Moll et al., 2019).  All coordinates are
in **centimetres** on a 50 x 50 analysis grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Transducer positions T1..T12 in cm (row 0 is T1).  T1-T6 sit on the top
#: row (y = 47 cm) and act as actuators; T7-T12 sit on the bottom row
#: (y = 3 cm) and act as sensors.
OGW_TRANSDUCERS = np.array(
    [
        [45, 47], [37, 47], [29, 47], [21, 47], [13, 47], [5, 47],
        [45, 3], [37, 3], [29, 3], [21, 3], [13, 3], [5, 3],
    ],
    dtype=float,
)

#: Damage positions D1..D28 in cm (row 0 is D1).
OGW_DAMAGES = np.array(
    [
        [5, 41.5], [6, 41.5], [5, 40], [6, 40], [25, 42], [26, 42],
        [25, 41], [26, 41], [18, 34], [19.5, 34], [18, 33], [19, 33],
        [32, 27], [33, 27], [32, 26], [33, 26], [13, 19], [14, 19],
        [13, 18], [14, 18], [43, 20], [45, 20], [43, 19], [45, 19],
        [25, 9], [26, 9], [25, 7], [26, 7],
    ],
    dtype=float,
)

#: Actuator-sensor pairs (1-based transducer numbers) in actuator-major order:
#: (1,7), (1,8), ..., (1,12), (2,7), ..., (6,12).  This is the path order of
#: the 36 channels in the processed OGW arrays.
OGW_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (a, s) for a in range(1, 7) for s in range(7, 13)
)


@dataclass(frozen=True)
class Grid:
    """Regular grid of analysis points.

    The default is 50 x 50 points with 1 cm spacing starting at 0.
    ``x`` and ``y`` are returned with
    ``indexing="ij"``, i.e. ``x[i, j]`` is the i-th x coordinate.
    """

    nx: int = 50
    ny: int = 50
    spacing: float = 1.0
    origin: tuple[float, float] = (0.0, 0.0)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nx, self.ny)

    @property
    def x_coords(self) -> np.ndarray:
        return self.origin[0] + self.spacing * np.arange(self.nx)

    @property
    def y_coords(self) -> np.ndarray:
        return self.origin[1] + self.spacing * np.arange(self.ny)

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x_coords, self.y_coords, indexing="ij")

    def coordinates(self, index: tuple[int, int]) -> np.ndarray:
        i, j = index
        return np.array([self.x_coords[i], self.y_coords[j]])


@dataclass(frozen=True)
class SensorNetwork:
    """Transducer coordinates plus the list of actuator-sensor paths.

    ``pairs`` uses 1-based transducer numbers, as in the paper.
    """

    transducers: np.ndarray = field(default_factory=lambda: OGW_TRANSDUCERS.copy())
    pairs: tuple[tuple[int, int], ...] = OGW_PAIRS

    def __post_init__(self) -> None:
        t = np.asarray(self.transducers, dtype=float)
        if t.ndim != 2 or t.shape[1] != 2:
            raise ValueError("transducers must have shape (n, 2)")
        for a, s in self.pairs:
            if not (1 <= a <= len(t) and 1 <= s <= len(t)) or a == s:
                raise ValueError(f"invalid pair {(a, s)} for {len(t)} transducers")
            if np.allclose(t[a - 1], t[s - 1]):
                raise ValueError(f"pair {(a, s)} has coincident transducers")
        object.__setattr__(self, "transducers", t)

    @property
    def n_paths(self) -> int:
        return len(self.pairs)

    def path_endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (actuator_xy, sensor_xy) arrays of shape (n_paths, 2)."""
        idx_a = np.array([a - 1 for a, _ in self.pairs])
        idx_s = np.array([s - 1 for _, s in self.pairs])
        return self.transducers[idx_a], self.transducers[idx_s]


def ogw_network() -> SensorNetwork:
    """The 6 x 6 pitch-catch network of the OGW plate used in the paper."""
    return SensorNetwork()
