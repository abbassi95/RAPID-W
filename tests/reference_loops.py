"""Plain loop implementation of Eqs. (1)-(7).

Slow but easy to read; used to check the vectorised functions in
``rapidw.core``.
"""

import numpy as np

TRANSDUCERS_MM = np.array(
    [[450, 470], [370, 470], [290, 470], [210, 470], [130, 470], [50, 470],
     [450, 30], [370, 30], [290, 30], [210, 30], [130, 30], [50, 30]], dtype=float
)


def RD(xp, yp, xi, yi, xj, yj):
    return (np.sqrt((xp - xi) ** 2 + (yp - yi) ** 2) + np.sqrt((xp - xj) ** 2 + (yp - yj) ** 2)) / (
        np.sqrt((xj - xi) ** 2 + (yj - yi) ** 2)
    )


def E(beta, xp, yp, xi, yi, xj, yj):
    r = RD(xp, yp, xi, yi, xj, yj)
    return (beta - r) / (beta - 1) if beta > r else 0


def calculate_rapid_main(sdc_table, beta):
    """sdc_table: 6x6, rows actuators 1-6, cols sensors 7-12. Returns (N, Nw)."""
    t = TRANSDUCERS_MM / 10
    N = np.zeros((50, 50))
    Nw = np.ones((50, 50))
    pairs = [(k, l) for k in range(1, 7) for l in range(7, 13)]
    for i in range(50):
        for j in range(50):
            for k, l in pairs:
                e = E(beta, i, j, t[k - 1, 0], t[k - 1, 1], t[l - 1, 0], t[l - 1, 1])
                if e == 0:
                    continue
                N[i, j] += sdc_table[k - 1, l - 7] * e
                Nw[i, j] += e
    return N, Nw
