# Implementation notes

## RAPID and RAPID-W

Eqs. (1)-(7) of the paper are implemented in `rapidw.core` with NumPy
broadcasting: the elliptical distributions of all 36 paths are computed once
for a given β and reused for every damage case. A plain loop version of the
same equations is kept in `tests/reference_loops.py` and the tests check that
both give identical maps.

Default settings for the OGW plate:

| Parameter | Value |
|---|---|
| β | 1.009 |
| c (offset of W) | 1 |
| grid | 50 x 50 points, 1 cm spacing |
| Pearson SDC baseline | healthy measurement no. 0 |
| frequency | 40 kHz |

The damage position is the grid point with the highest score; the error is
the Euclidean distance to the true position in cm.

## Q-index (RAPID-W/Q)

For every path a PCA is fitted on the 60 healthy baselines. The signals are
standardised with the mean and standard deviation of the baselines, and the
loading matrix C keeps the components that explain 95 % of the variance
(`QIndexSDC(explained_variance=0.95)`; a fixed number can be set with
`n_components`). The SDC of a path is Q = ||z - z C C^T||^2, divided by the number
of samples.

## E-RAPID

E-RAPID divides the RAPID score at each point by the number of paths whose
elliptical distribution is non-zero there. An optional Gaussian filter can be
applied (`blur_sigma`, in grid cells); the results in the README use no filter.

## Sensitivity of the results

The mean localisation error at 40 kHz depends somewhat on β and on the
baseline used for the Pearson SDC:

| β | RAPID | E-RAPID | RAPID-W | RAPID-W/Q |
|---|---|---|---|---|
| 1.005 | 15.55 | 12.64 | 11.61 | 9.35 |
| 1.009 | 14.24 | 10.79 | 10.45 | 9.07 |
| 1.01 | 13.35 | 11.58 | 10.28 | 9.40 |
| 1.02 | 12.88 | 12.38 | 9.66 | 9.65 |
| 1.05 | 11.44 | 15.23 | 12.85 | 10.62 |

With baselines no. 20 or 30 instead of 0, RAPID-W reaches 9.3-9.4 cm (β = 1.009).

## Not included

- RAPID-G (Azuara et al., 2019).
- Reading the raw OGW `.h5` files. The loader starts from the NumPy arrays
  described in [DATA.md](DATA.md).
