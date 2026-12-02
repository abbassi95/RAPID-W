# RAPID-W: weighted correction of RAPID for guided-wave damage localisation

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/EWSHM%202024-10.58286%2F29828-orange.svg)](https://doi.org/10.58286/29828)

Python implementation of RAPID-W and RAPID-W/Q for localising damage in
composite plates with ultrasonic guided waves. It is based on

> A. Abbassi, N. Römgens, A. Dörpinghaus, L. Lomazzi, T. Grießmann, R. Rolfes,
> *A weighted correction of RAPID for precise damage localization in composites
> using guided waves and principal component analysis*, 11th European Workshop
> on Structural Health Monitoring (EWSHM 2024). <https://doi.org/10.58286/29828>

<p align="center"><img src="docs/figures/rapid_w_path_buildup.gif" width="100%"></p>

*Damage maps for measured damage D27 of the OGW plate (40 kHz, β = 1.009),
built up one actuator-sensor path at a time. Left: the RAPID score P, the sum
of the SDC of each path spread over its ellipse. Middle: the weight W, which
only counts how many ellipses cover a point. Right: the RAPID-W score P / W.
With all 36 paths, RAPID is 5.7 cm off and RAPID-W 1.4 cm.*

## Method

### 1. RAPID

RAPID (*Reconstruction Algorithm for Probabilistic Inspection of Damage*)
compares a baseline measurement of the intact structure with a test
measurement. It does this for every actuator-sensor pair of a sparse
transducer network.

Step 1, the signal difference coefficient (SDC). For each actuator $i$ and
sensor $j$, the change between the baseline signal $x$ and the test signal
$y$ becomes one number. With the Pearson correlation coefficient

$$
\rho_{x,y}=\frac{\mathrm{cov}(x,y)}{\sigma_x\,\sigma_y},
\qquad
\mathrm{SDC}_{ij}=1-\lvert\rho_{x,y}\rvert .
$$

Step 2, the detour ratio. Let $A_i=(x_a,y_a)$ be the actuator and
$S_j=(x_s,y_s)$ the sensor. For an analysis point $(x_p,y_p)$, the ratio of
the path via the point to the direct path is (paper Eq. 2)

$$
R_{ij}(x_p,y_p)=\frac{\sqrt{(x_p-x_a)^2+(y_p-y_a)^2}+\sqrt{(x_p-x_s)^2+(y_p-y_s)^2}}{\sqrt{(x_a-x_s)^2+(y_a-y_s)^2}} .
$$

$R_{ij}=1$ on the straight line between the two transducers. The points with
the same $R_{ij}$ form an ellipse with the transducers at its foci.

Step 3, the elliptical spatial distribution (Eq. 1). The shape parameter
$\beta>1$ sets the width of the ellipse:

$$
E_{ij}(x_p,y_p)=
\begin{cases}
\dfrac{\beta-R_{ij}(x_p,y_p)}{\beta-1}, & \text{if } \beta>R_{ij}(x_p,y_p),\\[6pt]
0, & \text{otherwise.}
\end{cases}
$$

$E_{ij}$ is 1 on the direct path and falls linearly to 0 at the ellipse
boundary $R_{ij}=\beta$.

Step 4, the damage likelihood score (Eq. 3). Every SDC is spread over the
plate with its ellipse, and the contributions are added:

$$
P(x_p,y_p)=\sum_{i=1}^{N_a}\sum_{j=1}^{N_s}\mathrm{SDC}_{ij}\,E_{ij}(x_p,y_p).
$$

The predicted damage position is the grid point with the largest $P$.

### 2. The problem: intersections and β-dependency

Eq. 3 is a scalar product of the two vectors
$\vec{\mathrm{SDC}}=\mathrm{vec}(\mathrm{SDC})$ and
$\vec E(x_p,y_p)=\mathrm{vec}(E(x_p,y_p))$ (Eq. 4):

$$
P(x_p,y_p)=\vec{\mathrm{SDC}}\cdot\vec E(x_p,y_p)
=\lVert\vec{\mathrm{SDC}}\rVert_2\,\lVert\vec E(x_p,y_p)\rVert_2\cos\theta .
$$

Ideally, the damage probability should only depend on the direction
$\cos\theta$, i.e. on how well the pattern of changed paths matches the paths
passing through the point. In the RAPID formulation, $P$ also
grows with $\lVert\vec E\rVert$. That magnitude depends only on geometry: it
is large where many ellipses overlap, and it grows with $\beta$. As a result,
RAPID tends to point at the centre of the plate even when the SDCs carry no
information. It is also sensitive to the choice of $\beta$.

<p align="center"><img src="docs/figures/principle.png" width="100%"></p>

*(a) One elliptical distribution. (b) The sum of all 36 distributions, which
peaks where paths overlap. (c) With identical SDCs on all paths (no damage
information), RAPID reproduces that overlap pattern. (d) RAPID-W is flat.*

<p align="center"><img src="docs/figures/random_sdc_maxima.png" width="75%"></p>

*Location of the maximum score for 500 random, non-diagnostic SDC vectors
(paper Fig. 2a). RAPID almost always "finds" damage in the centre or at the
transducers. RAPID-W spreads its maxima over the whole plate.*

### 3. RAPID-W: the weighted correction

RAPID-W normalises the score by the magnitude of $\vec E$ (Eq. 5):

$$
P_W(x_p,y_p)=\frac{\vec{\mathrm{SDC}}\cdot\vec E(x_p,y_p)}{\lVert\vec E(x_p,y_p)\rVert_1}.
$$

To avoid division by zero, and to allow for SDCs of different magnitude, this
is implemented with the weighting function (Eq. 6)

$$
W(x_p,y_p)=c+\sum_{i=1}^{N_a}\sum_{j=1}^{N_s}E_{ij}(x_p,y_p),
$$

which gives the RAPID-W score (Eq. 7)

$$
P_W(x_p,y_p)=\frac{\sum_{i=1}^{N_a}\sum_{j=1}^{N_s}\mathrm{SDC}_{ij}\,E_{ij}(x_p,y_p)}{W(x_p,y_p)}
$$

For $c=0$, $P_W$ is a weighted mean of the SDCs of the paths that pass the
point, so it always stays between the smallest and largest SDC.

The animation at the top of this page shows the three maps for damage D27.
$P$ collects the SDC of every path, while $W$ only counts how many ellipses
cover a point. Their ratio removes the peaks that come from the path overlap
alone, where the ellipses cross in the middle of the plate.

Both $P$ and $W$ grow with $\beta$, while their ratio stays almost constant:

<p align="center"><img src="docs/figures/beta_sensitivity.png" width="95%"></p>

*Random SDCs on $[0,0.1]$ at three points (paper Fig. 3). P and W depend
strongly on β and on the position; $P_W$ hardly does.*

The same effect on measured data, for damage D27 at 40 kHz and β from 1.003
to 1.08:

<p align="center"><img src="docs/figures/beta_sweep.gif" width="95%"></p>

Unlike RAPID, RAPID-W gives practically the same result for any β, so β
does not have to be tuned for each structure or damage. For D27 the RAPID-W
error stays between 1.0 and 3.2 cm over the whole range, while the RAPID error
jumps from 5.7 cm to about 17 cm once β exceeds 1.01. Over all 28 damages and
the same range of β, the mean error varies between 10.2 and 15.6 cm for RAPID
and between 9.4 and 12.9 cm for RAPID-W.

### 4. RAPID-W/Q: Q-index as SDC

RAPID-W/Q keeps Eq. 7 but replaces the Pearson SDC with the PCA Q-statistic.
A PCA is fitted for each path on the healthy baselines
$X\in\mathbb R^{n\times l}$, which are standardised first. The loading matrix
$C$ holds the leading eigenvectors of the covariance matrix (Eq. 8):

$$
\Sigma=\frac{1}{n-1}X^{\mathsf T}X=V\Lambda V^{\mathsf T}.
$$

For a test signal $x_i$, the Q-index is its squared reconstruction error (Eq. 9):

$$
Q_i=\lVert e_i\rVert^2=e_i e_i^{\mathsf T}=x_i\,(I-CC^{\mathsf T})\,x_i^{\mathsf T},
\qquad e_i=x_i-x_iCC^{\mathsf T}.
$$

Damage changes the signal in ways the healthy-state PCA cannot reconstruct,
so $Q$ increases.

### 5. Symbols

| Symbol | Meaning | Default |
|---|---|---|
| $\beta$ | ellipse shape parameter | `1.009` |
| $c$ | offset of the weighting function $W$ | `1.0` |
| $N_a, N_s$ | number of actuators / sensors | 6 / 6 (36 paths) |
| $l$ | retained principal components (RAPID-W/Q) | enough to explain 95 % of the variance |
| grid | analysis points | 50 x 50, 1 cm spacing |

---

## Installation

```powershell
git clone https://github.com/abbassi95/RAPID-W.git
cd RAPID-W
python -m venv .venv
.venv\Scripts\Activate.ps1            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"               # numpy + matplotlib + pytest
python -m pytest                      # check the installation
```

The core needs only `numpy`. `matplotlib` is needed for figures (`pip install -e ".[plot]"`).

## Quick start

A demo without measurement data, using synthetic SDCs on the OGW sensor layout:

```powershell
rapidw demo
```

## Running on the OGW data

### Data

The method is evaluated on the Open Guided Waves (OGW) CFRP plate (Moll et al.,
2019): a 500 x 500 x 2 mm plate with 12 PZTs in two parallel rows and 28
reversible damage positions D1 to D28. Put the following files in one folder:

| File | Content | Required |
|---|---|---|
| `all_X_damaged.npy` | damaged measurements, (12 freq., 28 damages, 636 samples, 36 paths, 1, 1) | yes |
| `all_X_healthy.npy` | raw healthy baselines, (12 freq., 66 x 13108 samples, 60 baselines) | one of the two |
| `all_train_images.npy` | the same baselines, already downsampled, (12, 60, 636, 36, 1) | one of the two |

The data are not included in this repository. See [docs/DATA.md](docs/DATA.md)
for their source and preprocessing. Tell the code where the data are:

```powershell
$env:RAPIDW_DATA_DIR = "D:\path\to\folder"   # or pass --data-dir each time
```

<p align="center"><img src="docs/figures/geometry.png" width="60%"></p>

*Plate layout as in paper Fig. 4. The damages come in seven groups of four
positions about 1 cm apart. The label box next to each group gives their
numbers in the same 2 x 2 arrangement as the circles.*

### Localise one damage: choose the method and the damage

```powershell
# RAPID-W for damage D21 (damage numbers as in the paper: D1 ... D28)
rapidw run --damage D21 --method RAPID-W

# compare methods side by side and save a figure
rapidw run --damage D21 --method RAPID RAPID-W RAPID-W/Q --plot D21.png

# other excitation frequency or β; use the raw all_X_healthy.npy as baseline
rapidw run --damage 13 --method RAPID --frequency 60 --beta 1.02 --healthy raw
```

Example output:

```
D21 at 40 kHz, beta=1.009, true position = (43, 20) cm   [healthy: all_train_images.npy]
  RAPID      predicted (45, 47) cm   error  27.07 cm
  RAPID-W    predicted (45, 20) cm   error   2.00 cm
  RAPID-W/Q  predicted (45, 41) cm   error  21.10 cm
```

| Option | Values | Meaning |
|---|---|---|
| `--method` | `RAPID`, `RAPID-W`, `E-RAPID`, `RAPID-W/Q` (one or more) | localisation method |
| `--damage` | `D1` … `D28` or `1` … `28` | damage case |
| `--frequency` | 40, 60, …, 260 | excitation frequency in kHz |
| `--beta` | > 1 | ellipse shape parameter |
| `--c` | ≥ 0 | offset of $W$ |
| `--healthy` | `auto`, `processed`, `raw` | which baseline file to use |
| `--baseline-index` | 0 … 59 | baseline used for the Pearson SDC |
| `--plot` | file name | save a side-by-side map |

### Evaluate all 28 damage cases

```powershell
rapidw evaluate --frequency 40 --out results --plot   # tables, CSV, JSON, maps
rapidw figures --out docs/figures                    # regenerate every figure in this README
rapidw gifs --out docs/figures                       # regenerate the animations
python examples/02_evaluate_ogw.py                    # the same as a script
```

## Results

OGW plate, 40 kHz, β = 1.009, c = 1, baseline 0, all 28 damage positions.
`rapidw figures` regenerates every number and figure below.

| Method | Mean error | Median error | Paper (mean) |
|---|---|---|---|
| RAPID | 14.24 cm | 10.67 cm | 14.45 cm |
| E-RAPID ¹ | 10.79 cm | 8.04 cm | 11.1 cm |
| RAPID-W | 10.45 cm | 6.64 cm | 9.07 cm |
| RAPID-W/Q ¹ | 9.07 cm | 7.70 cm | 8.7 cm |

¹ See [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md) for the settings used.

<p align="center">
<img src="docs/figures/error_comparison.png" width="45%">
<img src="docs/figures/area_curves.png" width="45%">
</p>

*Left: distribution of the errors (triangles show the mean). Right: the
smallest distance between the true damage and the highest-scoring points, as
the considered area grows (paper Fig. 5b).*

<p align="center"><img src="docs/figures/errors_per_damage.png" width="100%"></p>

<p align="center"><img src="docs/figures/localization_examples.png" width="85%"></p>

The weighting improves the average, but not every case. The maps above show
D21, where RAPID-W corrects a 27 cm RAPID error to 2 cm, and D13, where
RAPID-W is worse than RAPID. RAPID-G, the third comparison method in the
paper, is not part of this package.
Small deviations from the values in the paper come from the choice of the
baseline measurement, β and the number of principal components.

## Python API

```python
import numpy as np
from rapidw import elliptical_distributions, rapid, rapid_w, localize, pearson_sdc, QIndexSDC
from rapidw.data import load_ogw, damage_index

data = load_ogw(frequency_khz=40)                 # healthy (60,636,36), damaged (28,636,36)
k = damage_index("D21")

dist = elliptical_distributions(beta=1.009)       # E_ij on the 50 x 50 grid, shape (36, 50, 50)
sdc = pearson_sdc(data.healthy[0], data.damaged[k])
print(localize(rapid(sdc, dist)), localize(rapid_w(sdc, dist, c=1.0)))

q = QIndexSDC().fit(data.healthy).transform(data.damaged[k])   # RAPID-W/Q
print(localize(rapid_w(q, dist)))
```

Other sensor layouts work too:

```python
from rapidw import SensorNetwork, Grid
net = SensorNetwork(transducers=np.array([[0, 0], [30, 0], [0, 30], [30, 30]]), pairs=((1, 4), (2, 3)))
dist = elliptical_distributions(net, Grid(nx=31, ny=31, spacing=1.0), beta=1.05)
```

## Project structure

```
RAPID-W/
├── src/rapidw/
│   ├── core.py         # Eq. 1-7: E_ij, RAPID, RAPID-W, E-RAPID, localisation
│   ├── sdc.py          # Pearson SDC, PCA Q-index (Eq. 8-9)
│   ├── geometry.py     # OGW transducer/damage coordinates, Grid, SensorNetwork
│   ├── data.py         # OGW loader (processed or raw healthy file), damage labels
│   ├── metrics.py      # localisation error, region A/B accuracy, top-area distance
│   ├── experiment.py   # reproducible comparison of all methods, β-sensitivity
│   ├── figures.py      # every figure of this README
│   ├── plotting.py     # plotting helpers
│   ├── synthetic.py    # synthetic SDCs (demo / tests)
│   └── cli.py          # `rapidw run | evaluate | figures | demo`
├── examples/           # runnable scripts
├── tests/              # pytest suite
└── docs/               # data description, implementation notes, figures
```

## Citation

```bibtex
@inproceedings{abbassi2024rapidw,
  title     = {A weighted correction of {RAPID} for precise damage localization in composites
               using guided waves and principal component analysis},
  author    = {Abbassi, Abderrahim and R{\"o}mgens, Niklas and D{\"o}rpinghaus, Arved and
               Lomazzi, Luca and Grie{\ss}mann, Tanja and Rolfes, Raimund},
  booktitle = {11th European Workshop on Structural Health Monitoring (EWSHM 2024)},
  year      = {2024},
  doi       = {10.58286/29828}
}
```

The OGW data set: J. Moll et al., *Open Guided Waves: online platform for
ultrasonic guided wave measurements*, Structural Health Monitoring, 2019.

## Acknowledgements

The research was funded by the Federal Ministry for Economic Affairs and
Climate Action of Germany through the project SONYA (FKZ 03EE3026B).

## License

The code is released under the [MIT License](LICENSE). The measurement data
are not part of this repository and remain subject to the terms of their
providers.
