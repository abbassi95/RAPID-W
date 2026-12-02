# Data

## Source

The experiments use the **Open Guided Waves (OGW)** CFRP-plate data set:

> J. Moll et al., "Open Guided Waves: online platform for ultrasonic guided wave
> measurements", *Structural Health Monitoring* 18(5-6), 2019.
> Platform: <http://www.open-guided-waves.de>

The plate measures 500 x 500 x 2 mm and has 12 PZT transducers: T1-T6 on the
top row act as actuators, T7-T12 on the bottom row act as sensors. A 10 mm
aluminium disk, mounted at 28 positions (D1-D28), serves as reversible damage.
The excitation is a 5-cycle Hann-windowed sine from 40 to 260 kHz in steps of 20 kHz.

**No measurement data are stored in this repository.** Please download the
data from the OGW platform and cite the OGW papers when you use them.

## Files

Put these files in one folder:

| File | Shape | Content | Needed |
|---|---|---|---|
| `all_X_damaged.npy` | (12, 28, 636, 36, 1, 1) | frequency x damage D1-D28 x sample x path, downsampled | always |
| `all_X_healthy.npy` | (12, 865128, 60) | frequency x (66 pairs x 13108 raw samples) x baseline | one of these two |
| `all_train_images.npy` | (12, 60, 636, 36, 1) | the same baselines, downsampled | one of these two |

`--healthy auto` (the default) uses `all_train_images.npy` when present, and
`all_X_healthy.npy` otherwise. `--healthy raw` forces the raw file. Only the
36 needed path blocks are read, through memory mapping, so the 5 GB file is
never loaded completely.

### Preprocessing (applied to the raw healthy file by the loader)

1. The 66 transducer pairs are stored in `itertools.combinations(range(1, 13), 2)` order.
   The loader selects the 36 paths with actuator ∈ {1..6} and sensor ∈ {7..12},
   in actuator-major order (`rapidw.geometry.OGW_PAIRS`).
2. Blocks of 20 samples are averaged: from 13,108 to 656 samples.
3. The first and last 10 blocks are dropped, leaving 636 samples.

This reproduces `all_train_images.npy` exactly (largest difference 1e-16,
checked for several frequencies and baselines). `all_X_damaged.npy` was
created with the same steps.
It contains the first measurement of each damage folder.

## Telling the code where the data are

```powershell
rapidw run --data-dir D:\path\to\arrays --damage D21
$env:RAPIDW_DATA_DIR = "D:\path\to\arrays"
# or copy the files into .\data\  (git-ignored)
```
