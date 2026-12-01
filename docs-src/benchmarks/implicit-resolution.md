# Implicit Spatial Resolution of Geographic Location Encoders

Continuous coordinate encoders map any `(lon, lat)` coordinate to an embedding vector, so they can be queried at arbitrary grid spacing.
Querying far below the distance over which embeddings change wastes compute and storage on redundant features, while querying far above that scale aliases local structure the encoder resolves.
Measuring an encoder's intrinsic spatial scale sets practical bounds on raster grid spacing, spatial cross-validation block sizes, and model choice for local versus continental tasks.

## Half-Sill Characteristic Distance

NeuralFTW measures implicit spatial resolution with the isotropic empirical semivariogram of an encoder $f(x) \in \mathbb{R}^D$:

$$\gamma(h) = \frac{1}{2}\,\mathbb{E}\left[\|f(x_i) - f(x_j)\|_2^2\right]$$

where $h$ is the great-circle distance between $x_i$ and $x_j$ on a sphere of radius $R = 6{,}371\text{ km}$.
In [`src/neuralftw/analysis/variogram.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/variogram.py), the default `geodesic` estimator displaces each anchor point along a random bearing by an exact great-circle lag $h$.
Solving the direct spherical geodesic avoids $\cos(\text{lat})$ distortion near the poles and keeps pair counts equal at short and long lags.

From $\gamma(h)$, `half_sill_distance` derives three values:

- **Sill.** Median semivariance across the top quartile of valid lag bins (`tail_start = max(1, int(0.75 * n_valid))`), capturing plateau variance between distant points.
- **Half-sill distance (`half_sill_km`).** Smallest lag where $\gamma(h)$ crosses $0.5 \times \text{sill}$, interpolated linearly in $\ln(h)$ between bracketing bins.
- **Suggested grid (`suggested_grid_km`, `suggested_grid_deg`).** Nyquist-style upper bound `half_sill_km / 2`, converted to great-circle degrees via `KM_PER_DEGREE = 2 * pi * 6371.0 / 360 ≈ 111.195 km/deg`.

By default embeddings are not L2-normalized (`normalize=False`), so `sill` reflects output norm and dimension while `half_sill_km` is invariant to positive scalar rescaling.

## Measurement Setup

We evaluated all 41 standalone encoders in [`results/implicit_resolution.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/implicit_resolution.csv) under one shared setup:

- **Locations:** global land points from `worldclim-bio1` (`16,042–18,068` land points).
- **Lags:** `48` log-spaced great-circle lags from `1 km` to `8,000 km` (`min_km=1.0`, `max_km=8000.0`, `n_bins=48`).
- **Estimator:** `method='geodesic'`, `pairs_per_lag=2048`, `normalize=False`, `frac=0.5`, `seed=0`.
- **Time:** `year=2020` and `month=6` for temporal encoders (`mind`, `mind-3072`, `mind-head`, `terranova-st`, and `climplicit`, where fixing `month=6` gives the 256-d monthly embedding).

## Measured Resolution Across 41 Encoders

Values come directly from [`results/implicit_resolution.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/implicit_resolution.csv), ordered from finest to coarsest half-sill distance.

| Model | Dim | Half-Sill (km) | Suggested Grid (km) | Suggested Grid (°) | Sill |
|---|---:|---:|---:|---:|---:|
| `nerf` | 96 | 14.5878 | 7.2939 | 0.065595 | 45.890705 |
| `geoclip` | 512 | 138.8173 | 69.4086 | 0.624207 | 0.092998 |
| `gtloc` | 512 | 177.8062 | 88.9031 | 0.799525 | 0.203478 |
| `mind-3072` | 3072 | 205.648 | 102.824 | 0.924719 | 19890.805902 |
| `rff3072` | 3072 | 239.3966 | 119.6983 | 1.076473 | 1339.265332 |
| `terranova` | 256 | 324.772 | 162.386 | 1.460372 | 251.148706 |
| `sh40` | 1681 | 355.8483 | 177.9242 | 1.60011 | 159.470793 |
| `terranova-st` | 256 | 373.2188 | 186.6094 | 1.678219 | 237.700912 |
| `terramind-base` | 768 | 405.772 | 202.886 | 1.82459 | 0.781071 |
| `osmgraphclip-a-l40` | 256 | 421.5197 | 210.7599 | 1.895409 | 3146.35185 |
| `satclip` | 256 | 432.5605 | 216.2802 | 1.945055 | 1573.341152 |
| `satclip-resnet50-l40` | 256 | 432.8409 | 216.4205 | 1.946316 | 1431.084287 |
| `satclip-resnet18-l40` | 256 | 435.0477 | 217.5239 | 1.956239 | 1319.1768 |
| `tte` | 512 | 513.8007 | 256.9003 | 2.31036 | 0.915659 |
| `sled` | 768 | 535.9023 | 267.9512 | 2.409743 | 108.086118 |
| `osmgraphclip` | 256 | 543.4538 | 271.7269 | 2.443699 | 1738.789815 |
| `taxabind` | 512 | 559.7068 | 279.8534 | 2.516782 | 0.076297 |
| `climplicit` | 256 | 574.207 | 287.1035 | 2.581984 | 155.950813 |
| `sled-s2` | 768 | 587.9433 | 293.9716 | 2.64375 | 164.836897 |
| `mind-head` | 64 | 640.7829 | 320.3914 | 2.881349 | 1504.233324 |
| `nerf-earth` | 1023 | 645.8602 | 322.9301 | 2.90418 | 0.332408 |
| `hydroloc` | 512 | 652.4071 | 326.2036 | 2.933619 | 1092.009936 |
| `mind` | 64 | 978.2283 | 489.1141 | 4.398709 | 1136.3257 |
| `geoclosp` | 384 | 1151.1933 | 575.5967 | 5.176465 | 0.597009 |
| `galileo-tiny-dec` | 768 | 1197.8685 | 598.9342 | 5.386342 | 3.42737 |
| `osmgraphclip-a-l10` | 256 | 1202.9083 | 601.4542 | 5.409007 | 2454.718249 |
| `osmgraphclip-ms-l10` | 256 | 1204.0294 | 602.0147 | 5.414048 | 1044.323851 |
| `galileo-tiny` | 192 | 1221.2577 | 610.6289 | 5.49152 | 3.22113 |
| `satclip-resnet50-l10` | 256 | 1233.8286 | 616.9143 | 5.548044 | 748.023323 |
| `gair` | 768 | 1236.3643 | 618.1821 | 5.559445 | 1.0005 |
| `satclip-resnet18-l10` | 256 | 1245.954 | 622.977 | 5.602567 | 818.114251 |
| `satclip-vit16-l10` | 256 | 1267.5726 | 633.7863 | 5.699777 | 976.267641 |
| `le-sinr` | 256 | 1502.5526 | 751.2763 | 6.75639 | 123.15317 |
| `nerf-earth-hashgrid-depth4` | 256 | 1536.2081 | 768.104 | 6.907726 | 0.473881 |
| `nerf-earth-smooth-global` | 256 | 1669.5324 | 834.7662 | 7.507233 | 0.267714 |
| `sinr` | 256 | 1724.1521 | 862.076 | 7.752836 | 88.025017 |
| `csp-fmow` | 256 | 1825.1216 | 912.5608 | 8.206857 | 0.494432 |
| `spherical-harmonics` | 16 | 1915.0397 | 957.5199 | 8.611183 | 0.415495 |
| `csp-inat` | 256 | 1921.4453 | 960.7226 | 8.639986 | 33.088377 |
| `xyz` | 3 | 1970.4887 | 985.2444 | 8.860515 | 0.096334 |
| `sincos` | 4 | 2075.1969 | 1037.5984 | 9.331347 | 0.16723 |

### Resolution Patterns

**Matryoshka hierarchy in MIND.**
The full 3072-d `mind-3072` output has a half-sill of `205.6 km`, whereas its leading 64-d slice (`mind`) coarsens `4.76×` to `978.2 km`, with `mind-head` in between at `640.8 km`.
Coarse global structure sits in the leading channels while higher-frequency local variation occupies trailing channels.

**Spherical-harmonic bandwidth (`L=40` vs. `L=10`).**
`osmgraphclip-a-l40` and the three `L=40` SatCLIP models (`421.5–435.0 km`) cluster just above the analytic `sh40` basis (`355.8 km`), while `osmgraphclip` sits at `543.5 km`.
All five `L=10` checkpoints fall between `1,202.9 km` and `1,267.6 km`, about three times coarser than `L=40`.

**Fine-scale vs. continental encoders.**
Analytic `nerf` is finest overall (`14.6 km`, suggested grid `7.3 km`).
Among pretrained neural encoders, `geoclip`, `gtloc`, `mind-3072`, `terranova`, and `terranova-st` resolve sub-400 km variation.
At the opposite end, `le-sinr`, `sinr`, `csp-fmow`, and `csp-inat` (`1,502.6–1,921.4 km`) vary on continental scales close to `spherical-harmonics`, `xyz`, and `sincos`.

## Intrinsic Dimension and Participation Ratio (100 km Grid)

Half-sill distance measures the spatial lag over which embeddings decorrelate, while intrinsic dimensionality measures how much of $\mathbb{R}^D$ those embeddings occupy.
[`src/neuralftw/analysis/intrinsic_dim.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/intrinsic_dim.py) implements two families of estimators:

- **Participation ratio (`PR`).** Computed in float64 from the eigenvalues $\lambda_i$ of the centered sample covariance matrix:

  $$\text{PR} = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}.$$

  `PR` counts the effective number of orthogonal linear directions carrying variance and is invariant to orthogonal rotations and positive scalar rescaling.
- **Nonlinear manifold estimators (`TwoNN`, `MLE`, `MOM`, `TLE`, `FisherS`).** Computed with [`torchid`](https://github.com/isaaccorley/torchid) (`>=0.6.0`, exact pure-PyTorch k-NN) on centered float64 embeddings after dropping exact duplicate rows. Using float64 prevents squared-distance cancellation on large-norm encoders such as `csp-inat`. `MLE`, `MOM`, and `TLE` use $k = 20$ neighbors; `FisherS` uses `conditional_number=10.0`.

### 100 km Land-Grid Setup

We evaluated all 41 standalone encoders in [`results/intrinsic_dim.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/intrinsic_dim.csv) on a perturbed 100 km equal-area land grid.
`generate_equal_area_grid(spacing_km=100.0, jitter_km=100.0, seed=0)` places $N = \operatorname{round}(4\pi R^2 / 100^2) = 51{,}006$ Fibonacci-sphere points on $R = 6{,}371\text{ km}$ and jitters each point within a 100 km equal-area disk.
Jittering is required for Poisson-process k-NN estimators like `TwoNN`, because an unjittered lattice forces $r_2 / r_1 \approx 1$ across smooth maps and inflates `TwoNN` above 100 even on `xyz`.
Filtering to Natural Earth 110m land polygons keeps `14,729–14,766` land points, matching [`results/implicit_resolution.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/implicit_resolution.csv) and GeoINRID (Rao et al., ICLR 2026).
Temporal inputs stay fixed at `year=2020` and `month=6`.

### Combined Resolution and Dimensionality Table

This table joins `Half-Sill (km)` from [`results/implicit_resolution.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/implicit_resolution.csv) with `PR`, `TwoNN`, `MLE`, `TLE`, and `FisherS` from [`results/intrinsic_dim.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/intrinsic_dim.csv) (which also logs `MOM`), ordered from finest to coarsest half-sill distance.

| Model | Dim | Half-Sill (km) | PR | TwoNN | MLE | TLE | FisherS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nerf` | 96 | 14.6 | 89.05 | 26.10 | 28.42 | 29.67 | 41.36 |
| `geoclip` | 512 | 138.8 | 56.86 | 12.61 | 14.14 | 14.68 | 7.74 |
| `gtloc` | 512 | 177.8 | 68.52 | 10.86 | 13.82 | 14.79 | 8.45 |
| `mind-3072` | 3072 | 205.6 | 416.17 | 3.07 | 5.51 | 6.30 | 6.62 |
| `rff3072` | 3072 | 239.4 | 172.29 | 3.64 | 7.90 | 8.62 | 5.11 |
| `terranova` | 256 | 324.8 | 43.22 | 3.35 | 4.83 | 5.92 | 10.56 |
| `sh40` | 1681 | 355.8 | 317.06 | 1.97 | 2.19 | 2.65 | 8.00 |
| `terranova-st` | 256 | 373.2 | 42.12 | 3.19 | 4.37 | 5.29 | 10.54 |
| `terramind-base` | 768 | 405.8 | 1.76 | 6.53 | 5.57 | 6.41 | 0.92 |
| `osmgraphclip-a-l40` | 256 | 421.5 | 19.68 | 2.06 | 2.61 | 3.20 | 8.27 |
| `satclip` | 256 | 432.6 | 21.13 | 2.04 | 2.59 | 3.19 | 8.14 |
| `satclip-resnet50-l40` | 256 | 432.8 | 27.90 | 2.02 | 2.46 | 2.99 | 8.18 |
| `satclip-resnet18-l40` | 256 | 435.0 | 24.24 | 2.02 | 2.50 | 3.04 | 8.06 |
| `tte` | 512 | 513.8 | 40.07 | 2.05 | 2.26 | 2.70 | 7.37 |
| `sled` | 768 | 535.9 | 14.73 | 2.08 | 2.60 | 3.36 | 5.36 |
| `osmgraphclip` | 256 | 543.5 | 12.25 | 2.13 | 3.74 | 4.71 | 7.95 |
| `taxabind` | 512 | 559.7 | 3.50 | 9.84 | 13.80 | 14.64 | 1.61 |
| `climplicit` | 256 | 574.2 | 5.52 | 2.38 | 4.39 | 6.65 | 3.04 |
| `sled-s2` | 768 | 587.9 | 15.63 | 2.10 | 2.66 | 3.44 | 5.28 |
| `mind-head` | 64 | 640.8 | 12.01 | 3.79 | 5.69 | 6.68 | 4.00 |
| `nerf-earth` | 1023 | 645.9 | 16.09 | 5.45 | 5.02 | 5.94 | 4.61 |
| `hydroloc` | 512 | 652.4 | 81.06 | 2.00 | 2.34 | 2.81 | 6.45 |
| `mind` | 64 | 978.2 | 20.99 | 2.94 | 4.81 | 5.69 | 4.93 |
| `geoclosp` | 384 | 1151.2 | 5.56 | 1.97 | 2.09 | 2.35 | 5.19 |
| `galileo-tiny-dec` | 768 | 1197.9 | 6.26 | 1.98 | 2.12 | 2.42 | 3.42 |
| `osmgraphclip-a-l10` | 256 | 1202.9 | 13.19 | 1.97 | 2.06 | 2.32 | 5.75 |
| `osmgraphclip-ms-l10` | 256 | 1204.0 | 10.93 | 1.96 | 2.08 | 2.36 | 5.21 |
| `galileo-tiny` | 192 | 1221.3 | 6.30 | 1.95 | 2.09 | 2.36 | 3.38 |
| `satclip-resnet50-l10` | 256 | 1233.8 | 15.74 | 1.95 | 2.05 | 2.31 | 5.01 |
| `gair` | 768 | 1236.4 | 3.23 | 42.47 | 34.06 | 32.68 | 1.52 |
| `satclip-resnet18-l10` | 256 | 1246.0 | 12.42 | 1.96 | 2.06 | 2.32 | 4.61 |
| `satclip-vit16-l10` | 256 | 1267.6 | 11.69 | 1.96 | 2.06 | 2.32 | 4.66 |
| `le-sinr` | 256 | 1502.6 | 2.89 | 1.99 | 2.11 | 2.44 | 1.53 |
| `nerf-earth-hashgrid-depth4` | 256 | 1536.2 | 11.06 | 2.82 | 2.69 | 3.15 | 3.94 |
| `nerf-earth-smooth-global` | 256 | 1669.5 | 5.48 | 3.41 | 3.60 | 4.21 | 3.08 |
| `sinr` | 256 | 1724.2 | 1.54 | 2.00 | 2.12 | 2.47 | 0.65 |
| `csp-fmow` | 256 | 1825.1 | 2.66 | 1.96 | 2.00 | 2.18 | 2.61 |
| `spherical-harmonics` | 16 | 1915.0 | 9.26 | 1.96 | 2.03 | 2.18 | 3.94 |
| `csp-inat` | 256 | 1921.4 | 1.16 | 1.97 | 1.99 | 2.17 | 0.92 |
| `xyz` | 3 | 1970.5 | 2.89 | 1.96 | 2.03 | 2.17 | 2.56 |
| `sincos` | 4 | 2075.2 | 3.07 | 1.98 | 2.02 | 2.16 | 2.82 |

### Dimensionality Patterns

**Resolution and dimensionality covary.**
Across all 41 encoders, finer half-sill distance correlates negatively with `PR` (Spearman $\rho = -0.772$, $p = 3.3 \times 10^{-9}$), `FisherS` ($\rho = -0.741$), `TLE` ($\rho = -0.714$), `MOM` ($\rho = -0.712$), `MLE` ($\rho = -0.705$), and `TwoNN` ($\rho = -0.593$).

**Linear capacity vs. local manifold dimension.**
Smooth high-degree encoders occupy many global linear directions while remaining locally near a 2D surface.
`sh40` reaches `PR = 317.06` at `TwoNN = 1.97` and `MLE = 2.19`, and `mind-3072` reaches the highest linear capacity overall (`PR = 416.17`) at `TwoNN = 3.07`.
All three low-order analytic baselines (`xyz`, `sincos`, `spherical-harmonics`) recover `TwoNN = 1.96–1.98` and `MLE = 2.02–2.03`, confirming the 2D spherical baseline on the 100 km grid.

**High-frequency folding vs. low-rank global variance.**
Encoders with Fourier or positional features below 100 km fold the 2D manifold locally, pushing k-NN dimensions well above 2 (`nerf`, `geoclip`, and `gtloc` all exceed `TwoNN = 10`).
By contrast, `gair` (`PR = 3.23`, `TwoNN = 42.47`) and `taxabind` (`PR = 3.50`, `TwoNN = 9.84`) concentrate global variance into roughly three linear axes while small high-frequency residuals scatter 100 km neighborhoods across many dimensions.

**Bandwidth and collapse across model families.**
In MIND, `mind-head` (`PR = 12.01`, `TwoNN = 3.79`) compresses linear `PR` relative to `mind` (`PR = 20.99`, `TwoNN = 2.94`) while raising local manifold dimension and sharpening resolution (`640.8 km` vs. `978.2 km`).
The four `L=40` spherical-harmonic checkpoints (`PR = 19.68–27.90`, `FisherS = 8.06–8.27`) occupy roughly twice the linear and Fisher dimensionality of the five `L=10` checkpoints (`PR = 10.93–15.74`, `FisherS = 4.61–5.75`).
At the continental end, `csp-inat`, `sinr`, `csp-fmow`, and `le-sinr` keep near-2D local structure (`TwoNN = 1.96–2.00`) while collapsing global variance into 1–3 principal axes (`PR = 1.16–2.89`).

## Running the Analysis

```python
import numpy as np

from neuralftw.analysis import (
    analyze_implicit_resolution,
    analyze_intrinsic_dimension,
    generate_equal_area_grid,
    sample_sphere_points,
)
from neuralftw.models import get_model

encoder = get_model('satclip', device='cpu')
lon, lat = sample_sphere_points(n=16_042, seed=0)

result = analyze_implicit_resolution(
    encoder,
    lon,
    lat,
    year=np.full(len(lon), 2020.0),
    month=np.full(len(lon), 6.0),
    n_bins=48,
    min_km=1.0,
    max_km=8000.0,
    pairs_per_lag=2048,
    method='geodesic',
    seed=0,
)
print(
    f'half_sill={result["half_sill_km"]:.1f} km, '
    f'suggested_grid={result["suggested_grid_km"]:.1f} km '
    f'({result["suggested_grid_deg"]:.2f} deg)'
)

# 100 km equal-area Fibonacci grid (pass estimators=() if torchid is not installed)
grid_lon, grid_lat = generate_equal_area_grid(100.0, jitter_km=100.0, seed=0)
id_result = analyze_intrinsic_dimension(
    encoder,
    grid_lon,
    grid_lat,
    year=np.full(len(grid_lon), 2020.0),
    month=np.full(len(grid_lon), 6.0),
    estimators=('twonn', 'mle', 'mom', 'tle', 'fishers'),
    k=20,
    device='cpu',
)
print(
    f'PR={id_result["pr"]:.2f}, '
    f'TwoNN={id_result["twonn"]:.2f}, '
    f'MLE={id_result["mle"]:.2f}'
)
```
