# CoordBench Evaluation Suite

**CoordBench** is NeuralFTW's standardized downstream evaluation harness for geographic location encoders, hosted on HuggingFace at [`taylor-geospatial/CoordBench`](https://huggingface.co/datasets/taylor-geospatial/CoordBench) (**60 benchmarks** across 40 Parquet tables, and growing as new community datasets are recommended).

Explore live rankings, spatial decay curves, urban/rural shift plots, and per-dataset breakdowns on the [Interactive CoordBench Leaderboard](https://research.taylorgeospatial.org/neuralftw/).

## Evaluation Protocols (12 Splits)

| Split Family | Splits | What It Measures |
|---|---|---|
| **Random CV** | `random` (`0°`, 5-fold) | In-distribution interpolation where test points lie close to training points. |
| **Spatial Block-CV** | `spatial` at `1°`, `2°`, `5°`, `10°`, `20°`, `40°` | Out-of-block spatial generalization from regional (`~110 km`) to continental (`~4,400 km`) holdouts. |
| **Official Splits** | `official` (6 SustainBench datasets) | Upstream author-defined held-out test partitions. |
| **Urban / Rural Stratified** | `urban_stratified`, `rural_stratified` | Performance stratified by proximity to GeoNames cities (`≤ 10 km` vs. `≥ 50 km`). |
| **Urban ↔ Rural Holdout** | `train_urban_test_rural`, `train_rural_test_urban` | Cross-domain generalization between dense urban and remote rural locations. |

## Probing Methods & Baselines

- **Linear Ridge (`linear`)**: Closed-form nested-CV ridge regression / classification with exact unpenalized intercept across 21 `α ∈ [10⁻⁴, 10⁶]`.
- **Chunked Penalty (`chunked` / `+CP`)**: Generalized Tikhonov probe for Matryoshka-ordered embeddings (`MIND-Full`, `HydroLoc`, `RFF-3072`), jointly selecting `(γ, α)` inside each outer fold.
- **Non-linear / Non-parametric Probes**: `knn`, `logreg`, `mlp`.
- **Encoder-Free Spatial Baselines**:
  - `idw` — Geodesic Inverse Distance Weighting.
  - `kriging` — Ordinary / Indicator Kriging with empirical variogram fitting.
  - `matern` — Multiscale Spherical Matérn Nyström Kernel Ridge with `SH-3` drift.
  - `gbm` — `scikit-learn` `HistGradientBoosting` on `[lat, lon, x, y, z]` + 16 Fibonacci-hemisphere oblique projections.
  - `rfsi` — Random Forest Spatial Interpolation with leak-free geodesic $k$-NN spatial target lags.

## Metrics

- **Regression (41 datasets)**: $R^2$ (floored at `-1.0` for macro means), **Spearman $\rho$**, **Pearson $r$**, **NMAE**, **RMSE**, and **MAE**.
- **Classification (19 datasets)**: **Balanced Accuracy** (leaderboard default), **Accuracy**, **Macro F1**, and **Cohen's $\kappa$**.

## Growing the Benchmark Suite

CoordBench is actively expanding across climate, ecology, agriculture, hydrology, demographics, public health, and remote sensing. Have a public georeferenced dataset that should be in the harness? See [Add or Recommend a Dataset](../contributing/add-dataset.md).
