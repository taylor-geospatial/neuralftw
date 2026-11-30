# CoordBench Evaluation Suite

**CoordBench** is NeuralFTW's downstream benchmark suite for geographic location encoders, hosted at [`taylor-geospatial/CoordBench`](https://huggingface.co/datasets/taylor-geospatial/CoordBench).
It currently contains 63 benchmarks across 43 Parquet tables and grows as the community recommends new datasets.
Full rankings, spatial decay curves, urban/rural shift plots, and per-dataset tables live on the [CoordBench Leaderboard](https://research.taylorgeospatial.org/neuralftw/).

## Evaluation Splits (12)

| Split Group | Splits | Purpose |
|---|---|---|
| Random CV | `random` (`0°`, 5-fold) | Measures in-distribution interpolation where test points lie near training points. |
| Spatial Block-CV | `spatial` at `1°`, `2°`, `5°`, `10°`, `20°`, `40°` | Measures spatial extrapolation from regional (`~110 km`) to continental (`~4,400 km`) holdouts. |
| Official Splits | `official` (6 SustainBench datasets) | Evaluates upstream author-defined test partitions. |
| Urban / Rural Stratified | `urban_stratified`, `rural_stratified` | Splits test accuracy by distance to GeoNames cities (`≤ 10 km` vs. `≥ 50 km`). |
| Urban ↔ Rural Holdout | `train_urban_test_rural`, `train_rural_test_urban` | Measures cross-domain transfer between dense urban areas and rural regions. |

## Probes and Spatial Baselines

Linear probing uses closed-form nested-CV ridge (`linear`) with an unpenalized intercept tuned across 21 penalties (`α ∈ [10⁻⁴, 10⁶]`).
For Matryoshka-ordered embeddings (`MIND-Full`, `HydroLoc`, `RFF-3072`), the Chunked Penalty probe (`chunked`, shown as `+CP`) tunes a geometric per-chunk penalty multiplier `γ` jointly with `α` inside each fold.
CoordBench also includes non-linear probes (`knn`, `logreg`, `mlp`) and five encoder-free spatial baselines:

- `idw`: geodesic Inverse Distance Weighting.
- `kriging`: Ordinary or Indicator Kriging with empirical variogram fitting.
- `matern`: multiscale Spherical Matérn Nyström Kernel Ridge with degree-3 spherical harmonic drift.
- `gbm`: `scikit-learn` `HistGradientBoosting` on `[lat, lon, x, y, z]` plus 16 Fibonacci-hemisphere projections.
- `rfsi`: Random Forest Spatial Interpolation with leak-free geodesic $k$-NN spatial target lags.

## Metrics

Regression datasets (41) report $R^2$ (floored at `-1.0` for macro averages), Spearman $\rho$, Pearson $r$, NMAE, RMSE, and MAE.
Classification datasets (19) report Balanced Accuracy (the leaderboard default), Accuracy, Macro F1, and Cohen's $\kappa$.
Multi-label species distribution benchmarks (3: `sinr-iucn`, `sinr-snt`, and `geolifeclef-pa`) fit a joint multi-output ridge probe (`linear` and `chunked`) and report species-first mean Average Precision (`mAP`, averaging AP across folds with at least five positive examples per species before averaging across species; unscorable folds or splits yield `NaN` and are omitted from rankings).
In `sinr-snt`, `NaN` entries denote locations outside a species' evaluation candidate set and are converted to absence (`0.0`) on load in `load_species`, matching the SINR/MIND multi-output ridge protocol.

To suggest or submit a new benchmark, see [Add or Recommend a Dataset](../contributing/add-dataset.md).
