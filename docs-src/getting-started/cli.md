# CLI & CoordBench Runner

Discovery commands (`neuralftw models`, `neuralftw datasets`, and `neuralftw coord --dry-run`) run without importing `torch`, `numpy`, or `pandas`.

## Inspecting Models and Datasets

```bash
neuralftw models                # List all 40 presets
neuralftw models mind           # Print one preset YAML
neuralftw datasets              # List dataset families and names
neuralftw datasets --official   # List datasets with official test splits
```

## Running Evaluations

### Random and Spatial Block-CV Sweeps

```bash
# Validate a run and print the resolved YAML config without executing
neuralftw coord --model mind --datasets official --split both --cell-deg 2 10 20 --dry-run

# Run random and multi-scale spatial block CV with atomic CSV resume
neuralftw coord \
  --model satclip \
  --datasets worldclim satclip-air-temp \
  --methods linear \
  --split both \
  --cell-deg 1 2 5 10 20 40 \
  --output results/satclip.csv \
  --resume
```

### Urban and Rural Holdouts

Uses the bundled GeoNames `cities15000.parquet` gazetteer (`urban <= 10 km`, `rural >= 50 km`):

```bash
neuralftw coord \
  --model mind-3072 \
  --datasets worldclim-bio1 satclip-country \
  --methods linear chunked \
  --split urban_rural_holdout \
  --output results/urban_rural.csv
```

### Encoder-Free Spatial Baselines

Evaluate `idw`, `kriging`, `matern` (Spherical Matérn Nyström), `gbm` (rotated-coordinate `HistGradientBoosting`), or `rfsi` (Random Forest Spatial Interpolation) on the same folds:

```bash
neuralftw coord --model matern --methods matern --datasets air_temp --split spatial --cell-deg 10
neuralftw coord --model rfsi   --methods rfsi   --datasets air_temp --split both --cell-deg 10
```

### Evaluating a Local Model Without Registering a Preset

```bash
neuralftw coord \
  --model my-encoder \
  --target my_pkg.models.MyEncoder \
  --model-kwarg hidden_dim=256 \
  --datasets worldclim air_temp \
  --split both
```

## Summarizing Results

```bash
neuralftw leaderboard results/coordbench_results.csv \
  --method linear \
  --split spatial \
  --cls-metric balanced_accuracy \
  --reg-metric r2
```

- `--cls-metric`: `balanced_accuracy`, `accuracy`, `macro_f1`, `cohen_kappa`.
- `--reg-metric`: `r2`, `spearman_r`, `pearson_r`, `nmae`.

## Python Runner

```python
from neuralftw.coordbench import (
    CoordConfig,
    CoordEvaluationConfig,
    CoordModelConfig,
    CoordOutputConfig,
    run_coordbench,
)

cfg = CoordConfig(
    model=CoordModelConfig(name='satclip'),
    datasets=('worldclim', 'air_temp'),
    evaluation=CoordEvaluationConfig(
        methods=('linear',), split='both', cell_deg=(2.0, 10.0, 20.0)
    ),
    output=CoordOutputConfig(file='results/satclip.csv', resume=True),
)
results = run_coordbench(cfg)
```
