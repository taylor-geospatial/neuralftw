# CLI & CoordBench Runner

The `neuralftw` CLI is designed for fast discovery and reproducible, resumable benchmarking. Metadata commands (`models`, `datasets`, `coord --dry-run`) start instantaneously without importing `torch`, `numpy`, or `pandas`.

## Inspecting Models & Datasets

```bash
# List all registered model presets or inspect a single preset YAML
neuralftw models
neuralftw models mind

# List CoordBench dataset families and benchmark names
neuralftw datasets
neuralftw datasets --official
```

## Running CoordBench Evaluations

### Standard Random & Spatial Block-CV Sweep

```bash
# Validate configuration and inspect effective YAML without running
neuralftw coord --model mind --datasets official --split both --cell-deg 2 10 20 --dry-run

# Run random + multi-scale spatial block-CV sweep with atomic CSV resume
neuralftw coord \
  --model satclip \
  --datasets worldclim satclip-air-temp \
  --methods linear \
  --split both \
  --cell-deg 1 2 5 10 20 40 \
  --output results/satclip.csv \
  --resume
```

### Urban / Rural Domain Shift Evaluation

Uses the bundled GeoNames `cities15000.parquet` gazetteer (`urban <= 10 km`, `rural >= 50 km`):

```bash
neuralftw coord \
  --model mind-3072 \
  --datasets worldclim-bio1 satclip-country \
  --methods linear chunked \
  --split urban_rural_holdout \
  --output results/urban_rural.csv
```

### Encoder-Free Spatial Interpolation Baselines

Run `idw`, `kriging`, `matern` (Spherical Matérn Nyström), `gbm` (Rotated-Coord HistGradientBoosting), or `rfsi` (Random Forest Spatial Interpolation) with the exact same splits:

```bash
neuralftw coord --model matern --methods matern --datasets air_temp --split spatial --cell-deg 10
neuralftw coord --model rfsi   --methods rfsi   --datasets air_temp --split both --cell-deg 10
```

### Evaluating Your Own Local Model from the CLI

Evaluate any importable `LocationEncoder` subclass without registering a YAML preset:

```bash
neuralftw coord \
  --model my-encoder \
  --target my_pkg.models.MyEncoder \
  --model-kwarg hidden_dim=256 \
  --datasets worldclim air_temp \
  --split both
```

## Generating Leaderboards

```bash
neuralftw leaderboard results/coordbench_results.csv \
  --method linear \
  --split spatial \
  --cls-metric balanced_accuracy \
  --reg-metric r2
```

Supported `--cls-metric` values: `balanced_accuracy`, `accuracy`, `macro_f1`, `cohen_kappa`.  
Supported `--reg-metric` values: `r2`, `spearman_r`, `pearson_r`, `nmae`.

## Programmatic Runner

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
