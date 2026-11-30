# Contributing to NeuralFTW

NeuralFTW is an open evaluation harness and model zoo for geographic Implicit Neural Representations (INRs), modeled on [`torchgeo/geo-eval-harness`](https://github.com/torchgeo/geo-eval-harness).
We welcome three kinds of contributions:

- Geographic location encoders and INRs (pretrained models, analytic bases, or foundation-model location heads).
- Georeferenced downstream datasets, submitted via a GitHub issue or a pull request.
- Quantization exports, probe implementations, and spatial analysis tools.

## Development Setup

NeuralFTW uses [`uv`](https://docs.astral.sh/uv/) for environment management, `ruff` for formatting and linting, `ty` for static type checking, and `pytest` with 100% statement and branch coverage.

```bash
git clone https://github.com/taylor-geospatial/neuralftw.git
cd neuralftw
uv sync --all-extras --dev
```

Run the full check suite locally before opening a pull request:

```bash
uv run ruff format --check src/ tests/
uv run ruff check src/ tests/
uv run ty check src/
uv run pytest --cov=neuralftw --cov-branch --cov-report=term-missing
```

## Design Rules

1. **Pure-PyTorch modules only.** Every encoder in `neuralftw.models` must be a self-contained `nn.Module` loading stripped weights. Do not add third-party wrapper dependencies (`rshf`, `terratorch`, `transformers`) or runtime `git clone` calls.
2. **One input/output contract.** Every encoder takes WGS84 `(lon, lat)` degrees of shape `(B, 2)` and returns `float32` embeddings of shape `(B, embed_dim)`.
3. **Uniform evaluation.** CoordBench scores every model on the same splits without dataset-specific inference paths, with verified citations and explicit upstream licenses.

## Guides

- [Add a Model](add-model.md)
- [Add or Recommend a Dataset](add-dataset.md)
