# Contributing to NeuralFTW

NeuralFTW is built to be an open, standardized evaluation harness and model zoo for geographic Implicit Neural Representations (INRs)—similar in philosophy to [`torchgeo/geo-eval-harness`](https://github.com/torchgeo/geo-eval-harness). We welcome contributions of:

- **New geographic location encoders & INRs** (pretrained models, analytic bases, or foundation-model location heads).
- **New georeferenced downstream datasets** (via GitHub issue recommendations or pull requests).
- **Quantization exports, probes, and analysis utilities**.

## Development Setup

NeuralFTW uses [`uv`](https://docs.astral.sh/uv/) for dependency management, `ruff` for formatting/linting, `ty` for static type checking, and `pytest` with **100% statement and branch coverage**.

```bash
git clone https://github.com/taylor-geospatial/neuralftw.git
cd neuralftw
uv sync --all-extras --dev
```

Run the full quality gate locally before opening a pull request:

```bash
uv run ruff format --check src/ tests/
uv run ruff check src/ tests/
uv run ty check src/
uv run pytest --cov=neuralftw --cov-branch --cov-report=term-missing
```

## Design Principles

1. **Zero third-party model-wrapper bloat**: Every encoder in `neuralftw.models` is a self-contained pure-PyTorch `nn.Module` loading stripped weights—never requiring upstream repos (`rshf`, `terratorch`, `transformers`, or runtime `git clone`s).
2. **One universal I/O contract**: Every encoder accepts WGS84 `(lon, lat)` degrees of shape `(B, 2)` and returns `float32` embeddings of shape `(B, embed_dim)`.
3. **Fair, reproducible evaluation**: All models are evaluated on identical CoordBench splits without dataset-specific inference hacks, with verified paper citations and explicit upstream license metadata.

## Next Steps

- [Add a Model →](add-model.md)
- [Add or Recommend a Dataset →](add-dataset.md)
