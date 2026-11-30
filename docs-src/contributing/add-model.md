# Contributing a Model

You can evaluate a custom coordinate encoder locally in seconds, or contribute a new pretrained model permanently to NeuralFTW and [`taylor-geospatial/neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo).

---

## Option 1: Evaluate Your Own Model Locally (No PR Required)

Subclass `neuralftw.LocationEncoder` and implement `forward(coords, year=None, month=None)` accepting `(B, 2)` `(lon, lat)` degrees in WGS84:

```python
import torch
from torch import Tensor
import neuralftw


@neuralftw.register_model('my-encoder', description='Custom coordinate MLP.')
class MyEncoder(neuralftw.LocationEncoder):
    name = 'my-encoder'
    embed_dim = 64

    def __init__(self, hidden_dim: int = 128, device: str = 'cpu') -> None:
        super().__init__(device=device)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, self.embed_dim),
        ).to(self.device)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return self.net(coords.to(torch.float32))


enc = neuralftw.get_model('my-encoder', hidden_dim=256)
lon, lat, emb = neuralftw.encode_grid(enc, step_deg=2.0)
```

Or run CoordBench directly from the CLI against any importable `LocationEncoder` subclass:

```bash
neuralftw coord \
  --model my-encoder \
  --target my_pkg.models.MyEncoder \
  --model-kwarg hidden_dim=256 \
  --datasets worldclim air_temp \
  --split both \
  --output results/my_encoder.csv
```

---

## Option 2: Contribute a Model to the NeuralFTW Zoo

### 1. Implement the Pure-PyTorch Encoder

Create `src/neuralftw/models/<model_slug>.py` following the pattern in `src/neuralftw/models/gtloc.py` or `src/neuralftw/models/lesinr.py`:

- Define a `<Model>_Weights(WeightsEnum)` entry specifying `repo_id`, `filename`, and `meta` (architecture dims, `license`, and optional `sha256` / `onnx_sha256`).
- Subclass `LocationEncoder`, set `name` and `embed_dim`, and support `weights=...`, `checkpoint=...`, `device=...`, and `batch_size=...`.
- Convert `(lon, lat)` internally if the upstream checkpoint expects `(lat, lon)`, radians, Equal-Earth, or unit-sphere `(x, y, z)` (`neuralftw.models._utils.lonlat_to_xyz` and `equal_earth_projection` are provided).
- Include the verified paper citation in the class/factory docstring.
- Add **zero new required runtime dependencies**.

### 2. Register the Preset & Exports

1. Add a YAML preset at `src/neuralftw/conf/model/<preset-name>.yaml`:

    ```yaml
    name: my-model
    target: neuralftw.models.my_model.MyModelLocationEncoder
    kwargs:
      weights: DEFAULT
    description: Short summary of architecture and output dim (e.g. 512-d).
    ```

2. Export the module, weights enum, and encoder class in `src/neuralftw/models/__init__.pyi`.
3. Add a human-readable display name in `MODEL_DISPLAY_NAMES` inside `src/neuralftw/coordbench/leaderboard.py` and `docs/index.html`.

### 3. Strip Weights & Export Quantized ONNX (Recommended)

For models hosted in `taylor-geospatial/neuralftw-zoo`, strip non-location parameters (e.g., image backbones or optimizer states) into a minimal `model.safetensors` and export dynamic-batch ONNX graphs (`FP32`, `FP16`, `INT8`, `INT4`) using:

```bash
uv run python scripts/export_zoo.py --help
uv run python scripts/export_onnx.py --help
```

See [Formats & ONNX Quantization](../models/quantization.md) for precision parity tolerances and browser WebGPU compatibility guidelines.

### 4. Add Tests & Verify 100% Coverage

Add `tests/models/test_<model_slug>.py` covering:

- Untrained dynamic batch sizes (`batch_size=1` and `batch_size>1`), verifying `(B, embed_dim)`, `float32`, finite outputs, and input immutability.
- Local checkpoint loading (`checkpoint=...`) and mocked `Weights.download()` loading matching reference outputs (`atol=1e-6`).
- Validation error paths (invalid weights, conflicting `weights` + `checkpoint`).
- Update `EXPECTED_PRESETS` and `test_neural_presets_build_with_uninitialized_weights` in `tests/models/test_registry.py`.

### 5. Run CoordBench & Open a Pull Request

Run CoordBench across the 60-dataset suite (or open a PR with the encoder + tests first and request a maintainer run):

```bash
neuralftw coord \
  --model my-model \
  --datasets all \
  --methods linear \
  --split both \
  --cell-deg 1 2 5 10 20 40 \
  --output results/my_model.csv \
  --resume
```

Verify `ruff`, `ty`, and `pytest --cov` pass cleanly, then open a PR against `main`.
