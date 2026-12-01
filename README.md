<p align="center">
  <img src="docs/assets/hero_banner.svg" alt="NeuralFTW: Geographic INR Model Zoo and CoordBench Evaluation Harness" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/neuralftw/"><img src="https://img.shields.io/pypi/v/neuralftw.svg?style=flat-square&color=4ade80" alt="PyPI" /></a>
  <a href="https://research.taylorgeospatial.org/neuralftw/docs/"><img src="https://img.shields.io/badge/Docs-Zensical-38bdf8.svg?style=flat-square" alt="Docs" /></a>
  <a href="https://research.taylorgeospatial.org/neuralftw/"><img src="https://img.shields.io/badge/CoordBench-Leaderboard-0ea5e9.svg?style=flat-square" alt="Leaderboard" /></a>
  <a href="https://research.taylorgeospatial.org/neuralftw/demo.html"><img src="https://img.shields.io/badge/WebGPU-Live%20Demo-22c55e.svg?style=flat-square" alt="WebGPU Demo" /></a>
  <a href="https://huggingface.co/taylor-geospatial/neuralftw-zoo"><img src="https://img.shields.io/badge/HF-Model%20Zoo-facc15.svg?style=flat-square" alt="Model Zoo" /></a>
  <a href="https://huggingface.co/datasets/taylor-geospatial/CoordBench"><img src="https://img.shields.io/badge/HF-CoordBench%2063-a78bfa.svg?style=flat-square" alt="CoordBench Dataset" /></a>
  <a href="https://github.com/taylor-geospatial/neuralftw/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-94a3b8.svg?style=flat-square" alt="MIT License" /></a>
</p>

**NeuralFTW** is an evaluation harness and model zoo for geographic Implicit Neural Representations (INRs) and location encoders, modeled on [`torchgeo/geo-eval-harness`](https://github.com/torchgeo/geo-eval-harness).
Every model runs in pure PyTorch with a single WGS84 `(lon, lat)` interface and no upstream wrapper packages, with stripped `safetensors` weights and quantized ONNX exports (`FP32`, `FP16`, `INT8`, `INT4`) hosted on Hugging Face.
The bundled **CoordBench** harness evaluates models across 63 georeferenced datasets and 12 splits (random, spatial block holdouts from `1°` to `40°`, official SustainBench partitions, and urban/rural holdouts) alongside spatial interpolation baselines (`IDW`, `Kriging`, `Nyström Matérn`, `GBM`, `RFSI`).

<p align="center">
  <img src="docs/assets/coordbench_overview.png" alt="Global MIND PCA embedding map and CoordBench spatial decay across 54 datasets" width="100%" />
</p>

> Pretrained geographic INRs (`NeRF-Earth (n10)`, `MIND+CP`, `MIND`, `GeoCLIP`) hold up far better under `5°–40°` spatial holdouts than spatial interpolators (`RFSI`, `Kriging`, `Nyström Matérn`), which excel on i.i.d. random splits (`0°`) but decay steeply out-of-region. See all 49 configs across 63 datasets on the [live leaderboard](https://research.taylorgeospatial.org/neuralftw/).

## Quickstart

```bash
pip install neuralftw
# Optional: streaming cloud Zarr products (AlphaEarth, TESSERA)
pip install 'neuralftw[products]'
```

```python
import numpy as np
import neuralftw

lon, lat = np.array([-122.4194, 8.5417]), np.array([37.7749, 47.3769])

# PyTorch inference (stripped safetensors weights)
enc = neuralftw.get_model('mind', device='cpu')
emb = enc.encode(lon, lat)  # (2, 64), float32

# Quantized ONNX inference (FP32, FP16, INT8, or INT4)
onnx_enc = neuralftw.get_model('geoclip', backend='onnx', precision='int8')
emb_q = onnx_enc.encode(lon, lat)  # (2, 512), float32

# Global grid inference and PCA-RGB map
lon_g, lat_g, emb_g = neuralftw.encode_grid('sinr', step_deg=1.0)
fig, ax = neuralftw.plot_embedding_map(lon_g, lat_g, emb_g, land_only=True)
```

```bash
neuralftw models                                        # List all 43 presets
neuralftw datasets                                      # List 63 CoordBench datasets
neuralftw coord --model satclip --datasets worldclim \
  --methods linear --split both --cell-deg 2 10 20 40 --output results/satclip.csv --resume
```

## Model Formats

| Format | Precision | Intended Use | Source |
|---|---|---|---|
| PyTorch (`safetensors`) | `FP32` | Training, probing, differentiable pipelines | [`neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo) |
| ONNX Runtime | `FP32`, `FP16` | Portable CPU and WebGPU inference without PyTorch | [`neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo) |
| ONNX Quantized | `INT8`, `INT4` | Compact edge and browser WebGPU inference | [`neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo) |
| Cloud Zarr | `FP32` | On-demand raster embeddings (`AlphaEarth`, `TESSERA`) | S3 Zarr (`neuralftw[products]`) |

## Documentation

Full guides live at **[research.taylorgeospatial.org/neuralftw/docs](https://research.taylorgeospatial.org/neuralftw/docs/)**:

- [Installation & Python API](https://research.taylorgeospatial.org/neuralftw/docs/getting-started/installation/) and [CLI Reference](https://research.taylorgeospatial.org/neuralftw/docs/getting-started/cli/)
- [Model Zoo (43 Presets)](https://research.taylorgeospatial.org/neuralftw/docs/models/zoo/) and [ONNX Quantization Benchmarks](https://research.taylorgeospatial.org/neuralftw/docs/models/quantization/)
- [CoordBench Suite](https://research.taylorgeospatial.org/neuralftw/docs/benchmarks/coordbench/) and [Implicit Spatial Resolution](https://research.taylorgeospatial.org/neuralftw/docs/benchmarks/implicit-resolution/)
- [Add a Model](https://research.taylorgeospatial.org/neuralftw/docs/contributing/add-model/) and [Add or Recommend a Dataset](https://research.taylorgeospatial.org/neuralftw/docs/contributing/add-dataset/)

We expand CoordBench as new datasets and encoders are recommended. Open an [issue](https://github.com/taylor-geospatial/neuralftw/issues/new) or pull request to suggest one.

## License

Code is MIT-licensed (Copyright &copy; Taylor Geospatial). Pretrained weights and datasets retain their upstream licenses; see the [Model Zoo](https://research.taylorgeospatial.org/neuralftw/docs/models/zoo/) for per-checkpoint attribution.
