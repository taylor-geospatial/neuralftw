<p align="center">
  <img src="docs/assets/hero_banner.svg" alt="NeuralFTW — Geographic INR Model Zoo &amp; CoordBench Evaluation Harness" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/neuralftw/"><img src="https://img.shields.io/pypi/v/neuralftw.svg?style=flat-square&color=4ade80" alt="PyPI" /></a>
  <a href="https://research.taylorgeospatial.org/neuralftw/docs/"><img src="https://img.shields.io/badge/Docs-Zensical-38bdf8.svg?style=flat-square" alt="Docs" /></a>
  <a href="https://research.taylorgeospatial.org/neuralftw/"><img src="https://img.shields.io/badge/CoordBench-Leaderboard-0ea5e9.svg?style=flat-square" alt="Leaderboard" /></a>
  <a href="https://research.taylorgeospatial.org/neuralftw/demo.html"><img src="https://img.shields.io/badge/WebGPU-Live%20Demo-22c55e.svg?style=flat-square" alt="WebGPU Demo" /></a>
  <a href="https://huggingface.co/taylor-geospatial/neuralftw-zoo"><img src="https://img.shields.io/badge/HF-Model%20Zoo-facc15.svg?style=flat-square" alt="Model Zoo" /></a>
  <a href="https://huggingface.co/datasets/taylor-geospatial/CoordBench"><img src="https://img.shields.io/badge/HF-CoordBench%2060-a78bfa.svg?style=flat-square" alt="CoordBench Dataset" /></a>
  <a href="https://github.com/taylor-geospatial/neuralftw/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-94a3b8.svg?style=flat-square" alt="MIT License" /></a>
</p>

<p align="center">
  <strong><a href="https://research.taylorgeospatial.org/neuralftw/docs/">Documentation</a></strong> &middot;
  <strong><a href="https://research.taylorgeospatial.org/neuralftw/">Interactive Leaderboard</a></strong> &middot;
  <strong><a href="https://research.taylorgeospatial.org/neuralftw/demo.html">Browser WebGPU Demo</a></strong> &middot;
  <strong><a href="https://research.taylorgeospatial.org/neuralftw/docs/contributing/add-model/">Add a Model</a></strong> &middot;
  <strong><a href="https://research.taylorgeospatial.org/neuralftw/docs/contributing/add-dataset/">Recommend a Dataset</a></strong>
</p>

---

**NeuralFTW** is a standardized evaluation harness and multi-format model zoo for **geographic Implicit Neural Representations (INRs)** and coordinate encoders—similar in spirit to [`torchgeo/geo-eval-harness`](https://github.com/torchgeo/geo-eval-harness).

- **Unified Model Zoo (`37+` presets)**: Every encoder implements one pure-PyTorch `LocationEncoder` contract on WGS84 `(lon, lat)` degrees—zero third-party wrapper dependencies, stripped `safetensors` checkpoints, and quantized ONNX exports (`FP32`, `FP16`, `INT8`, `INT4`) for downstream Python, edge CPU, and browser WebGPU deployment.
- **CoordBench Eval Harness (`60` datasets & growing)**: Standardized downstream benchmarking across **12 splits** (random, multi-scale spatial block-CV `1°–40°`, official SustainBench, and urban/rural holdouts) alongside strong encoder-free spatial baselines (`IDW`, `Kriging`, `Nyström Matérn`, `GBM`, `RFSI`).

<p align="center">
  <img src="docs/assets/coordbench_overview.png" alt="Global geographic INR representation and CoordBench spatial generalization curve" width="100%" />
</p>

> Classical spatial interpolators (**RFSI**, **Kriging**, **Nyström Matérn**) dominate i.i.d. random splits (`0°`), while pretrained geographic INRs (**MIND+CP**, **MIND**, **GeoCLIP**, **GT-Loc**) pull ahead as soon as spatial blocks are held out (`5°–40°`). Explore all 43+ configs and 60 datasets on the **[Live Leaderboard](https://research.taylorgeospatial.org/neuralftw/)**.

---

## Quickstart

```bash
pip install neuralftw
# Optional: streaming cloud Zarr embedding products (AlphaEarth & TESSERA)
pip install 'neuralftw[products]'
```

### Python API (PyTorch & Quantized ONNX)

```python
import numpy as np
import neuralftw

lon, lat = np.array([-122.4194, 8.5417]), np.array([37.7749, 47.3769])

# 1. Pure-PyTorch inference (stripped safetensors weights)
enc = neuralftw.get_model('mind', device='cpu')
emb = enc.encode(lon, lat)  # (2, 64), float32

# 2. Quantized ONNX inference (FP32 / FP16 / INT8 / INT4) for edge or browser
onnx_enc = neuralftw.get_model('geoclip', backend='onnx', precision='int8')
emb_q = onnx_enc.encode(lon, lat)  # (2, 512), float32

# 3. Global grid inference & PCA-RGB visualization
lon_g, lat_g, emb_g = neuralftw.encode_grid('sinr', step_deg=1.0)
fig, ax = neuralftw.plot_embedding_map(lon_g, lat_g, emb_g, title='SINR (PC 1–3)')
```

### CLI Evaluation

```bash
neuralftw models                                        # List registered model presets
neuralftw datasets                                      # List CoordBench families & datasets
neuralftw coord --model satclip --datasets worldclim \
  --methods linear --split both --cell-deg 2 10 20 40 --output results/satclip.csv --resume
```

---

## Formats & Model Zoo

| Format | Precision | Best For | Hosting |
|---|---|---|---|
| **PyTorch (`safetensors`)** | `FP32` | Training, probing, differentiable pipelines | [`taylor-geospatial/neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo) |
| **ONNX Runtime** | `FP32` / `FP16` | Portable CPU/GPU inference without PyTorch | [`taylor-geospatial/neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo) |
| **ONNX Quantized** | `INT8` / `INT4` | Compact edge & browser WebGPU inference | [`taylor-geospatial/neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo) |
| **Cloud Zarr Products** | `FP32` | Streaming raster embeddings (`AlphaEarth`, `TESSERA`) | S3 Zarr (`neuralftw[products]`) |

Covers **analytic bases** (`XYZ`, `SinCos`, `NeRF`, `SH-3`, `SH-40`, `RFF-3072`), **pretrained geographic INRs** (`MIND`, `SatCLIP`, `GeoCLIP`, `SINR`, `LE-SINR`, `Climplicit`, `GAIR`, `TaxaBind`, `SLED`, `TTE`, `TerraNova`, `CSP`, `OSMGraphCLIP`, `GT-Loc`, `HydroLoc`, `GeoCLOSP`), and **streaming raster products**. See the full **[Model Zoo & I/O Contract](https://research.taylorgeospatial.org/neuralftw/docs/models/zoo/)** and **[Quantization Guide](https://research.taylorgeospatial.org/neuralftw/docs/models/quantization/)**.

---

## Documentation & Contributing

Everything beyond quickstart lives in the **[NeuralFTW Documentation](https://research.taylorgeospatial.org/neuralftw/docs/)**:

| Guide | What's Covered |
|---|---|
| **[Installation & Quickstart](https://research.taylorgeospatial.org/neuralftw/docs/getting-started/installation/)** | Python API, `LocationEncoder` contract, ONNX quantization, standalone probes |
| **[CLI & CoordBench Runner](https://research.taylorgeospatial.org/neuralftw/docs/getting-started/cli/)** | Spatial sweeps, urban/rural holdouts, spatial baselines, custom `--target` runs |
| **[Model Zoo & Quantization](https://research.taylorgeospatial.org/neuralftw/docs/models/zoo/)** | Complete model table, licenses, ONNX FP32/FP16/INT8/INT4 benchmarks |
| **[CoordBench & Analysis](https://research.taylorgeospatial.org/neuralftw/docs/benchmarks/coordbench/)** | 60-dataset suite, 12 split protocols, implicit spatial resolution & intrinsic dimension |
| **[Add a Model](https://research.taylorgeospatial.org/neuralftw/docs/contributing/add-model/)** | Local `@register_model` evaluation and contributing new models to the zoo |
| **[Add / Recommend a Dataset](https://research.taylorgeospatial.org/neuralftw/docs/contributing/add-dataset/)** | Parquet schema, quality checklist, or opening an issue to expand CoordBench |

CoordBench is actively growing—if you have a public georeferenced dataset or geographic INR you'd like benchmarked, [open an issue](https://github.com/taylor-geospatial/neuralftw/issues/new) or pull request!

---

## License

Code is released under the [MIT License](https://github.com/taylor-geospatial/neuralftw/blob/main/LICENSE) (Copyright &copy; Taylor Geospatial). Individual pretrained weights and datasets retain their upstream licenses; see [Model Zoo & Attribution](https://research.taylorgeospatial.org/neuralftw/docs/models/zoo/).
