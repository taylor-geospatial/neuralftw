# Installation & Quickstart

## Install

```bash
pip install neuralftw
```

Core dependencies include PyTorch, `huggingface-hub`, `safetensors`, `onnxruntime`, `scikit-learn`, `matplotlib`, and `torchid>=0.6.0` (pure PyTorch, no FAISS).

For streaming cloud Zarr embedding raster products (`aef` / AlphaEarth and `tessera`), install the optional `products` extra:

```bash
pip install 'neuralftw[products]'
```

## Universal Input / Output Contract

Every model in NeuralFTW subclasses `neuralftw.LocationEncoder` (`torch.nn.Module`) and enforces one consistent contract:

| Dimension | Contract |
|---|---|
| **Spatial input** | `(lon, lat)` in **WGS84 degrees** (`EPSG:4326` / GeoJSON order). Models whose upstream checkpoints expect `(lat, lon)` (e.g., MIND, GeoCLIP, TaxaBind, SLED, TTE, GT-Loc) swap internally. |
| **Tensor shape** | `(B, 2)` dynamic batch tensor in `forward(coords, year=None, month=None)`, or 1D NumPy arrays in `encode(lon, lat, year=None, month=None)`. |
| **Temporal input** | Optional `year` (and `month` for Climplicit) with explicit model defaults. |
| **Output** | `float32` tensor / `ndarray` of shape `(B, embed_dim)`. |

## PyTorch & Quantized ONNX Inference

=== "PyTorch (`safetensors`)"

    ```python
    import numpy as np
    import torch
    import neuralftw

    # List all registered model presets without importing heavy backends
    print(neuralftw.list_models())

    enc = neuralftw.get_model('mind', device='cpu')

    # Direct nn.Module forward pass
    coords = torch.tensor([[-122.4194, 37.7749], [8.5417, 47.3769]])
    emb = enc(coords)  # shape: (2, 64), float32

    # Batched NumPy inference with optional year / month
    lon = np.array([-122.4194, 8.5417])
    lat = np.array([37.7749, 47.3769])
    year = np.array([2021, 2023])
    features = enc.encode(lon, lat, year=year)
    ```

=== "ONNX Quantized (`FP32` / `FP16` / `INT8` / `INT4`)"

    ```python
    import numpy as np
    import neuralftw

    lon = np.array([-122.4194, 8.5417])
    lat = np.array([37.7749, 47.3769])

    # Load quantized ONNX weights directly from taylor-geospatial/neuralftw-zoo
    onnx_enc = neuralftw.get_model('geoclip', backend='onnx', precision='int8')
    features = onnx_enc.encode(lon, lat)  # shape: (2, 512), float32
    ```

## Global Grid Inference & Visualization

Render any encoder's learned representations across the globe or a regional bounding box:

```python
import neuralftw

# Global 1-degree grid (or pass bounds=(lon_min, lat_min, lon_max, lat_max))
lon, lat, emb = neuralftw.encode_grid('sinr', step_deg=1.0, batch_size=8192)

# Pure-NumPy PCA -> RGB projection
rgb = neuralftw.embeddings_to_rgb(emb, components=(0, 1, 2))

# Or plot directly with matplotlib
fig, ax = neuralftw.plot_embedding_map(lon, lat, emb, title='SINR (PC 1–3)')
```

## Standalone Probes & Spatial Baselines

All CoordBench probes and spatial baselines can be called directly on your own features and targets:

```python
from neuralftw.probes import (
    chunked_probe_score,
    gbm_probe_score,
    kriging_probe_score,
    linear_probe_score,
    matern_probe_score,
    rfsi_probe_score,
    spatial_fold_ids,
)

# Nested-CV Ridge probe with exact unpenalized intercept
r2, fold_r2s = linear_probe_score(features, targets, task_type='regression', folds=5)

# Chunked Penalty (+CP) probe for MRL-ordered embeddings (e.g. MIND-Full)
r2_cp, _ = chunked_probe_score(features, targets, task_type='regression', folds=5)

# Spatial block cross-validation & encoder-free spatial baselines
folds = spatial_fold_ids(lat, lon, folds=5, cell_deg=10.0, seed=0)
matern_r2, _ = matern_probe_score(lat, lon, targets, fold_assign=folds)
rfsi_r2, _ = rfsi_probe_score(lat, lon, targets, fold_assign=folds)
```
