# Installation & Quickstart

## Install

```bash
pip install neuralftw
```

Core dependencies include PyTorch, `huggingface-hub`, `safetensors`, `onnxruntime`, `scikit-learn`, `matplotlib`, and `torchid>=0.6.0` (pure PyTorch, no FAISS).
To stream cloud Zarr raster products (`aef` and `tessera`), add the `products` extra:

```bash
pip install 'neuralftw[products]'
```

## Input and Output Contract

Every encoder subclasses `neuralftw.LocationEncoder` (`torch.nn.Module`) and uses the same interface:

| Field | Convention |
|---|---|
| Spatial input | WGS84 `(lon, lat)` in degrees (`EPSG:4326` / GeoJSON order). Models whose upstream weights expect `(lat, lon)` (MIND, GeoCLIP, TaxaBind, SLED, TTE, GT-Loc) swap axes internally. |
| Tensor shape | Dynamic `(B, 2)` tensor in `forward(coords, year=None, month=None)`, or 1D NumPy arrays in `encode(lon, lat, year=None, month=None)`. |
| Temporal input | Optional `year` (and `month` for Climplicit), falling back to documented defaults when omitted. |
| Output | `float32` tensor or `ndarray` of shape `(B, embed_dim)`. |

## PyTorch and Quantized ONNX Inference

=== "PyTorch (`safetensors`)"

    ```python
    import numpy as np
    import torch
    import neuralftw

    # List all 40 presets without importing torch or pandas
    print(neuralftw.list_models())

    enc = neuralftw.get_model('mind', device='cpu')

    # Direct nn.Module forward pass
    coords = torch.tensor([[-122.4194, 37.7749], [8.5417, 47.3769]])
    emb = enc(coords)  # (2, 64), float32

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

    # Load quantized ONNX weights from taylor-geospatial/neuralftw-zoo
    onnx_enc = neuralftw.get_model('geoclip', backend='onnx', precision='int8')
    features = onnx_enc.encode(lon, lat)  # (2, 512), float32
    ```

## Global Grid Inference and Plotting

```python
import neuralftw

# Global 1-degree grid, or pass bounds=(lon_min, lat_min, lon_max, lat_max)
lon, lat, emb = neuralftw.encode_grid('sinr', step_deg=1.0, batch_size=8192)

# Pure-NumPy PCA to RGB projection
rgb = neuralftw.embeddings_to_rgb(emb, components=(0, 1, 2))

# Land-masked matplotlib figure
fig, ax = neuralftw.plot_embedding_map(
    lon, lat, emb, land_only=True, title='SINR (PC 1–3)'
)
```

## Standalone Probes and Spatial Baselines

All CoordBench probes and spatial baselines work directly on NumPy arrays:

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

# Nested-CV ridge probe with an unpenalized intercept
r2, fold_r2s = linear_probe_score(features, targets, task_type='regression', folds=5)

# Chunked Penalty (+CP) probe for Matryoshka-ordered embeddings
r2_cp, _ = chunked_probe_score(features, targets, task_type='regression', folds=5)

# Spatial block cross-validation and encoder-free baselines
folds = spatial_fold_ids(lat, lon, folds=5, cell_deg=10.0, seed=0)
matern_r2, _ = matern_probe_score(lat, lon, targets, fold_assign=folds)
rfsi_r2, _ = rfsi_probe_score(lat, lon, targets, fold_assign=folds)
```
