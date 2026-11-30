---
title: NeuralFTW
hide:
  - navigation
  - toc
---

<div class="nftw-hero">
  <div class="nftw-eyebrow">Taylor Geospatial &middot; Standardized Geographic INR Eval Harness &amp; Model Zoo</div>
  <h1>NEURALFTW</h1>
  <p>
    A standardized evaluation harness and multi-format model zoo for <strong>geographic Implicit Neural Representations (INRs)</strong> and location encoders—similar in spirit to <code>torchgeo/geo-eval-harness</code>, built around a single pure-PyTorch <code>LocationEncoder</code> contract, stripped Safetensors &amp; quantized ONNX checkpoints (FP32 / FP16 / INT8 / INT4), and the growing <strong>CoordBench</strong> downstream benchmark suite.
  </p>
  <div class="nftw-cta-row">
    <a class="nftw-btn nftw-btn-primary" href="getting-started/installation/">Get Started &rarr;</a>
    <a class="nftw-btn" href="https://research.taylorgeospatial.org/neuralftw/">CoordBench Leaderboard &#8599;</a>
    <a class="nftw-btn" href="https://research.taylorgeospatial.org/neuralftw/demo.html">WebGPU Live Demo &#8599;</a>
    <a class="nftw-btn" href="https://huggingface.co/taylor-geospatial/neuralftw-zoo">HF Model Zoo &#8599;</a>
  </div>
</div>

## What's Inside

<div class="nftw-grid">
  <a class="nftw-card" href="getting-started/installation/">
    <div class="nftw-card-tag">01 / Quickstart</div>
    <h3>Installation &amp; Python API</h3>
    <p>Install via pip, run PyTorch or quantized ONNX inference on WGS84 <code>(lon, lat)</code> coordinates, and render global embedding maps in minutes.</p>
  </a>
  <a class="nftw-card" href="models/zoo/">
    <div class="nftw-card-tag">02 / Model Zoo</div>
    <h3>Multi-Format INR Zoo</h3>
    <p>37+ location encoders under one <code>nn.Module</code> contract—zero third-party wrapper dependencies, stripped Safetensors, and FP32/FP16/INT8/INT4 ONNX exports.</p>
  </a>
  <a class="nftw-card" href="benchmarks/coordbench/">
    <div class="nftw-card-tag">03 / CoordBench</div>
    <h3>Standardized Eval Harness</h3>
    <p>60+ geographic benchmarks across 10 domains, evaluated over random, multi-scale spatial block-CV (<code>1°–40°</code>), official, and urban/rural splits.</p>
  </a>
  <a class="nftw-card" href="contributing/add-model/">
    <div class="nftw-card-tag">04 / Contribute</div>
    <h3>Add a Model or Dataset</h3>
    <p>Bring your own coordinate encoder (via Python decorator, CLI <code>--target</code>, or PR) or recommend new geographic benchmarks as CoordBench grows.</p>
  </a>
</div>

## Architecture at a Glance

```mermaid
flowchart LR
    A["WGS84 Coords<br/>(lon, lat) + optional year/month"] --> B["Model Zoo<br/>PyTorch Safetensors<br/>ONNX FP32 / FP16 / INT8 / INT4"]
    B --> C["Downstream Usage<br/>Grid Maps · Edge CPU · Browser WebGPU"]
    B --> D["CoordBench Harness<br/>60+ Datasets · 12 Splits · 10 Probes"]
    D --> E["Leaderboard & Analysis<br/>Macro · Spatial Decay · Shift · Resolution"]
```

## Minimal Example

```python
import numpy as np
import neuralftw

# PyTorch inference via unified (lon, lat) WGS84 contract
enc = neuralftw.get_model('mind', device='cpu')
lon, lat = np.array([-122.4194, 8.5417]), np.array([37.7749, 47.3769])
emb = enc.encode(lon, lat)  # (2, 64), float32

# Quantized ONNX inference (FP32, FP16, INT8, INT4) for edge / browser deployment
onnx_enc = neuralftw.get_model('geoclip', backend='onnx', precision='int8')
emb_q = onnx_enc.encode(lon, lat)  # (2, 512), float32
```

```bash
# Run a standardized spatial block-CV sweep from the CLI
neuralftw coord --model satclip --datasets worldclim satclip-air-temp \
  --methods linear --split both --cell-deg 2 10 20 40 --output results/satclip.csv --resume
```
