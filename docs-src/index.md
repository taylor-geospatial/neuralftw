---
title: NeuralFTW
hide:
  - navigation
  - toc
---

<div class="nftw-hero">
  <div class="nftw-eyebrow">Taylor Geospatial &middot; Geographic INR Model Zoo &amp; Evaluation Harness</div>
  <h1>NEURALFTW</h1>
  <p>
    An evaluation harness and multi-format model zoo for geographic Implicit Neural Representations (INRs) and location encoders, modeled on <code>torchgeo/geo-eval-harness</code>.
    All 40 presets share one pure-PyTorch <code>LocationEncoder</code> interface on WGS84 <code>(lon, lat)</code> degrees, with stripped Safetensors and quantized ONNX exports (<code>FP32</code>, <code>FP16</code>, <code>INT8</code>, <code>INT4</code>) evaluated across 60 CoordBench datasets.
  </p>
  <div class="nftw-cta-row">
    <a class="nftw-btn nftw-btn-primary" href="getting-started/installation/">Get Started &rarr;</a>
    <a class="nftw-btn" href="https://research.taylorgeospatial.org/neuralftw/">CoordBench Leaderboard &#8599;</a>
    <a class="nftw-btn" href="https://research.taylorgeospatial.org/neuralftw/demo.html">WebGPU Demo &#8599;</a>
    <a class="nftw-btn" href="https://huggingface.co/taylor-geospatial/neuralftw-zoo">HF Model Zoo &#8599;</a>
  </div>
</div>

<div class="nftw-grid">
  <a class="nftw-card" href="getting-started/installation/">
    <div class="nftw-card-tag">01 / Quickstart</div>
    <h3>Install &amp; Run Inference</h3>
    <p>Run PyTorch or quantized ONNX encoders on WGS84 coordinates, plot global maps, and call standalone probes.</p>
  </a>
  <a class="nftw-card" href="models/zoo/">
    <div class="nftw-card-tag">02 / Model Zoo</div>
    <h3>40 Presets &amp; Quantization</h3>
    <p>Inspect input/output contracts, stripped weight sizes, licenses, and FP32/FP16/INT8/INT4 ONNX benchmarks.</p>
  </a>
  <a class="nftw-card" href="benchmarks/coordbench/">
    <div class="nftw-card-tag">03 / CoordBench</div>
    <h3>60 Benchmarks, 12 Splits</h3>
    <p>Compare encoders and spatial baselines across random, spatial block (<code>1°–40°</code>), official, and urban/rural splits.</p>
  </a>
  <a class="nftw-card" href="contributing/add-model/">
    <div class="nftw-card-tag">04 / Contribute</div>
    <h3>Add Models &amp; Datasets</h3>
    <p>Benchmark your own encoder locally, contribute a new checkpoint to the zoo, or recommend a dataset for CoordBench.</p>
  </a>
</div>

## Pipeline

```mermaid
flowchart LR
    A["WGS84 Coords<br/>(lon, lat) + optional year/month"] --> B["Model Zoo (40 Presets)<br/>Safetensors · ONNX FP32/FP16/INT8/INT4"]
    B --> C["Downstream Inference<br/>Grid Maps · Edge CPU · WebGPU"]
    B --> D["CoordBench Harness<br/>60 Datasets · 12 Splits · 10 Probes"]
    D --> E["Leaderboard & Analysis<br/>Macro · Spatial Decay · Shift · Resolution"]
```
