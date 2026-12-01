# ONNX Quantization for Geographic INRs

Exporting geographic Implicit Neural Representations (INRs) to ONNX allows CPU and browser WebGPU inference without PyTorch.
Full FP32 checkpoints, however, can exceed browser memory limits or slow downloads (`432.29 MiB` for `mind`, `54.16 MiB` for `sled-s1-s2-ls`, and `36.20 MiB` for `geoclip`).
Coordinate networks are also more sensitive to quantization than vision or language backbones, particularly in coordinate projections, trigonometric activations, and first-layer SIREN weights (`w0 = 30`).

Below we compare five precision formats across five NeuralFTW encoders and show how to reproduce the exports with [`scripts/export_onnx.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/scripts/export_onnx.py).

## Benchmark Setup

We tested five precision variants across five encoders covering three architectures: residual SIREN (`mind`), multi-scale RFF with ReLU (`sled-s1-s2-ls`, `geoclip`), 16-layer H-SIREN (`climplicit`), and spherical-harmonic SIREN (`satclip-vit16-l40`).

- `fp32`: Dynamic-batch opset 18 ONNX baseline (`mind` exported as `(lon, lat) -> (B, 3072)` with PyTorch cosine parity `> 0.999999999`).
- `fp16_mixed`: Hidden linear layers (`Gemm`) wrapped in `Cast(FP32 -> FP16) -> Gemm(FP16) -> Cast(FP16 -> FP32)` with FP16 weights and biases, keeping positional encodings, trig ops, and first `w0 = 30` SIREN/H-SIREN layers in FP32.
- `int8_nbits`: Weight-only 8-bit block quantization (`com.microsoft:MatMulNBits`, `bits=8`, asymmetric, `block_size=128`, plus `block_size=32` on `mind` WebGPU).
- `int8_dyn`: Dynamic activation and weight quantization via `onnxruntime.quantization.quantize_dynamic` (`QuantType.QInt8`) with the same protected layers.
- `int4_nbits`: Weight-only 4-bit block quantization (`com.microsoft:MatMulNBits`, `bits=4`, asymmetric, `block_size=128`, plus `block_size=32` on `mind`).

Because `MatMulNBitsQuantizer` operates only on `MatMul` nodes, we rewrote all non-excluded `Gemm(A, B, C, transB=1)` nodes to `MatMul(A, B^T) + Add(C)` before quantizing.
We also deduplicated identical transposed and quantized initializers so shared-weight graphs (such as `climplicit`'s four monthly passes) do not duplicate weights.
Across every quantized variant, we kept coordinate projections (`EqualEarth`, RFF `MatMul`, spherical harmonics) and the first `w0 = 30` SIREN/H-SIREN layer (`first.linear` in `mind`, `layers.0` in `climplicit`, and `layers.0` in `satclip-vit16-l40`) in FP32.
We also ran an ablation on `satclip-vit16-l40` that quantizes `layers.0`.

We measured each variant across three evaluations:

1. **Numerical fidelity and probing.** On `satclip-air-temp` (`N = 3,076`), we recorded cosine similarity and max absolute error against FP32, median CPU latency over 3 runs after 1 warmup on ONNX Runtime 1.32.0, and 5-fold Ridge $R^2$ (`neuralftw.probes.linear_probe_score`, `random` and `spatial 10°` splits, `seed=0`).
2. **Spatial scale and geometry.** On `worldclim-bio1` land points (`N = 18,068`), we evaluated 48 log-spaced geodesic lags from `1 km` to `8,000 km` (`pairs_per_lag = 1024`, `seed=0`) using identical anchor-offset pairs across variants so `ΔHS (%)` carries zero Monte Carlo noise. `Nugget 1 km` gives $\gamma(1\text{ km})$ and its share of the variogram sill, while `PR` gives the covariance participation ratio on base land embeddings.
3. **Browser WebGPU and WASM.** In headless Chrome on Apple Silicon Metal WebGPU (`shader-f16=true`, `N = 3,076`), we compared `onnxruntime-web@1.31.1` against `1.20.1`.

## Results: MIND (64-d, 256-d, and 3072-d Prefixes)

| Slice | Variant | Size (MiB) | CPU (ms) | `min_cos` | `mean_cos` | `max_diff` | Rand $R^2$ (`Δ`) | Spat 10° $R^2$ (`Δ`) | Half-Sill (km) | `ΔHS (%)` | Nugget 1 km (`% sill`) | `PR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64-d** | `fp32` | 432.29 | 358.8 | 1.00000 | 1.00000 | 0.0000 | 0.9450 (+0.0000) | 0.9429 (+0.0000) | 1006.7 | +0.00% | 0.0241 (0.00%) | 21.30 |
| **64-d** | `fp16_mixed` | 216.20 | 1524.3 | 0.99999 | 1.00000 | 0.0272 | 0.9450 (-0.0000) | 0.9429 (-0.0000) | 1006.7 | +0.00% | 0.0251 (0.00%) | 21.30 |
| **64-d** | `int8_nbits` | 112.49 | 387.1 | 0.99914 | 0.99995 | 0.3391 | 0.9449 (-0.0001) | 0.9427 (-0.0002) | 1006.8 | +0.01% | 0.0241 (0.00%) | 21.30 |
| **64-d** | `int8_dyn` | 108.26 | 277.6 | 0.85131 | 0.99419 | 6.1644 | 0.9439 (-0.0011) | 0.9417 (-0.0012) | 1005.8 | -0.09% | 0.5162 (0.05%) | 21.30 |
| **64-d** | `int4_nbits (bs=128)` | 58.07 | 955.1 | 0.81898 | 0.98734 | 4.3612 | 0.9391 (-0.0059) | 0.9358 (-0.0071) | 1005.4 | -0.13% | 0.0218 (0.00%) | 21.62 |
| **64-d** | `int4_nbits (bs=32)` | 69.46 | 980.7 | 0.83376 | 0.99069 | 3.6499 | 0.9424 (-0.0026) | 0.9402 (-0.0027) | 1002.0 | -0.47% | 0.0223 (0.00%) | 21.49 |
| **256-d** | `fp32` | 432.29 | 358.8 | 1.00000 | 1.00000 | 0.0000 | 0.9474 (+0.0000) | 0.9338 (+0.0000) | 603.3 | +0.00% | 0.1309 (0.00%) | 47.22 |
| **256-d** | `fp16_mixed` | 216.20 | 1524.3 | 0.99999 | 1.00000 | 0.0395 | 0.9474 (-0.0000) | 0.9338 (-0.0000) | 603.3 | +0.00% | 0.1370 (0.00%) | 47.22 |
| **256-d** | `int8_nbits` | 112.49 | 387.1 | 0.99887 | 0.99988 | 0.5263 | 0.9472 (-0.0002) | 0.9335 (-0.0003) | 603.2 | -0.01% | 0.1309 (0.00%) | 47.22 |
| **256-d** | `int8_dyn` | 108.26 | 277.6 | 0.84408 | 0.98788 | 6.1644 | 0.9458 (-0.0016) | 0.9343 (+0.0004) | 601.8 | -0.25% | 3.221 (0.12%) | 47.24 |
| **256-d** | `int4_nbits (bs=128)` | 58.07 | 955.1 | 0.81564 | 0.97001 | 5.5993 | 0.9405 (-0.0069) | 0.9291 (-0.0047) | 592.0 | -1.88% | 0.1241 (0.00%) | 48.11 |
| **256-d** | `int4_nbits (bs=32)` | 69.46 | 980.7 | 0.85111 | 0.97750 | 4.5035 | 0.9441 (-0.0033) | 0.9320 (-0.0019) | 593.7 | -1.58% | 0.1254 (0.00%) | 47.82 |
| **3072-d** | `fp32` | 432.29 | 358.8 | 1.00000 | 1.00000 | 0.0000 | 0.9271 (+0.0000) | 0.8771 (+0.0000) | 200.6 | +0.00% | 2.312 (0.01%) | 426.58 |
| **3072-d** | `fp16_mixed` | 216.20 | 1524.3 | 0.99999 | 1.00000 | 0.0517 | 0.9271 (+0.0000) | 0.8771 (-0.0000) | 200.6 | +0.00% | 2.435 (0.01%) | 426.58 |
| **3072-d** | `int8_nbits` | 112.49 | 387.1 | 0.99844 | 0.99965 | 0.7895 | 0.9272 (+0.0001) | 0.8771 (+0.0000) | 200.5 | -0.02% | 2.313 (0.01%) | 426.63 |
| **3072-d** | `int8_dyn` | 108.26 | 277.6 | 0.74856 | 0.96630 | 6.8546 | 0.9249 (-0.0022) | 0.8790 (+0.0019) | 201.1 | +0.27% | 59.52 (0.30%) | 427.20 |
| **3072-d** | `int4_nbits (bs=128)` | 58.07 | 955.1 | 0.80093 | 0.91984 | 6.8168 | 0.9217 (-0.0053) | 0.8697 (-0.0074) | 197.8 | -1.37% | 2.271 (0.01%) | 438.88 |
| **3072-d** | `int4_nbits (bs=32)` | 69.46 | 980.7 | 0.83112 | 0.93875 | 5.9777 | 0.9222 (-0.0048) | 0.8703 (-0.0068) | 198.7 | -0.93% | 2.276 (0.01%) | 434.90 |

## Results: Four Zoo Models

| Model | Variant | Size (MiB) | CPU (ms) | `min_cos` | `mean_cos` | `max_diff` | Rand $R^2$ (`Δ`) | Spat 10° $R^2$ (`Δ`) | Half-Sill (km) | `ΔHS (%)` | Nugget 1 km (`% sill`) | `PR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sled-s1-s2-ls`** | `fp32` | 54.16 | 50.9 | 1.00000 | 1.00000 | 0.0000 | 0.7226 (+0.0000) | 0.4347 (+0.0000) | 543.1 | +0.00% | 0.00110 (0.00%) | 14.57 |
| (RFF+ReLU) | `fp16_mixed` | 27.13 | 92.9 | 1.00000 | 1.00000 | 0.0018 | 0.7226 (+0.0001) | 0.4347 (-0.0000) | 543.1 | -0.00% | 0.00112 (0.00%) | 14.57 |
| | `int8_nbits` | 14.18 | 57.8 | 0.99992 | 0.99998 | 0.0230 | 0.7229 (+0.0003) | 0.4375 (+0.0028) | 543.1 | +0.01% | 0.00111 (0.00%) | 14.56 |
| | `int8_dyn` | 13.65 | 32.1 | 0.99851 | 0.99967 | 0.0844 | 0.7226 (+0.0000) | 0.4364 (+0.0017) | 544.5 | +0.25% | 0.00365 (0.00%) | 14.57 |
| | `int4_nbits` | 7.37 | 117.1 | 0.98033 | 0.99356 | 0.4177 | 0.7252 (+0.0026) | 0.4231 (-0.0117) | 546.7 | +0.66% | 0.00107 (0.00%) | 14.29 |
| **`geoclip`** | `fp32` | 36.20 | 33.1 | 1.00000 | 1.00000 | 0.0000 | 0.9285 (+0.0000) | 0.9153 (+0.0000) | 135.9 | +0.00% | 0.000778 (0.84%) | 57.54 |
| (RFF+ReLU) | `fp16_mixed` | 18.15 | 63.1 | 1.00000 | 1.00000 | 0.0001 | 0.9285 (-0.0000) | 0.9153 (-0.0000) | 135.9 | +0.00% | 0.000778 (0.84%) | 57.54 |
| | `int8_nbits` | 9.53 | 32.7 | 0.99978 | 0.99991 | 0.0009 | 0.9284 (-0.0001) | 0.9151 (-0.0001) | 135.8 | -0.05% | 0.000778 (0.84%) | 57.55 |
| | `int8_dyn` | 9.18 | 26.3 | 0.99927 | 0.99969 | 0.0016 | 0.9285 (-0.0000) | 0.9152 (-0.0000) | 135.7 | -0.08% | 0.000786 (0.85%) | 57.59 |
| | `int4_nbits` | 4.99 | 77.5 | 0.93150 | 0.97510 | 0.0161 | 0.9259 (-0.0026) | 0.9128 (-0.0025) | 132.2 | -2.67% | 0.000809 (0.85%) | 59.06 |
| **`climplicit`** | `fp32` | 16.17 | 164.1 | 1.00000 | 1.00000 | 0.0000 | 0.9858 (+0.0000) | 0.9822 (+0.0000) | 578.6 | +0.00% | 0.0286 (0.00%) | 7.88 |
| (16L H-SIREN) | `fp16_mixed` | 8.28 | 181.6 | 0.99999 | 1.00000 | 0.0208 | 0.9858 (+0.0000) | 0.9822 (+0.0000) | 578.6 | -0.00% | 0.0299 (0.00%) | 7.88 |
| | `int8_nbits` | 4.58 | 149.9 | 0.99770 | 0.99971 | 0.3994 | 0.9857 (-0.0000) | 0.9821 (-0.0001) | 578.1 | -0.09% | 0.0288 (0.00%) | 7.88 |
| | `int8_dyn` | 4.45 | 147.1 | 0.42069 | 0.96401 | 6.2067 | 0.9797 (-0.0061) | 0.9768 (-0.0054) | 568.5 | -1.74% | 1.074 (0.18%) | 7.99 |
| | `int4_nbits` | 2.62 | 226.3 | 0.73222 | 0.92878 | 3.3608 | 0.9807 (-0.0051) | 0.9765 (-0.0057) | 563.7 | -2.58% | 0.0266 (0.00%) | 8.34 |
| **`satclip-vit16-l40`** | `fp32` | 6.26 | 28.5 | 1.00000 | 1.00000 | 0.0000 | 0.8329 (+0.0000) | 0.7603 (+0.0000) | 446.7 | +0.00% | 0.00795 (0.00%) | 21.39 |
| (SH+SIREN) | `fp16_mixed` (L0 FP32) | 5.51 | 23.1 | 1.00000 | 1.00000 | 0.0046 | 0.8329 (+0.0000) | 0.7603 (-0.0000) | 446.7 | +0.00% | 0.00805 (0.00%) | 21.39 |
| | `fp16_mixed_incl_l0` | 3.94 | 26.7 | 1.00000 | 1.00000 | 0.0051 | 0.8329 (-0.0000) | 0.7603 (-0.0000) | 446.7 | +0.00% | 0.00810 (0.00%) | 21.39 |
| | `int8_nbits` (L0 FP32) | 5.15 | 28.1 | 1.00000 | 1.00000 | 0.0276 | 0.8328 (-0.0001) | 0.7603 (-0.0001) | 446.7 | +0.01% | 0.00795 (0.00%) | 21.39 |
| | `int8_nbits_incl_l0` | 2.87 | 27.0 | 0.99996 | 0.99999 | 0.0517 | 0.8328 (-0.0001) | 0.7603 (-0.0001) | 446.7 | +0.01% | 0.00795 (0.00%) | 21.39 |
| | `int8_dyn` | 2.79 | 26.0 | 0.99935 | 0.99995 | 0.2156 | 0.8325 (-0.0003) | 0.7595 (-0.0008) | 446.7 | +0.01% | 0.0341 (0.00%) | 21.39 |
| | `int4_nbits` (L0 FP32) | 4.96 | 26.2 | 0.99889 | 0.99927 | 0.4489 | 0.8316 (-0.0012) | 0.7591 (-0.0012) | 446.7 | +0.01% | 0.00796 (0.00%) | 21.37 |
| | `int4_nbits_incl_l0` | 2.27 | 30.6 | 0.99004 | 0.99808 | 0.8643 | 0.8292 (-0.0036) | 0.7555 (-0.0048) | 445.8 | -0.19% | 0.00796 (0.00%) | 21.38 |

## Results: NeRF-Earth Hash-Grid + SIREN Encoders

Because NeRF-Earth models combine multiresolution spherical hash tables (`Gather` lookup tables) with a SIREN MLP (with `n10`'s 16 tables accounting for `4.00 GiB` of its `4.30 GiB` checkpoint), `scripts/export_onnx.py` quantizes both the hidden linear layers and the hash tables while keeping the first `w0 = 30` SIREN layer (`location_tower.hidden_layers.0`) in FP32:

- **`fp16`**: hidden `Gemm` layers and hash tables stored in FP16 (`Gather(fp16) -> Cast(fp32)`).
- **`int8`**: hidden linear layers use `MatMulNBits` INT8 (`block_size=128`); hash tables use per-column unsigned INT8 affine dequantization.
- **`int4`**: hidden linear layers use `MatMulNBits` INT4 (`block_size=32`); hash tables use row-block (`bs=128`) 4-bit nibble packing (`2 x uint4` per byte) unpacked with standard opset-18 FP32 arithmetic.

For `nerf-earth-n10`, `fp32` and `fp16` exceed protobuf's 2 GiB single-file limit and store tensors in companion `.onnx.data` sidecars (`neuralftw.get_model(..., backend='onnx')` auto-downloads the sidecar and hardlinks both files together so ONNX Runtime >= 1.21 accepts Hugging Face Hub cache symlinks), whereas `int8` (`1,080.17 MiB`, 4.0× smaller) and `int4` (`611.47 MiB`, 7.0× smaller) fit into single self-contained `.onnx` files.
We ran the same `satclip-air-temp` probing and paired `worldclim-bio1` variogram protocol on an NVIDIA L4 GPU (`CUDAExecutionProvider`, `N = 3,076` median latency):

| Model | Variant | Size (MiB) | Format | L4 (ms) | `min_cos` | `mean_cos` | `max_diff` | Rand $R^2$ (`Δ`) | Spat 10° $R^2$ (`Δ`) | Half-Sill (km) | `ΔHS (%)` | Nugget 1 km (`% sill`) | `PR` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nerf-earth-n10`** (`1023-d`) | `fp32` | 4,306.15 | `.onnx` + `.data` | 20.3 | 1.00000 | 1.00000 | 0.0000 | 0.9518 (+0.0000) | 0.9214 (+0.0000) | 677.4 | +0.00% | 0.00094 (0.28%) | 16.52 |
| | `fp16` | 2,154.11 | `.onnx` + `.data` | 17.8 | 1.00000 | 1.00000 | 0.0002 | 0.9518 (-0.0000) | 0.9214 (-0.0000) | 677.4 | -0.00% | 0.00094 (0.28%) | 16.52 |
| | `int8` | 1,080.17 | Single file | 22.3 | 0.99945 | 0.99989 | 0.0080 | 0.9516 (-0.0001) | 0.9213 (-0.0001) | 677.7 | +0.05% | 0.00094 (0.28%) | 16.51 |
| | `int4` (`bs=32`) | 611.47 | Single file | 23.0 | 0.98811 | 0.99816 | 0.0322 | 0.9498 (-0.0020) | 0.9178 (-0.0035) | 679.5 | +0.31% | 0.00095 (0.28%) | 16.30 |
| **`nerf-earth-smooth-global`** (`256-d`) | `fp32` | 6.36 | Single file | 3.6 | 1.00000 | 1.00000 | 0.0000 | 0.9557 (+0.0000) | 0.9332 (+0.0000) | 1646.5 | +0.00% | 0.00000 (0.00%) | 5.57 |
| | `fp16` | 3.58 | Single file | 3.7 | 1.00000 | 1.00000 | 0.0004 | 0.9556 (-0.0000) | 0.9332 (+0.0000) | 1646.5 | +0.00% | 0.00000 (0.00%) | 5.57 |
| | `int8` | 2.24 | Single file | 3.6 | 0.99960 | 0.99985 | 0.0051 | 0.9556 (-0.0000) | 0.9329 (-0.0003) | 1646.5 | -0.00% | 0.00000 (0.00%) | 5.58 |
| | `int4` (`bs=32`) | 1.68 | Single file | 4.0 | 0.91701 | 0.96478 | 0.0765 | 0.9549 (-0.0008) | 0.9316 (-0.0016) | 1651.6 | +0.31% | 0.00000 (0.00%) | 5.60 |
| **`nerf-earth-hashgrid-depth4`** (`256-d`) | `fp32` | 7.36 | Single file | 3.6 | 1.00000 | 1.00000 | 0.0000 | 0.9452 (+0.0000) | 0.9144 (+0.0000) | 1531.1 | +0.00% | 0.00000 (0.00%) | 11.22 |
| | `fp16` | 4.09 | Single file | 3.4 | 0.99998 | 1.00000 | 0.0015 | 0.9452 (+0.0000) | 0.9142 (-0.0001) | 1531.0 | -0.00% | 0.00000 (0.00%) | 11.22 |
| | `int8` | 2.50 | Single file | 3.5 | 0.99348 | 0.99912 | 0.0205 | 0.9451 (-0.0001) | 0.9139 (-0.0005) | 1531.4 | +0.02% | 0.00000 (0.00%) | 11.20 |
| | `int4` (`bs=32`) | 1.84 | Single file | 4.1 | 0.51240 | 0.85091 | 0.2015 | 0.9449 (-0.0003) | 0.9187 (+0.0043) | 1593.2 | +4.06% | 0.00000 (0.00%) | 10.97 |

Across all three encoders, `fp16` and `int8` leave variogram half-sill (`|ΔHS| <= 0.05%`), 1 km nugget, participation ratio, and `satclip-air-temp` $R^2$ (`|Δ| <= 0.0005`) intact.
At 4 bits, `nerf-earth-n10` holds `mean_cos = 0.99816` (`min_cos = 0.98811`, `ΔHS = +0.31%`) with no nugget inflation (`0.28%` vs. `0.28%`), whereas the compact 256-d `nerf-earth-hashgrid-depth4` is more sensitive to 4-bit hash-table packing (`mean_cos = 0.85091`, `ΔHS = +4.06%`).

### Full 63-Dataset CoordBench: `nerf-earth` `FP32` vs. `INT8` vs. `INT4`

To verify whether 4× (`int8`, `1,080 MiB`) and 7× (`int4`, `611 MiB`) compression retain `nerf-earth`'s downstream ranking across the full benchmark suite, we evaluated both single-file quantized ONNX variants across all 63 CoordBench datasets and all 12 split regimes (`808` rows each; macro-averaged per dataset).
When substituted for `fp32` against the other 42 full-coverage encoders in `results/coordbench_results.csv`, both `int8` and `int4` remain **#1 overall** at every spatial holdout scale from `0°` to `40°`:

| Split Regime | Datasets | `fp32` (`4,306 MiB`) | `int8` (`1,080 MiB`) | `int8 Δ` (median) | `int4` (`611 MiB`) | `int4 Δ` (median) |
|---|---:|---:|---:|---:|---:|---:|
| **Random (`0°`)** | 57 | 0.7247 | 0.7246 | -0.0001 (-0.0001) | 0.7230 | -0.0017 (-0.0012) |
| **Spatial `1°`** | 57 | 0.6911 | 0.6910 | -0.0000 (-0.0002) | 0.6886 | -0.0024 (-0.0016) |
| **Spatial `2°`** | 57 | 0.6680 | 0.6679 | -0.0001 (-0.0001) | 0.6656 | -0.0024 (-0.0018) |
| **Spatial `5°`** | 57 | 0.6290 | 0.6297 | +0.0007 (-0.0002) | 0.6221 | -0.0069 (-0.0014) |
| **Spatial `10°`** | 57 | 0.5932 | 0.5948 | +0.0016 (-0.0001) | 0.5823 | -0.0109 (-0.0016) |
| **Spatial `20°`** | 57 | 0.5434 | 0.5442 | +0.0008 (+0.0000) | 0.5333 | -0.0101 (-0.0031) |
| **Spatial `40°`** | 57 | 0.4654 | 0.4725 | +0.0071 (+0.0001) | 0.4616 | -0.0037 (-0.0020) |
| **Official** | 6 | 0.6393 | 0.6392 | -0.0001 (-0.0002) | 0.6386 | -0.0007 (-0.0006) |
| **Urban stratified** | 8 | 0.7764 | 0.7747 | -0.0018 (-0.0003) | 0.7755 | -0.0010 (-0.0024) |
| **Rural stratified** | 8 | 0.9196 | 0.9196 | -0.0000 (-0.0001) | 0.9188 | -0.0008 (-0.0010) |
| **Train urban -> Rural** | 8 | 0.3246 | 0.3240 | -0.0006 (-0.0004) | 0.3021 | -0.0225 (-0.0093) |
| **Train rural -> Urban** | 8 | 0.2032 | 0.2087 | +0.0056 (+0.0010) | 0.2333 | +0.0301 (-0.0030) |

- **`int8` is effectively lossless across CoordBench:** median per-dataset drift is within `±0.0002` at every scale (`0°–40°`), worst random-split drop is `-0.0013` (`places-diabetes`), worst spatial-`10°` drop is `-0.0037` (`places-chd`), and the three multilabel species benchmarks (`sinr-iucn`, `sinr-snt`, `geolifeclef-pa`) shift by at most `0.0001` mAP.
- **`int4` trades a small tail on regional spatial extrapolation for a 7× smaller single file:** median per-dataset drop is only `-0.0012` at `0°` and `-0.0016` at `10°` (species mAP stays within `-0.0016` to `+0.0014`), while three regional spatial-`10°` benchmarks (`dm-ethiopia_crops` `-0.2345`, `california-housing` `-0.1441`, `mosaiks-elevation` `-0.1135`) account for most of the `-0.0109` mean gap. Even with those three outliers, `nerf-earth` `int4` still leads the next non-NeRF-Earth model (`mind-3072`) by `+0.062` at `0°` (`0.7230` vs. `0.6610`) and `+0.164` at `10°` (`0.5823` vs. `0.4182`).

## Results: Chrome WebGPU and WASM (`N = 3,076`)

| Model / Variant | Size (MiB) | `ort-web@1.31.1` WebGPU | `ort-web@1.31.1` WASM | `ort-web@1.20.1` WebGPU | `ort-web@1.20.1` WASM | WebGPU `cos` vs CPU FP32 |
|---|---:|---|---|---|---|---|
| `geoclip / fp32` | 36.20 | **20.3 ms** (OK) | 1131.4 ms (OK) | 167.4 ms (OK) | 1153.4 ms (OK) | 1.000000 |
| `geoclip / fp16_mixed` | 18.15 | **15.6 ms** (OK) | 1137.3 ms (OK) | 148.0 ms (OK) | 1106.4 ms (OK) | 0.999987 |
| `geoclip / int8_nbits` | 9.53 | **84.4 ms** (OK) | 1086.8 ms (OK) | FAIL (`bits=8` unsupported) | FAIL | 0.999915 |
| `geoclip / int8_dyn` | 9.18 | 1140.0 ms (WASM fallback) | 1124.7 ms (OK) | 1149.5 ms (WASM fallback) | 1150.3 ms (OK) | 0.999572 |
| `geoclip / int4_nbits` | 4.99 | **91.7 ms** (OK) | 1096.6 ms (OK) | 172.6 ms (**CORRUPT `cos=-0.154`**) | 1118.4 ms (OK) | 0.967955 (`1.31.1`) |
| `mind / fp32` | 432.29 | **FAIL (Chrome OOM)** | **FAIL (OOM)** | **FAIL (Chrome OOM)** | **FAIL (OOM)** | — |
| `mind / fp16_mixed` | 216.20 | **132.1 ms** (OK) | FAIL (`B=3076` OOM) | 1911.2 ms (OK) | FAIL (OOM) | 64d `0.99977` / 3072d `0.99862` |
| `mind / int8_nbits (bs=128)` | 112.49 | **836.1 ms** (OK) | FAIL (`B=3076`/`256` OOM) | FAIL (`bits=8` unsupported) | FAIL | 64d `0.99987` / 3072d `0.99918` |
| `mind / int8_nbits (bs=32)` | 125.15 | 2967.4 ms (OK) | — | — | — | 64d `0.99987` / 3072d `0.99940` |
| `mind / int8_dyn` | 108.26 | FAIL (WASM fallback OOM) | FAIL (OOM) | FAIL (WASM fallback OOM) | FAIL (OOM) | — |
| `mind / int4_nbits (bs=128)` | 58.07 | **788.2 ms** (OK) | FAIL (`B=3076` OOM) | 945.2 ms (OK) | FAIL (OOM) | 64d `0.96006` / 3072d `0.85650` |
| `mind / int4_nbits (bs=32)` | 69.46 | **243.2 ms** (OK) | **OK `1313.9 ms` (`B=256`)** | 649.8 ms (OK) | FAIL (`B=3076` OOM) | 64d `0.97471` / 3072d `0.87081` |

## Findings

### Weight-only `MatMulNBits` avoids SIREN nugget spikes

Dynamic INT8 (`int8_dyn`) quantizes intermediate activations per tensor onto an 8-bit integer grid before each linear layer.
Periodic SIREN and H-SIREN networks push those discrete activation steps through `sin(x)` across many layers, injecting jitter between points 1 km apart.
Under `int8_dyn`, the 1 km nugget $\gamma(1\text{ km})$ jumps 21.4–25.7× across `mind` slices and 37.5× on 16-layer `climplicit` (where `min_cos` drops to `0.42069` and spatial 10° $R^2$ falls by `-0.0054`).
Even shallow or ReLU encoders show 3.3–4.3× nugget increases under `int8_dyn`.
In addition, `onnxruntime-web` has no WebGPU kernel for dynamic INT8, forcing `geoclip / int8_dyn` onto WASM (`1140.0 ms`) and causing `mind / int8_dyn` to run out of memory in Chrome.

Weight-only `MatMulNBits` keeps activations in FP32 and dequantizes weights per block during matrix multiplication.
Across all five models, `int8_nbits` cuts file size by ~3.8× while preserving the 1 km nugget, holding `|ΔHS| <= 0.09%`, keeping `mean_cos >= 0.99965`, and changing spatial 10° $R^2$ by at most `-0.0003`.
Weight-only `int4_nbits` also avoids nugget spikes, though 4-bit weight noise lowers `mean_cos` on deep periodic models (`0.92878` on `climplicit`; `0.91984` on `mind` 3072-d at `bs=128`, rising to `0.93875` at `bs=32`) and shifts spatial 10° $R^2$ by `-0.0012` to `-0.0117`.

### Keep positional encodings and first SIREN layers in FP32

Coordinate projections, trig ops (`Sin`, `Cos`, `Sinh`), and the first `w0 = 30` SIREN/H-SIREN layer amplify rounding error before downstream layers can average it out.
Using `onnxconverter_common.float16.convert_float_to_float16` with block lists still inserts FP16 casts between blocked nodes, which dropped `geoclip` to `min_cos = 0.4743` (`mean_cos = 0.9158`) and `mind` 3072-d to `min_cos = 0.9705` (`max_diff = 2.29`).

Wrapping only hidden `Gemm` nodes with explicit FP32-to-FP16 and FP16-to-FP32 casts leaves every projection, trig op, and first-layer SIREN weight in FP32.
This `fp16_mixed` layout halves file size with `min_cos >= 0.99999`, `0.00%` half-sill drift, and zero $R^2$ loss across all five models.
Because CPUs lack fast FP16 `Gemm` and pay cast overhead, `fp16_mixed` is slower than FP32 on CPU (`1524.3 ms` vs. `358.8 ms` on `mind`); its speedup appears on WebGPU with `shader-f16`.

The `satclip-vit16-l40` ablation shows why protecting `layers.0` (`512 x 1600`, most of the checkpoint) matters at lower precision.
Quantizing `layers.0` at 8 bits shrinks the file from `5.15 MiB` to `2.87 MiB` with `ΔR^2 = -0.0001`, whereas quantizing it at 4 bits widens the spatial 10° $R^2$ drop from `-0.0012` to `-0.0048`.

### Browser WebGPU runtime and block size

Upgrading `onnxruntime-web` from `1.20.1` to `1.31.1` cuts WebGPU latency 8–14× on FP32 and `fp16_mixed` (`geoclip / fp16_mixed`: `148.0 ms` to `15.6 ms`; `mind / fp16_mixed`: `1911.2 ms` to `132.1 ms`).
Version `1.31.1` also fixes 4-bit WebGPU corruption (`geoclip / int4_nbits` was `cos = -0.154` on `1.20.1` vs. `0.967955` on `1.31.1`) and adds WebGPU and WASM support for 8-bit `MatMulNBits`.

Because `mind / fp32` (`432.29 MiB`) runs out of memory in Chrome on both WebGPU and WASM, browser deployment requires quantization.
On `onnxruntime-web@1.31.1`, `mind / fp16_mixed` (`216.20 MiB`) is fastest on WebGPU (`132.1 ms`), while `mind / int8_nbits (bs=128)` (`112.49 MiB`) halves the download again (`836.1 ms`, `cos = 0.99987` at 64-d).
For 4-bit browser deployment, `block_size=32` (`69.46 MiB`) outperforms `block_size=128` (`58.07 MiB`) on both speed and accuracy.
It runs 3.2× faster on WebGPU (`243.2 ms` vs. `788.2 ms`), cuts 64-d spatial 10° $R^2$ loss from `-0.0071` to `-0.0027`, and is the only `mind` variant that runs under WASM (`1313.9 ms` at `B = 256`).
For 8-bit `MatMulNBits`, `bs=128` is 3.5× faster on WebGPU than `bs=32` (`836.1 ms` vs. `2967.4 ms`), so `bs=128` remains the default.

## Recommended Defaults and Export Commands

- **CPU (4× smaller, near-lossless):** `--quantize int8` (`block_size=128`).
- **WebGPU (2× smaller, lowest latency, lossless):** `--quantize fp16` with `onnxruntime-web>=1.31.1`.
- **Bandwidth- or memory-limited WebGPU / WASM (6–7× smaller):** `--quantize int4 --block-size 32` with `onnxruntime-web>=1.31.1`.

[`scripts/export_onnx.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/scripts/export_onnx.py) applies the hidden-only FP16 `Gemm` wrapper, `Gemm -> MatMul + Add` rewrite, initializer deduplication, and `MatMulNBitsQuantizer` with automatic protection for positional encodings and first `w0 = 30` SIREN/H-SIREN layers:

```bash
# Mixed FP16 for WebGPU (writes staging/mind/model_fp16.onnx)
uv run --with onnx --with onnxruntime --with onnxscript \
  python scripts/export_onnx.py --staging-dir /tmp/onnx_stage --models mind --quantize fp16

# Weight-only INT8 (block_size=128, writes staging/<model_id>/model_int8.onnx)
uv run --with onnx --with onnxruntime --with onnxscript \
  python scripts/export_onnx.py --staging-dir /tmp/onnx_stage --models mind geoclip climplicit --quantize int8

# Weight-only INT4 tuned for browser WebGPU & WASM (writes staging/mind/model_int4_bs32.onnx)
uv run --with onnx --with onnxruntime --with onnxscript \
  python scripts/export_onnx.py --staging-dir /tmp/onnx_stage --models mind --quantize int4 --block-size 32
```
