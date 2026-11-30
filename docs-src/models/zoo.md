# Model Zoo & I/O Contract

All stripped location-encoder checkpoints and dynamic-batch ONNX exports live in [`taylor-geospatial/neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo) (with MIND FP32 weights hosted at [`taylor-geospatial/MIND`](https://huggingface.co/taylor-geospatial/MIND)). Every model runs in pure PyTorch with zero third-party wrapper dependencies (`rshf`, `geoclip`, `transformers`, or runtime `git clone`s are not required).

## Registered Presets

| Preset | Family | Temporal Input (Default) | `embed_dim` | Weight Source | Stripped Size | License |
|---|---|---|---:|---|---:|---|
| `sincos` | Analytic | Time-invariant | 4 | None | — | MIT |
| `xyz` | Analytic | Time-invariant | 3 | None | — | MIT |
| `nerf` | Analytic | Time-invariant | 96 | None | — | MIT |
| `spherical-harmonics` | Analytic | Time-invariant | 16 | None | — | MIT |
| `sh40` | Analytic | Time-invariant | 1681 | None | — | MIT |
| `rff3072` | Analytic | Time-invariant | 3072 | None | — | MIT |
| `mind` | Neural INR | Optional `year` (`2021`) | 64 | `taylor-geospatial/MIND` | 216.5 MiB | MIT |
| `mind-3072` | Neural INR | Optional `year` (`2021`) | 3072 | `taylor-geospatial/MIND` | 216.5 MiB | MIT |
| `mind-head` | Neural INR | Optional `year` (`2021`) | 64 | `taylor-geospatial/MIND` | 216.5 MiB | MIT |
| `satclip` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 4.85 MB | MIT |
| `satclip-vit16-l10` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 1.78 MB | MIT |
| `satclip-resnet18-l40` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 4.85 MB | MIT |
| `satclip-resnet18-l10` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 1.78 MB | MIT |
| `satclip-resnet50-l40` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 4.85 MB | MIT |
| `satclip-resnet50-l10` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 1.78 MB | MIT |
| `geoclip` | Neural INR | Time-invariant | 512 | `neuralftw-zoo` | 37.8 MB | MIT |
| `sinr` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 2.11 MB | MIT |
| `le-sinr` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 2.37 MB | MIT |
| `climplicit` | Neural INR | Optional `month` 1–12 (`[3,6,9,12]`) | 1024 / 256 | `neuralftw-zoo` | 16.3 MB | CC-BY-4.0 |
| `gair` | Neural INR | Time-invariant | 768 | `neuralftw-zoo` | 40.9 MB | Apache-2.0 |
| `taxabind` | Neural INR | Time-invariant | 512 | `neuralftw-zoo` | 37.8 MB | Apache-2.0 |
| `sled` | Neural INR | Time-invariant | 768 | `neuralftw-zoo` | 56.7 MB | Apache-2.0 |
| `sled-s2` | Neural INR | Time-invariant | 768 | `neuralftw-zoo` | 56.7 MB | Apache-2.0 |
| `tte` | Neural INR | Time-invariant | 512 | `neuralftw-zoo` | 13.7 MB | MIT |
| `terranova` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 200.8 MB | CC-BY-4.0 |
| `terranova-st` | Neural INR | Optional `year` 1900–2035 (`2020`) | 256 | `neuralftw-zoo` | 614.9 MB | CC-BY-4.0 |
| `csp-inat` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 0.79 MB | Unlicensed* |
| `csp-fmow` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 0.79 MB | Unlicensed* |
| `osmgraphclip` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 4.86 MB | Apache-2.0 |
| `osmgraphclip-ms-l10` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 1.78 MB | Apache-2.0 |
| `osmgraphclip-a-l40` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 4.86 MB | Apache-2.0 |
| `osmgraphclip-a-l10` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 1.78 MB | Apache-2.0 |
| `gtloc` | Neural INR | Time-invariant | 512 | `neuralftw-zoo` | 37.8 MB | CC-BY-NC-4.0 |
| `hydroloc` | Neural INR | Time-invariant | 512 (MRL) | `neuralftw-zoo` | 4.21 MB | Apache-2.0 |
| `geoclosp` | Neural INR | Time-invariant | 384 | `neuralftw-zoo` | 2.18 MB | CreativeML-OpenRAIL-M |
| `aef` | Embedding Product | Optional `year` 2017–2025 (`2021`) | 64 | Zarr S3 (`tge-labs/aef-mosaic`) | Streams | CC-BY-4.0 |
| `tessera` | Embedding Product | Optional `year` 2017–2025 (`2021`) | 128 | Zarr S3 (`tessera/v1.1-dclimate`) | Streams | CC-BY-4.0 |

!!! note "License & Attribution"
    Code in NeuralFTW is MIT-licensed. Bundled urban/rural city coordinates (`cities15000.parquet`) are derived from [GeoNames](https://www.geonames.org/) under CC-BY-4.0. Individual pretrained checkpoints carry their respective upstream licenses (including **CC-BY-4.0** for Climplicit, TerraNova, AlphaEarth, and TESSERA; **CC-BY-NC-4.0** non-commercial for GT-Loc; **CreativeML-OpenRAIL-M** for GeoCLOSP-RN; MIT for LE-SINR; and Apache-2.0 for HydroLoc, trained on [`isaaccorley/hydro`](https://huggingface.co/datasets/isaaccorley/hydro)). \*`csp-inat` and `csp-fmow` originate from the upstream CSP release (Mai et al., ICML 2023) without an explicit license file and are marked unlicensed pending author confirmation.
