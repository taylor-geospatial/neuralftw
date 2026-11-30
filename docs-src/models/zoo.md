# Model Zoo & I/O Contract

Stripped location-encoder checkpoints and dynamic-batch ONNX exports live in [`taylor-geospatial/neuralftw-zoo`](https://huggingface.co/taylor-geospatial/neuralftw-zoo).
MIND FP32 weights stay in [`taylor-geospatial/MIND`](https://huggingface.co/taylor-geospatial/MIND), and the Galileo and TerraMind foundation-model checkpoints load directly from their upstream Hugging Face repos.
Every preset runs in pure PyTorch with no external model wrappers (`rshf`, `geoclip`, `terratorch`, `transformers`, or runtime `git clone`s are not needed).

## Registered Presets (43)

| Preset | Family | Temporal Input (Default) | `embed_dim` | Weight Source | Size | License |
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
| `csp-inat` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 0.79 MB | Unlicensed\* |
| `csp-fmow` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 0.79 MB | Unlicensed\* |
| `osmgraphclip` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 4.86 MB | Apache-2.0 |
| `osmgraphclip-ms-l10` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 1.78 MB | Apache-2.0 |
| `osmgraphclip-a-l40` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 4.86 MB | Apache-2.0 |
| `osmgraphclip-a-l10` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 1.78 MB | Apache-2.0 |
| `gtloc` | Neural INR | Time-invariant | 512 | `neuralftw-zoo` | 37.8 MB | CC-BY-NC-4.0 |
| `hydroloc` | Neural INR | Time-invariant | 512 (MRL) | `neuralftw-zoo` | 4.21 MB | Apache-2.0 |
| `geoclosp` | Neural INR | Time-invariant | 384 | `neuralftw-zoo` | 2.18 MB | CreativeML-OpenRAIL-M |
| `nerf-earth` | Neural INR | Time-invariant | 1023 | `neuralftw-zoo` | 4.51 GB | MIT |
| `nerf-earth-smooth-global` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 5.83 MB | MIT |
| `nerf-earth-hashgrid-depth4` | Neural INR | Time-invariant | 256 | `neuralftw-zoo` | 6.88 MB | MIT |
| `galileo-tiny` | EO Foundation Model | Time-invariant | 192 | `nasaharvest/galileo` | 22.9 MB | Apache-2.0 |
| `galileo-tiny-dec` | EO Foundation Model | Fixed seasonal `[1,4,7,10]` | 768 | `nasaharvest/galileo` | 30.4 MB | Apache-2.0 |
| `terramind-base` | EO Foundation Model | Time-invariant | 768 | `ibm-esa-geospatial/TerraMind-1.0-base` | 1.52 GB | Apache-2.0 |
| `aef` | Embedding Product | Optional `year` 2017–2025 (`2021`) | 64 | Zarr S3 (`tge-labs/aef-mosaic`) | Streams | CC-BY-4.0 |
| `tessera` | Embedding Product | Optional `year` 2017–2025 (`2021`) | 128 | Zarr S3 (`tessera/v1.1-dclimate`) | Streams | CC-BY-4.0 |

!!! note "Licenses and Attribution"
    NeuralFTW code is MIT-licensed.
    Bundled city coordinates (`cities15000.parquet`) come from [GeoNames](https://www.geonames.org/) under CC-BY-4.0.
    Pretrained checkpoints keep their upstream licenses, including CC-BY-4.0 for Climplicit, TerraNova, AlphaEarth, and TESSERA, CC-BY-NC-4.0 (non-commercial) for GT-Loc, CreativeML-OpenRAIL-M for GeoCLOSP-RN, Apache-2.0 for HydroLoc (trained on [`isaaccorley/hydro`](https://huggingface.co/datasets/isaaccorley/hydro)), and MIT for NeRF-Earth (Caleb Robinson, [`calebrob6/nerf-earth`](https://huggingface.co/calebrob6/nerf-earth), trained on geotagged Wikipedia articles and Overture Maps / OSM-derived labels with no accompanying paper).
    \*`csp-inat` and `csp-fmow` come from the CSP release (Mai et al., ICML 2023), which carries no license file and is marked unlicensed pending author confirmation.
