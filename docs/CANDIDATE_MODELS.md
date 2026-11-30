# Candidate Location Encoders

We track geographic `(lon, lat)` encoders and coordinate INRs for future inclusion in NeuralFTW and `taylor-geospatial/neuralftw-zoo`, grouped by what currently blocks integration.

## 1. Missing Pretrained Checkpoints

These repositories publish code for standalone `(lon, lat)` encoders or coordinate INRs, but have not released pretrained global location-encoder weights (or have only released non-location components).

| Model | Paper / Venue | GitHub Repository | Architecture & I/O | License | Blocker |
|---|---|---|---|---|---|
| **LoCA** *(High priority)* | Koromilas et al., Oct 2026 ([arXiv:2610.32894](https://arxiv.org/abs/2610.32894)) | [eleannavali/LoCA](https://github.com/eleannavali/LoCA) | Two-stage S1 + S2 + metadata contrastive alignment avoiding rank collapse; `(lat, lon) -> emb`. | MIT | README lists code and weights as coming soon. Request checkpoint release on HF or GitHub Releases. |
| **Sat2Cap** | Dhakal et al., **CVPRW EarthVision 2024** ([arXiv:2307.15904](https://arxiv.org/abs/2307.15904)) | [mvrl/Sat2Cap](https://github.com/mvrl/Sat2Cap) | `SphericalNet` (`L=30` SH + SIREN `location_encoder` + `TimeNet` -> 512-d). | Apache-2.0 | HF repos (`MVRL/Sat2Cap`, `EOS-ITC/Sat2Cap`) host only the image encoder (`CLIPVisionModelWithProjection`); `sat2cap.ckpt` is missing. |
| **FS-SINR** *(Feedforward Few-shot SRE)* | Lange et al., **ICML 2025** ([arXiv:2502.14977](https://arxiv.org/abs/2502.14977)) | [Chris-lange/fs-sinr](https://github.com/Chris-lange/fs-sinr) | SINR coordinate encoder paired with a feedforward few-shot species distribution encoder. | None specified | Code-only; no pretrained checkpoints linked. Needs weights and an OSI license file. |
| **SatCLE** *(Nature Makes No Leaps)* | **WWW / TheWebConf 2025** | [CityMind-Lab/SatCLE](https://github.com/CityMind-Lab/SatCLE) | SatCLIP-style encoder with stochastic perturbation expansion, graph fusion, and causal refinement on S2; `(lon, lat) -> emb`. | None specified | Code-only; no checkpoints or releases. Needs weights and a license file. |
| **SlepianPosEnc** | Rao et al., **ICML 2026** ([arXiv:2602.00392](https://arxiv.org/abs/2602.00392)) | [arjunarao619/SlepianPosEnc](https://github.com/arjunarao619/SlepianPosEnc) | Regional spherical Slepian basis (`L=40–120`) + global SH (`L=10`) hybrid with SIREN/MLP. | None specified | Code-only with ROI-specific bases and no global checkpoint. Needs precomputed bases or checkpoints and a license file. |
| **Herglotz-NET (HNET)** | Hanon et al., 2025 ([arXiv:2502.13777](https://arxiv.org/abs/2502.13777)) | [TheoHanon/Spherical-Implicit-Neural-Representation](https://github.com/TheoHanon/Spherical-Implicit-Neural-Representation) | Complex Herglotz-map harmonic PE + spherical INR (`pip install spherical-inr`). | Check repo | Code-only (untrained architecture). Candidate for an analytic baseline or future checkpoint. |
| **CaLLiPer / CaLLiPer+** & **Into the Unknown** | Wang/Liu et al., **CEUS 2025** ([arXiv:2506.02744](https://arxiv.org/abs/2506.02744)) & **SIGSPATIAL 2025** ([arXiv:2506.14070](https://arxiv.org/abs/2506.14070)) | [xlwang233/CaLLiPer](https://github.com/xlwang233/CaLLiPer), [xlwang233/Into-the-Unknown](https://github.com/xlwang233/Into-the-Unknown) | Contrastive coordinate + POI text encoders trained per city (London OS POI, FSQ-NYC). | None specified | Code-only, city-specific training, no license file. |
| **Space2Vec / Sphere2Vec / TorchSpatial** | Mai et al., **ICLR 2020**, **ISPRS 2023**, **NeurIPS 2024** ([arXiv:2406.15658](https://arxiv.org/abs/2406.15658)) | [seai-lab/TorchSpatial](https://github.com/seai-lab/TorchSpatial), [gengchenmai/space2vec](https://github.com/gengchenmai/space2vec), [gengchenmai/sphere2vec](https://github.com/gengchenmai/sphere2vec) | Analytic multi-scale grid, DFS, and spherical positional encodings + task MLPs. | MIT (`TorchSpatial`), Apache-2.0 (`space2vec`), None (`sphere2vec`) | Analytic PE families only; no standalone global checkpoints. Candidate for analytic `Sphere2Vec` baselines in `neuralftw.models.encoders`. |

## 2. Paper-Only Releases

These papers describe global or spatio-temporal `(lon, lat[, t])` encoders with no public code or weights yet.

| Model | Authors & Venue | Paper | Architecture & I/O | Status |
|---|---|---|---|---|
| **TIGeR** | Shatwell et al., **CVPR 2026** | [arXiv:2603.24749](https://arxiv.org/abs/2603.24749) | Joint image, spherical location, and toroidal time encoder (follow-up to GT-Loc). | Project page only (`dshatwell23/tiger.github.io`); code and weights unreleased. |
| **Chronosphere** | Cher, Xing, Li, Wei, Corley & Jacobs, Sep 2026 | [arXiv:2609.21872](https://arxiv.org/abs/2609.21872) | Spatio-temporal neural field on $S^2 \times S^1$ with adaptive space-time tessellation of local climate experts and a shared basis bank; `(lon, lat, t) -> emb`. | Paper-only; `mvrl/chronosphere` returns 404. |
| **Planetary Feature Fields (PFF)** | Rao, Loeschcke, Shelhamer et al., Sep 2026 | [arXiv:2609.37784](https://arxiv.org/abs/2609.37784) | Factored explicit feature volume with per-product implicit decoders for continuous multi-product EO data. | Paper-only; no public code or weights. |
| **RevGeoRQ** *(Admin Boundary-Aware LocEnc)* | Oct 2026 | [arXiv:2610.24306](https://arxiv.org/abs/2610.24306) | Self-supervised encoder trained on reverse-geocoded administrative hierarchies and place names; `(lon, lat) -> emb`. | Code and weights announced as coming soon. |
| **MELT / SALT** *(Location Tying)* | **IEEE CASE 2026** | [arXiv:2606.20167](https://arxiv.org/abs/2606.20167) | Multimodal contrastive encoders aligning `(lon, lat)` with unpaired geospatial modalities. | Paper-only; no public weights repo. |
| **TrajGANR** | May 2026 | [arXiv:2605.06990](https://arxiv.org/abs/2605.06990) | Trajectory-centric urban multimodal geospatial neural representation. | Paper-only; no public code or weights. |

## 3. Deferred Encoders (Regional, Legacy, or Gated)

These models have available checkpoints, but are deferred from NeuralFTW's global pure-PyTorch zoo because of regional extent, legacy frameworks, per-tile scoping, or proprietary licensing.

| Model | Paper / Venue | Source & License | Architecture & I/O | Reason Deferred |
|---|---|---|---|---|
| **MoRA (`DistilledMoRA`)** | Wen et al., **ICLR 2026** ([arXiv:2506.01297](https://arxiv.org/abs/2506.01297)) | [ylzhouchris/MoRA](https://github.com/ylzhouchris/MoRA) (`distilled_MoRA.pth`, 29.2 MB; MIT) | Spherical harmonics (`L=32`, 1024-d) + 8-layer 512-d ReLU MLP distilled from mobility/POI/satellite/demographics; `(lon, lat) -> 128-d`. | Regional only (`ChinaFullSet`). |
| **CartoVec** | Gursoy, Oct 2026 ([arXiv:2610.17190](https://arxiv.org/abs/2610.17190)) | HF [`gursoyfurkan/CartoVec`](https://huggingface.co/gursoyfurkan/CartoVec) (CC-BY-NC-4.0) | Coordinate encoder trained on Overture Maps (land cover, transport, places); `[lat, lon] -> 64-d` L2-normalized. | Regional only (US Northeast: 11 states + DC), TensorFlow SavedModel, non-commercial license. |
| **GPS2Vec / GPS2Vec+** | Yin et al., **SIGSPATIAL 2019** & **ACM MM 2021** | [yifangyin/GPS2Vec](https://github.com/yifangyin/GPS2Vec) (Dropbox zips; no license) | Per-UTM-zone Keras MLPs trained on 1M Flickr tags and YLI-GEO visual features; `(lat, lon) -> 2000-d`. | Legacy Keras 2.2.5 H5 weights per UTM zone and no explicit license. |
| **LIANet / LIANet-MR** | Madadikhaljan et al., **CVPRW EarthVision 2026** ([arXiv:2604.07092](https://arxiv.org/abs/2604.07092)) | [mojganmadadi/LIANet](https://github.com/mojganmadadi/LIANet), HF [`MojganMadadikhaljan/LIANet`](https://huggingface.co/MojganMadadikhaljan/LIANet) (MIT) | Multi-resolution spatiotemporal hash tables + shared CNN decoder over Sentinel-2; `(x, y, t)` per tile -> dense EO features. | Per-tile regional scope (BurnScars / PASTIS tiles) rather than a single global encoder. |
| **Esri Global Location Encoder (S2)** | Esri / ArcGIS Living Atlas (2025) | ArcGIS Living Atlas `.dlpk` (Proprietary) | SatCLIP architecture retrained on global 2024 Sentinel-2 L2A (all bands except B10); `(lon, lat) -> emb`. | Proprietary and gated behind ArcGIS Pro organizational credentials; cannot be redistributed. |
