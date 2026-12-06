# INR Representation Metrics

Downstream CoordBench scores measure how well a geographic location encoder $f: S^2 \to \mathbb{R}^D$ supports a specific probe on a specific dataset, but accuracy alone hides *how* the encoder represents the Earth.
Two encoders with nearly identical $R^2$ can behave very differently across continents versus oceans, across the antimeridian ($\pm 180^\circ$) or poles, under automatic differentiation, or after INT8/INT4 ONNX quantization.

NeuralFTW's `neuralftw.analysis` package pairs three existing spatial-diagnostic pillars with nine representation-geometry, spectral, codec, alignment, and multiscale metric families adapted from Implicit Neural Representation (INR), NeRF, 3D Gaussian Splatting (3DGS), and representation-learning research:

| Module | Diagnostic Pillar | Primary Question Answered |
|---|---|---|
| [`variogram.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/variogram.py) *(existing)* | [Implicit Spatial Resolution](implicit-resolution.md) | At what isotropic geodesic lag (`half_sill_km`) do embeddings decorrelate? |
| [`intrinsic_dim.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/intrinsic_dim.py) *(existing)* | [Intrinsic Dimension & PR](implicit-resolution.md#intrinsic-dimension-and-participation-ratio-100-km-grid) | How many linear (`PR`) and local nonlinear (`TwoNN`, `MLE`, `TLE`, `FisherS`) dimensions do embeddings span? |
| [`profile.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/profile.py) *(existing)* | [Compute Profiling](../getting-started/cli.md#throughput-flops-macs-and-memory-profiling) | How fast and memory-intensive is inference across PyTorch and ONNX backends? |
| [`geometry.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/geometry.py) *(families 1, 3, 4)* | Pullback Geometry, Spherical Topology & Smoothness | How strongly and anisotropically does $f$ stretch land vs. ocean, are there seam/polar defects, and are its gradients smooth and faithful? |
| [`spectral.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/spectral.py) *(families 2, 5, 6)* | Spherical Harmonics, Eigenspectrum Rank & Locality | What spherical-harmonic frequencies carry energy, is the eigenspectrum or weight rank collapsing, and do distant places collide? |
| [`codec.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/codec.py) *(family 7)* | Rate-Resolution, Quantization Drift & Spline Density | How many bits on disk buy each resolved spatial unit, does quantization preserve geometry, and how densely does $f$ fold space? |
| [`alignment.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/alignment.py) *(family 8)* | Cross-Model Alignment & Directional Information Imbalance | Do heterogeneous models converge to a shared terrestrial representation, and does model $A$ strictly subsume model $B$ (or coordinates)? |
| [`multiscale.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/multiscale.py) *(family 9)* | Multi-Scale Local Dimensionality & Pointwise LID | How many local dimensions live inside 10 vs. 100 vs. 1,000 km disks, how does intrinsic dimension split across land vs. ocean, and are there discrete tokenization plateaus? |

## Quick-Reference Summary

| Family | Key Metric(s) | Plain-English Intuition | Ideal Direction / Range | Access Mode | Key Paper(s) |
|---|---|---|---|---|---|
| **1. Pullback Metric** | `local_lipschitz_median`, `anisotropy_median`, `area_distortion_median`, `dirichlet_energy`, `spatial_adaptivity_index` | How hard and unevenly the rubber map sheet stretches locally, and whether land gets finer stretch than ocean. | Task-dependent `local_lipschitz`; `anisotropy` near `1.0`; `spatial_adaptivity_index > 1.0` for land-focused encoders. | Black-box (`FD`) / PyTorch (`autograd`) | Hyung et al. (2024); Spectral-GS (2025); NeuRBF (2023); FLAIR (2026); NeST-Splatting (2025); McGinnis et al. (ICLR 2026) |
| **2. SH Spectrum** | `l_90`, `l_95`, `l_99`, `nyquist_km_95`, `spectral_decay_slope`, `spectral_entropy`, `captured_energy_fraction` | Bass-vs-treble equalizer on the globe: where 95% of spatial energy ends, how much energy fits below $\ell_{\max}$, and how smoothly detail rolls off. | Higher `l_95` (smaller `nyquist_km_95`) for fine tasks; moderate positive decay slope; higher non-DC `spectral_entropy` = multi-scale coverage. | Black-box | BACON (2022); WIRE (2023); FINER (2024); Shi et al. (2024); Rußwurm et al. (2024); Spectral-GS (2025) |
| **3. Spherical Topology** | `seam_jump_ratio`, `polar_magnification_ratio`, `polar_anisotropy_ratio`, `ew_ns_ratio` | Whether the globe wallpaper tears at $\pm 180^\circ$ or pinches east-west near the poles. | All four ratios near `1.0` (seam/pole invariant and directionally isotropic). | Black-box | Rußwurm et al. (2024) |
| **4. Smoothness & Derivatives** | `ad_fd_discrepancy` (`mean_discrepancy`), `local_roughness_ratio`, `laplacian_norm_median`, `curvature_to_gradient_ratio` | Smooth silk vs. crumpled foil: whether autodiff slopes match macroscopic slopes and whether sub-grid ripples alias. | `ad_fd_discrepancy` near `0.0`; low `local_roughness_ratio` and controlled `curvature_to_gradient_ratio`. | PyTorch (`ad_fd`) / Black-box (`roughness`) | Chetan et al. (2025); Zip-NeRF (2023); Mip-Splatting (2024); Analytic-Splatting (2024) |
| **5. Spectrum Rank & Uniformity** | `alpha_req`, `effective_rank`, `mean_stable_rank` (`weight_stable_rank`), `hyperspherical_uniformity` | How many crayons out of $D$ are actively used, whether linear MLP weights collapse in rank, and how evenly points tile the hypersphere. | `alpha_req` near `1.0–2.0`; higher `effective_rank` & `mean_stable_rank`; more negative `hyperspherical_uniformity`. | Black-box / PyTorch (`weight_stable_rank`) | Agrawal et al. (2022); RankMe (2023); Hyung et al. (2024); McGinnis et al. (ICML 2026); Wang & Isola (2020) |
| **6. Spatial Locality** | `far_field_sidelobe_p99`, `far_field_sidelobe_max`, `geo_knn_recall`, `knn_geo_purity`, `far_neighbor_rate`, `distance_spearman_local`, `local_to_global_kernel_ratio` | Clean local spotlight vs. hall-of-mirrors doppelgänger coordinates caused by periodic aliasing or hash collisions. | Low `far_field_sidelobe_p99` & `far_neighbor_rate`; high `geo_knn_recall`, `distance_spearman_local`, and `local_to_global_kernel_ratio`. | Black-box | Instant-NGP (2022); NeuRBF (2023); FLAIR (2026); MLP-Splatting (2026) |
| **7. Codec & Splines** | `linear_cka`, `cosine_p05`, `knn_overlap_at_k`, `bits_per_harmonic_dof`, `bits_per_resolved_cell`, `relu_transitions_per_1000km`, `relu_step_saturation`, `turning_points_per_1000km` | Storage efficiency (bits per resolved feature), geometric fidelity after quantization, and origami crease density along transects. | `linear_cka`, `cosine_p05`, `knn_overlap_at_k` near `1.0`; lower bits per DoF/cell; higher `score_per_mib`; task-appropriate spline density. | Black-box / PyTorch (`relu_transitions`) | Kim & Fridovich-Keil (2025); MoRIC (2025); TINC (2023); SplineCam (2023); Kornblith et al. (2019) |
| **8. Alignment & Info Imbalance** | `mutual_knn_alignment`, `linear_cka`, `information_imbalance`, `imbalance_emb_to_geo`, `imbalance_geo_to_emb`, `imbalance_asymmetry` | Comparing two atlases of the same planet: whether they agree on neighborhoods (Platonic convergence) and whether one map can reconstruct the other asymmetrically. | High `mutual_knn`/`linear_cka` = convergent space; low `Delta(A->B)` = $A$ predicts $B$; positive geo asymmetry = smooth semantic aliasing; negative = rough yet injective. | Black-box | Huh et al. (ICML 2024); Glielmo et al. (PNAS Nexus 2022); Kornblith et al. (ICML 2019) |
| **9. Multi-Scale & Pointwise LID** | `lid_land_ocean_ratio`, `lid_p90_p10_ratio`, `within_variance_fraction`, `local_effective_rank_median`, `local_effective_rank_land_ocean_ratio`, `constant_disk_fraction` | Zooming in with 10, 100, and 1,000 km magnifying glasses: parameter-free variance growth, local manifold dimensionality, land-vs-ocean LID split, and discrete grid plateaus. | Smoothly growing `within_variance_fraction`; `~2.0` local rank on smooth spheres at 10 km; `constant_disk_fraction = 0` for continuous INRs; `lid_land_ocean_ratio > 1` = land capacity allocation. | Black-box | Levina & Bickel (NeurIPS 2004); Roy & Vetterli (EUSIPCO 2007) |

---

## 1. Pullback Riemannian Metric, Anisotropy, and Spatial Adaptivity

Implemented in [`src/neuralftw/analysis/geometry.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/geometry.py): `tangent_jacobian_fd`, `tangent_jacobian_autograd`, `pullback_metric_stats`, and `analyze_geometry`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Imagine printing the globe on a flexible rubber map sheet and stretching it into the encoder's high-dimensional embedding space. At any coordinate on Earth, the pullback metric tells you four things about that rubber sheet: how hard it is stretched along its steepest direction (*local Lipschitz sensitivity*, or local zoom level), whether it stretches evenly like a circle or pulls into a skinny needle in one direction (*anisotropy*), how much a small patch of ground expands in feature area (*area distortion*), and whether the encoder spends more of its stretching budget on complex continents than on featureless open ocean (*Spatial Adaptivity Index*).

    **Why it is useful to look at.** Global half-sill distance (`variogram.py`) averages sensitivity across the entire planet into one scalar. Two encoders can post the exact same half-sill distance and similar CoordBench scores while hiding very different pathologies: one might waste half its capacity oscillating over the Pacific Ocean (`spatial_adaptivity_index ≈ 1`), while another might collapse locally into 1D needle-like directions (`anisotropy >> 1`, the exact degeneracy studied in 3D Gaussian Splatting by Hyung et al., 2024 and Spectral-GS, 2025) or exhibit sharp Lipschitz spikes (`local_lipschitz_p95 / median >> 1`) that destabilize spatial extrapolation and inverse optimization (McGinnis et al., ICLR 2026).

### Mathematical Definition

At each coordinate $x = (\lambda, \phi) \in S^2$ (longitude $\lambda$, latitude $\phi$ in degrees, Earth radius $R = 6{,}371\text{ km}$), let $(\hat{e}_E, \hat{e}_N)$ denote the orthonormal local tangent frame pointing due East ($90^\circ$ bearing) and due North ($0^\circ$ bearing).
The tangent Jacobian $J(x) = [\partial_E f(x),\, \partial_N f(x)] \in \mathbb{R}^{D \times 2}$ measures embedding change per kilometer:

- **Black-box geodesic finite differences (`tangent_jacobian_fd`).** Displaces $x$ by $\pm \epsilon$ km along exact spherical geodesics in a pole-safe 3D unit-sphere tangent frame:

  $$\partial_E f(x) \approx \frac{f\big(\exp_x(+\epsilon \hat{e}_E)\big) - f\big(\exp_x(-\epsilon \hat{e}_E)\big)}{2\epsilon}, \qquad \partial_N f(x) \approx \frac{f\big(\exp_x(+\epsilon \hat{e}_N)\big) - f\big(\exp_x(-\epsilon \hat{e}_N)\big)}{2\epsilon}.$$

- **Exact PyTorch autograd (`tangent_jacobian_autograd`).** Differentiates $f$ with respect to $(\lambda, \phi)$ in degrees (temporarily switching to `eval()` mode and exiting `torch.inference_mode()` for determinism and BatchNorm/Dropout safety) and converts to per-kilometer tangent derivatives with the spherical metric factors (clamping $\cos\phi$ away from zero near the exact poles for numerical stability across CPU, MPS, and CUDA):

  $$\partial_E f(x) = \frac{180}{\pi R \cos\phi}\,\frac{\partial f}{\partial \lambda}, \qquad \partial_N f(x) = \frac{180}{\pi R}\,\frac{\partial f}{\partial \phi}.$$

The **pullback Riemannian metric tensor** induced on $S^2$ by $f$ is the $2 \times 2$ positive semidefinite matrix

$$G(x) = J(x)^\top J(x) \in \mathbb{R}^{2 \times 2}.$$

Let $\sigma_1(x) \ge \sigma_2(x) \ge 0$ be the singular values of $J(x)$ (equivalently, $\sigma_1(x)^2, \sigma_2(x)^2$ are the eigenvalues of $G(x)$). From $J(x)$, `pullback_metric_stats` computes:

- **Local Lipschitz sensitivity:** $L(x) = \|J(x)\|_2 = \sigma_1(x)$, summarized by `local_lipschitz_median`, `local_lipschitz_p95`, and `local_lipschitz_max`.
- **Local anisotropy (condition number):** scale-invariant $\kappa(x) = \sigma_1(x) / \sigma_2(x) \ge 1$ when $\sigma_2(x) > 10^{-12}\sigma_1(x)$, returning `inf` on rank-1 points and ignoring flat $\sigma_1(x) = 0$ points, summarized by `anisotropy_median` and `anisotropy_p95`. Values near `1.0` indicate conformal, disk-like local geometry; large values indicate stretched, needle-like local collapse (Hyung et al., 2024; Spectral-GS, 2025).
- **Area distortion factor:** $A(x) = \sqrt{\det G(x)} = \sigma_1(x)\,\sigma_2(x)$, summarized by `area_distortion_median`.
- **Dirichlet energy:** global smoothness roughness budget

  $$\mathcal{E}_D = \frac{1}{N} \sum_{i=1}^{N} \|J(x_i)\|_F^2 = \frac{1}{N} \sum_{i=1}^{N} \big(\sigma_1(x_i)^2 + \sigma_2(x_i)^2\big).$$

- **Spatial Adaptivity Index (SAI):** when a boolean `land_mask` containing both land and ocean points is supplied, measures whether representational capacity concentrates over land rather than uniformly over water (motivated by adaptive allocation in NeuRBF, FLAIR, and Neural Shell Texture Splatting):

  $$\text{SAI} = \frac{\operatorname{median}_{x \in \text{land}} \sigma_1(x)}{\operatorname{median}_{x \in \text{ocean}} \sigma_1(x)}.$$

### Example

```python
from neuralftw.analysis import (
    analyze_geometry,
    pullback_metric_stats,
    sample_sphere_points,
    tangent_jacobian_fd,
)
from neuralftw.models import get_model

encoder = get_model('satclip', device='cpu')
lon, lat = sample_sphere_points(n=256, seed=0)

jac = tangent_jacobian_fd(encoder, lon, lat, eps_km=10.0)
stats = pullback_metric_stats(jac)
print(
    f'Lipschitz={stats["local_lipschitz_median"]:.4f}/km, '
    f'anisotropy={stats["anisotropy_median"]:.2f}, '
    f'dirichlet={stats["dirichlet_energy"]:.4f}'
)

# Full geometry summary (includes land/ocean SAI, seams, poles, and roughness)
summary = analyze_geometry(encoder, n_points=256, eps_km=10.0, land_mask=True, seed=0)
print(f'SAI (land/ocean)={summary["spatial_adaptivity_index"]:.2f}')
```

---

## 2. Spherical Harmonic Power Spectrum, Effective Bandwidth, and Spectral Entropy

Implemented in [`src/neuralftw/analysis/spectral.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/spectral.py): `spherical_harmonic_power_spectrum`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Think of the graphic equalizer bars on a stereo, except wrapped around the whole Earth. Low spherical-harmonic degrees ($\ell = 1, 2, 3$) are the "bass" notes: smooth continental waves like north-south climate zones and broad hemisphere patterns. High degrees ($\ell = 20, 30, \dots$) are the "treble" notes: crisp coastlines, mountain chains, and city-scale ripples. The power spectrum $C_\ell$ plots how loud each frequency band is; $\ell_{95}$ marks the cutoff where 95% of the encoder's spatial energy ends; the spectral decay slope measures how steeply treble fades out; and spectral entropy asks whether energy spreads richly across many spatial scales or piles into just one narrow band.

    **Why it is useful to look at.** Two models can share almost the same variogram half-sill distance while having completely different frequency profiles: one may smoothly distribute power from $\ell = 1$ to $\ell = 40$, while another may combine a giant $\ell = 1$ continental wave with jagged high-frequency noise or hit a hard brick wall at $\ell = 10$ (such as `L=10` spherical-harmonic checkpoints). Evaluating frequency content directly on $S^2$ (rather than via a flat 2D FFT on `(lon, lat)` pixels, which distorts area near the poles and invents fake edge discontinuities at $\pm 180^\circ$) reveals spectral bias, effective band limits, and multiscale capacity directly (BACON, 2022; WIRE, 2023; FINER, 2024; Shi et al., 2024; Rußwurm et al., 2024).

### Mathematical Definition

Each embedding channel $f_d(\theta, \varphi)$ (colatitude $\theta = \frac{\pi}{2} - \phi \in [0, \pi]$, azimuth $\varphi \in [0, 2\pi)$) expands in orthonormal spherical harmonics $Y_\ell^m$:

$$f_d(\theta, \varphi) = \sum_{\ell=0}^{\ell_{\max}} \sum_{m=-\ell}^{\ell} a_{\ell m}^{(d)}\, Y_\ell^m(\theta, \varphi), \qquad a_{\ell m}^{(d)} = \int_{S^2} f_d(\theta, \varphi)\,\overline{Y_\ell^m(\theta, \varphi)}\,\mathrm{d}\Omega.$$

`spherical_harmonic_power_spectrum` evaluates $a_{\ell m}^{(d)}$ numerically without planar-grid distortion using exact Gauss–Legendre quadrature in $\mu = \cos\theta = \sin(\text{lat})$ with $\text{oversample} \cdot \ell_{\max} + 1$ latitude nodes and uniform-longitude FFT across $2 \cdot \text{oversample} \cdot \ell_{\max} + 2$ longitudes (setting `oversample >= 2` suppresses high-frequency aliasing above $\ell_{\max}$).
Summing across orders $m$ and channels $d$ yields the **rotation-invariant angular power spectrum**:

$$C_\ell = \frac{1}{2\ell + 1} \sum_{m=-\ell}^{\ell} \sum_{d=1}^{D} \left|a_{\ell m}^{(d)}\right|^2, \qquad \ell = 0, 1, \dots, \ell_{\max}.$$

From $\{C_\ell\}$ and the Parseval degree energy $E_\ell = (2\ell + 1) C_\ell = \sum_{m=-\ell}^{\ell} \sum_{d=1}^{D} \left|a_{\ell m}^{(d)}\right|^2$, the function derives (all over non-DC degrees $\ell \ge 1$ for translation invariance):

- **Effective spherical bandwidth (`l_90`, `l_95`, `l_99`):** smallest non-DC degree $L \ge 1$ capturing fraction $q \in \{0.90, 0.95, 0.99\}$ of total non-DC Parseval degree energy (returning `0` if in-band non-DC energy is zero):

  $$\ell_q = \min\left\{L \ge 1 : \frac{\sum_{\ell=1}^{L} E_\ell}{\sum_{\ell=1}^{\ell_{\max}} E_\ell} \ge q\right\}.$$

- **Effective Nyquist resolution (`nyquist_km_95`):** half-wavelength Nyquist spatial resolution on Earth corresponding to $\ell_{95}$ (`NaN` if $\ell_{95} = 0$):

  $$h_{\text{Nyquist}, 95} = \frac{\pi R}{\ell_{95}}.$$

- **Spectral decay slope (`spectral_decay_slope`):** power-law decay exponent $\beta$ estimated by ordinary least squares on $\ln C_\ell \approx c - \beta \ln \ell$ across non-DC bins exceeding the `float32`-safe relative power floor $10^{-8} \max_{\ell \ge 1} C_\ell$. Larger $\beta$ indicates stronger low-frequency bias; smaller $\beta$ indicates flatter, higher-frequency spectra.
- **Normalized spectral entropy (`spectral_entropy`):** Shannon entropy of the normalized non-DC angular power distribution $p_\ell = C_\ell / \sum_{k=1}^{\ell_{\max}} C_k$ scaled to $[0, 1]$ (paralleling covariance spectral entropy in Spectral-GS, 2025; `0.0` when $\ell_{\max} = 1$, `NaN` when non-DC energy is zero):

  $$H_{\text{spec}} = -\frac{1}{\ln \ell_{\max}} \sum_{\ell=1}^{\ell_{\max}} p_\ell \ln p_\ell \in [0, 1].$$

- **Captured energy fraction (`captured_energy_fraction`):** fraction $\sum_{\ell=1}^{\ell_{\max}} E_\ell / \big(\int_{S^2}\|f\|^2\,\mathrm{d}\Omega - E_0\big) \in [0, 1]$ of total non-DC quadrature energy resolved within $\ell \le \ell_{\max}$, flagging high-frequency truncation when `< 1.0`.

Setting `normalize=True` L2-normalizes embeddings before projection so $C_\ell$ measures directional structure independent of embedding magnitude.

### Example

```python
from neuralftw.analysis import spherical_harmonic_power_spectrum
from neuralftw.models import get_model

encoder = get_model('satclip', device='cpu')
spec = spherical_harmonic_power_spectrum(encoder, lmax=32)
print(
    f'l_90={spec["l_90"]}, l_95={spec["l_95"]}, l_99={spec["l_99"]}, '
    f'nyquist_95={spec["nyquist_km_95"]:.1f} km, '
    f'slope={spec["spectral_decay_slope"]:.2f}, '
    f'entropy={spec["spectral_entropy"]:.3f}'
)
```

---

## 3. Spherical Topology, Antimeridian Seam Discontinuity, and Polar Pinching

Implemented in [`src/neuralftw/analysis/geometry.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/geometry.py): `antimeridian_seam_discontinuity`, `polar_pinching_ratio`, and `directional_isotropy_ratio`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Imagine wrapping a flat rectangular sheet of wallpaper around a beach ball. Unless the artwork was crafted for a sphere, two seams give it away: where the left and right edges meet at the International Date Line ($\pm 180^\circ$ longitude), the pattern abruptly breaks instead of joining seamlessly (*antimeridian seam discontinuity*), and as the paper bunches toward the North and South Poles, lines squeeze tightly east-west while remaining loose north-south (*polar pinching* and *directional anisotropy*).

    **Why it is useful to look at.** Most downstream geospatial datasets (urban surveys, agriculture, temperate climate stations, citizen-science species checklists) cluster in mid-latitude land regions and rarely straddle $\pm 180^\circ$ (Fiji, Chukotka, Pacific islands) or high-Arctic/Antarctic latitudes ($|\text{lat}| > 75^\circ$). Encoders built on raw planar $(\text{lon}, \text{lat})$ inputs or naive non-periodic Fourier features can score competitively on CoordBench while harboring massive discontinuities across the antimeridian or $5\text{–}20\times$ east-west gradient blow-up near the poles. Spherical-harmonic and 3D unit-vector $(x, y, z)$ encoders (Rußwurm et al., 2024) satisfy spherical topology natively (`seam_jump_ratio ≈ 1`, `polar_magnification_ratio ≈ 1`, `ew_ns_ratio ≈ 1`).

### Mathematical Definition

- **Antimeridian seam discontinuity (`antimeridian_seam_discontinuity`).** Across `n_lats` latitudes $\phi_i \in [-\phi_{\max}, +\phi_{\max}]$, compare embeddings just west and east of the $\pm 180^\circ$ meridian:

  $$\Delta_{\text{seam}}(\phi_i) = \left\|f(180^\circ - \varepsilon,\, \phi_i) - f(-180^\circ + \varepsilon,\, \phi_i)\right\|_2.$$

  Because the geodesic separation between $(180^\circ - \varepsilon, \phi_i)$ and $(-180^\circ + \varepsilon, \phi_i)$ shrinks with latitude as $d_i = 2 R \arcsin(\cos\phi_i \sin\varepsilon)$, the estimator compares against immediately adjacent same-separation interior pairs on both sides of the antimeridian ($(180^\circ - 3\varepsilon, 180^\circ - \varepsilon)$ and $(-180^\circ + \varepsilon, -180^\circ + 3\varepsilon)$) at the exact same latitudes—avoiding land-vs-ocean gradient confounding—and reports `seam_l2_median`, `baseline_l2_median`, and their ratio:

  $$R_{\text{seam}} = \frac{\operatorname{median}_i \Delta_{\text{seam}}(\phi_i)}{\operatorname{median}_i \Delta_{\text{base}}(\phi_i)}.$$

  A continuous spherical map yields $R_{\text{seam}} \approx 1.0$; a planar wrap discontinuity produces $R_{\text{seam}} \gg 1.0$.

- **Polar pinching (`polar_pinching_ratio`).** Evaluates geodesic tangent Jacobians at `n_points` sampled in the polar caps ($|\phi| \ge \phi_{\text{polar}}$, default $75^\circ$) and in the equatorial belt ($|\phi| \le \phi_{\text{eq}}$, default $30^\circ$), returning `polar_lipschitz_median`, `equator_lipschitz_median`, `polar_anisotropy_median`, `equator_anisotropy_median`, and two ratios:

  $$R_{\text{polar-mag}} = \frac{\operatorname{median}_{x \in \text{polar}} \sigma_1(x)}{\operatorname{median}_{x \in \text{eq}} \sigma_1(x)}, \qquad R_{\text{polar-aniso}} = \frac{\operatorname{median}_{x \in \text{polar}} \kappa(x)}{\operatorname{median}_{x \in \text{eq}} \kappa(x)}.$$

  Planar degree-space encoders inflate $\partial_E f$ by $1 / \cos\phi$ near the poles, pushing both $R_{\text{polar-mag}}$ and $R_{\text{polar-aniso}}$ far above `1.0`.

- **Directional isotropy (`directional_isotropy_ratio`).** From a tangent Jacobian array `(N, D, 2)`, compares median East versus North gradient magnitudes (`east_norm_median`, `north_norm_median`, and `ew_ns_ratio`):

  $$R_{\text{EW/NS}} = \frac{\operatorname{median}_x \|\partial_E f(x)\|_2}{\operatorname{median}_x \|\partial_N f(x)\|_2}.$$

  An isotropic global representation yields $R_{\text{EW/NS}} \approx 1.0$; a persistent departure from `1.0` exposes longitudinal-vs-latitudinal bias (such as unscaled degree encodings or latitude-dominated climate overfitting).

### Example

```python
from neuralftw.analysis import (
    antimeridian_seam_discontinuity,
    directional_isotropy_ratio,
    polar_pinching_ratio,
    sample_sphere_points,
    tangent_jacobian_fd,
)
from neuralftw.models import get_model

encoder = get_model('satclip', device='cpu')
seam = antimeridian_seam_discontinuity(encoder, eps_deg=0.05, n_lats=64, seed=0)
polar = polar_pinching_ratio(encoder, eps_km=10.0, n_points=128, seed=0)

lon, lat = sample_sphere_points(n=256, seed=0)
iso = directional_isotropy_ratio(tangent_jacobian_fd(encoder, lon, lat, eps_km=10.0))

print(
    f'seam_jump={seam["seam_jump_ratio"]:.2f}x, '
    f'polar_mag={polar["polar_magnification_ratio"]:.2f}x, '
    f'polar_aniso={polar["polar_anisotropy_ratio"]:.2f}x, '
    f'EW/NS={iso["ew_ns_ratio"]:.2f}'
)
```

---

## 4. Higher-Order Smoothness, Derivative Fidelity, and Micro-Scale Aliasing

Implemented in [`src/neuralftw/analysis/geometry.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/geometry.py): `ad_fd_jacobian_discrepancy` and `multiscale_roughness`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Compare a draped sheet of smooth silk against a slightly crumpled sheet of aluminum foil shaped into the same hills and valleys. From across the room, point heights on the silk and the foil look nearly identical. Put a tiny marble on the surface to measure its local slope (exact automatic differentiation, $J_{\text{AD}}$), however, and the foil's microscopic creases throw the marble off in erratic directions, whereas laying a 1 km or 10 km ruler across the foil (finite differences, $J_{\text{FD}}$) averages out the crinkles. Measuring how much $J_{\text{AD}}$ disagrees with $J_{\text{FD}}$, and how far each point sticks out above or below a small ring of neighbors, distinguishes truly smooth surfaces from microscopically wrinkled or aliased ones.

    **Why it is useful to look at.** Hybrid hash-grid encoders (such as `nerf-earth` and `nerf-earth-hashgrid-depth4`), piecewise-linear ReLU/RFF MLPs, and aggressively high-frequency SIRENs can achieve strong point-wise regression $R^2$ while hiding grid-boundary kinks, hash-voxel creases, or sub-kilometer ringing. Those hidden creases corrupt spatial derivatives needed for differentiable physical models and inverse problems (the exact hybrid neural field pathology diagnosed by Chetan et al., CVPR 2025) and cause severe micro-scale aliasing when rasterized at arbitrary grid spacings (mirroring the multi-scale aliasing problems tackled by Zip-NeRF, 2023; Mip-Splatting, 2024; and Analytic-Splatting, 2024).

### Mathematical Definition

- **Autodiff vs. finite-difference Jacobian discrepancy (`ad_fd_jacobian_discrepancy`, PyTorch-only).** Across a list of geodesic step scales $\epsilon \in \text{eps\_km\_list}$ (default `(1.0, 10.0)` km, avoiding `float32` catastrophic cancellation at sub-kilometer steps on smooth encoders), computes the median relative Frobenius discrepancy between the exact PyTorch autograd tangent Jacobian $J_{\text{AD}}(x)$ and the central geodesic finite-difference Jacobian $J_{\text{FD}}^{(\epsilon)}(x)$:

  $$\delta(\epsilon) = \operatorname{median}_{x} \frac{\left\|J_{\text{AD}}(x) - J_{\text{FD}}^{(\epsilon)}(x)\right\|_F}{\left\|J_{\text{AD}}(x)\right\|_F}.$$

  Returns `discrepancy_by_eps_km` (mapping each $\epsilon$ to $\delta(\epsilon)$) and `mean_discrepancy` (average across tested scales).
  For a $C^2$-smooth encoder (such as `satclip` or `spherical-harmonics`), $\delta(\epsilon) \to 0$ cleanly as $\epsilon \to 0$. For hash-grid or ReLU encoders whose piecewise derivatives jump across cell boundaries, $\delta(\epsilon)$ stays elevated even at fine $\epsilon$.

- **Multiscale geodesic roughness and discrete spherical Laplacian (`multiscale_roughness`, black-box).** Around each query point $x$, samples $M = \text{n\_ring}$ (default `6`) points evenly spaced around a geodesic circle of radius $r = \text{radius\_km}$ (bearings $\theta_j = 2\pi j / M$) and computes the ring average:

  $$\bar{f}_r(x) = \frac{1}{M} \sum_{j=0}^{M-1} f\!\left(\exp_x(r\,\hat{u}_{\theta_j})\right).$$

  Because Taylor expansion on $S^2$ gives $\bar{f}_r(x) - f(x) = \frac{r^2}{4}\Delta_{S^2} f(x) + O(r^4)$, `multiscale_roughness` derives three scale-specific diagnostics:

  1. **Local roughness ratio (`local_roughness_ratio`):** median normalized deviation from the ring mean,

     $$\rho_r(x) = \frac{\left\|f(x) - \bar{f}_r(x)\right\|_2}{\max\left(\|f(x)\|_2,\, \varepsilon_{\text{num}}\right)}.$$

  2. **Discrete spherical Laplacian magnitude (`laplacian_norm_median`):** median norm of $\Delta_r f(x) = \frac{4}{r^2}\big(\bar{f}_r(x) - f(x)\big)$.
  3. **Curvature-to-gradient ratio (`curvature_to_gradient_ratio`):** median ratio comparing local second-order curvature against first-order slope magnitude at the same scale $r$,

     $$\gamma_r(x) = \frac{\left\|\Delta_r f(x)\right\|_2}{\max\left(\|J_{\text{FD}}^{(r)}(x)\|_F,\, \varepsilon_{\text{num}}\right)}.$$

  High $\rho_r$ or $\gamma_r$ at small $r$ flags micro-scale jitter or un-bandlimited aliasing where curvature dominates smooth trends.

### Example

```python
from neuralftw.analysis import (
    ad_fd_jacobian_discrepancy,
    multiscale_roughness,
    sample_sphere_points,
)
from neuralftw.models import get_model

encoder = get_model('satclip', device='cpu')
lon, lat = sample_sphere_points(n=128, seed=0)

# Black-box roughness & discrete Laplacian at 10 km
rough = multiscale_roughness(encoder, lon, lat, radius_km=10.0, n_ring=6)
print(
    f'roughness={rough["local_roughness_ratio"]:.5f}, '
    f'laplacian={rough["laplacian_norm_median"]:.5f}, '
    f'curv/grad={rough["curvature_to_gradient_ratio"]:.4f}'
)

# PyTorch-only AD vs. FD derivative fidelity check across scales
ad_fd = ad_fd_jacobian_discrepancy(encoder, lon, lat, eps_km_list=(1.0, 10.0))
print(f'AD-FD discrepancy={ad_fd["discrepancy_by_eps_km"]}')
```

---

## 5. Eigenspectrum Decay (α-ReQ), Entropy Effective Rank (RankMe), Weight Stable Rank, and Hyperspherical Uniformity

Implemented in [`src/neuralftw/analysis/spectral.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/spectral.py): `alpha_req`, `effective_rank`, `weight_stable_rank`, and `hyperspherical_uniformity`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Imagine buying a box of 256 colored crayons and checking how an artist actually uses them, plus looking at how evenly stars fill the night sky.
    **RankMe (`effective_rank`)** counts how many crayons out of 256 carry meaningful color (using information entropy, so it pays attention to subtle secondary dimensions that Participation Ratio can overlook).
    **$\alpha$-ReQ (`alpha_req`)** measures the *steepness* of the drop-off from the most-used crayon to the least-used crayon: if the slope is way too steep ($\alpha \gg 2$), the encoder suffers dimensional collapse and only uses two or three crayons; if the slope is too flat ($\alpha < 1$), every channel looks like noisy static that memorizes without generalizing; healthy representations sit in a Goldilocks band around $\alpha \approx 1\text{–}2$.
    **Weight Stable Rank (`weight_stable_rank`)** opens the hood of a PyTorch MLP to check whether its internal weight matrices collapsed into narrow low-rank pipes during training.
    **Hyperspherical Uniformity (`hyperspherical_uniformity`)** checks whether normalized embeddings spread evenly across the unit hypersphere like well-spaced stars instead of bunching into a single narrow cone.

    **Why it is useful to look at.** As shown in [Implicit Spatial Resolution](implicit-resolution.md#dimensionality-patterns), encoders can exhibit severe dimensional collapse (`csp-inat` has `PR = 1.16` inside a 256-d vector) or extreme local-vs-global mismatch (`gair` has `PR = 3.23` yet `TwoNN = 42.47`). These four label-free representation metrics diagnose *why* an encoder underperforms or overfits before touching a single CoordBench label: distinguishing collapsed representations (Agrawal et al., 2022; Garrido et al., 2023), internal weight-matrix rank bottlenecks that drive spectral bias in INRs (McGinnis et al., ICML 2026), and contrastive representation collapse onto a narrow hyperspherical cone (Wang & Isola, 2020).

### Mathematical Definition

Given an embedding matrix $Z \in \mathbb{R}^{N \times D}$ (converted to float64 and column-centered to $\tilde{Z} = Z - \bar{Z}$), let $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_r > 0$ be the positive eigenvalues of the centered covariance matrix $\Sigma = \frac{1}{N}\tilde{Z}^\top \tilde{Z}$ (or scale-invariant standardized correlation matrix across non-constant columns when `standardize=True` in `effective_rank`):

- **$\alpha$-ReQ eigenspectrum power-law decay (`alpha_req`, Agrawal et al., 2022).** Fits a power law $\lambda_k \propto k^{-\alpha}$ over rank indices $k \in [\text{min\_rank}, \text{stop}]$ via OLS in log-log space (returning `NaN` if fewer than 2 positive eigenvalues exist). When `max_rank` is omitted, `variance_threshold=0.999` trims rank-bottleneck `float32` noise cliffs beyond 99.9% cumulative explained variance:

  $$\ln \lambda_k \approx c - \alpha \ln k.$$

  Values near $\alpha \in [1, 2]$ typically signal balanced multiscale variance; very large $\alpha$ flags rapid spectral collapse, while $\alpha < 1$ signals flat, noise-like spectra.

- **Entropy effective rank (`effective_rank`, Roy & Vetterli, 2007; RankMe, Garrido et al., 2023; Hyung et al., 2024).** Exponential of the Shannon entropy of the normalized centered covariance eigenvalue distribution $p_i = \lambda_i / \sum_{j=1}^r \lambda_j$ (returning `NaN` if degenerate; the squared-singular-value counterpart to uncentered RankMe and Shannon/Rényi-1 counterpart to Participation Ratio):

  $$\operatorname{eRank}(\Sigma) = \exp\!\left(-\sum_{i=1}^{r} p_i \ln p_i\right) \in [1, r].$$

  Unlike linear Participation Ratio $\text{PR} = (\sum \lambda_i)^2 / \sum \lambda_i^2$, `effective_rank` smoothly weights the entire tail of positive eigenvalues and always satisfies $\text{PR} \le \operatorname{eRank}(\Sigma) \le r$.

- **Weight stable rank (`weight_stable_rank`, PyTorch-only, McGinnis et al., ICML 2026).** For every non-empty 2D operator weight matrix $W \in \mathbb{R}^{m \times n}$ (`weight` / `*_weight`, excluding lookup containers `nn.Embedding`, `nn.EmbeddingBag`, `nn.ParameterList`, `nn.ParameterDict`, and non-weight constants such as frozen RFF frequency matrices), computes the scale-safe ratio of squared Frobenius norm to squared spectral norm:

  $$\operatorname{srank}(W) = \frac{\|W\|_F^2}{\|W\|_2^2} = \frac{\sum_i \sigma_i(W)^2}{\sigma_1(W)^2} \in [1, \min(m, n)].$$

  Returns `mean_stable_rank`, `min_stable_rank`, `max_stable_rank`, `n_weight_matrices`, and `per_layer` (`dict[str, float]`). When `n_weight_matrices == 0` (e.g., parameter-free analytic baselines like `xyz` or `sh40`), summary fields are `NaN`.

- **Hyperspherical uniformity (`hyperspherical_uniformity`, Wang & Isola, 2020).** L2-normalizes embeddings to $\hat{z}_i = f(x_i) / \|f(x_i)\|_2 \in \mathbb{S}^{D-1}$ (subsampling deterministically up to `max_samples=2048` for $O(N^2)$ safety) and evaluates the log-average Gaussian potential at temperature $t$ (default `t=2.0`):

  $$\mathcal{L}_{\text{unif}}(Z; t) = \ln\!\left(\frac{1}{N(N-1)} \sum_{i \ne j} \exp\!\left(-t \left\|\hat{z}_i - \hat{z}_j\right\|_2^2\right)\right).$$

  More negative values indicate more uniform coverage of the unit hypersphere; values approaching `0` indicate severe representation collapse into a tight directional cluster.

### Example

```python
from neuralftw.analysis import (
    alpha_req,
    effective_rank,
    hyperspherical_uniformity,
    sample_sphere_points,
    weight_stable_rank,
)
from neuralftw.models import get_model

encoder = get_model('satclip', device='cpu')
lon, lat = sample_sphere_points(n=1024, seed=0)
emb = encoder.encode(lon, lat)

print(
    f'alpha_req={alpha_req(emb):.2f}, '
    f'RankMe={effective_rank(emb):.2f}, '
    f'uniformity={hyperspherical_uniformity(emb):.3f}'
)

wsr = weight_stable_rank(encoder)
print(
    f'weight_stable_rank mean={wsr["mean_stable_rank"]:.2f} '
    f'across {wsr["n_weight_matrices"]} 2D layers'
)
```

---

## 6. Spatial Locality, Far-Field Sidelobes, and Hash / Periodic Collisions

Implemented in [`src/neuralftw/analysis/spectral.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/spectral.py): `spatial_locality_metrics` and `analyze_spectral_and_locality`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Think of the difference between a **clean local spotlight** and a **hall of mirrors**. In a clean spatial representation, nearby towns produce similar embeddings and places thousands of kilometers apart look distinct. In encoders built from global sine/cosine waves (RFF, NeRF positional encoding) or modulo hash tables (Instant-NGP / `nerf-earth`), however, waves can line back up in phase half a planet away or two distant cells can collide in the same hash bucket, creating **doppelgänger locations** (*far-field sidelobes*) whose embeddings are eerily similar despite being oceans apart.

    **Why it is useful to look at.** Random-split probing (`0°` CV) often masks far-field collisions because training samples populate both colliding regions. Under **spatial block-CV** (`10°–40°`) or cross-region generalization, periodic sidelobes and hash collisions cause phantom predictions: a linear probe fitted to temperate forests in Europe accidentally fires on an unrelated region that shares a periodic phase or hash entry (the locality failure mode targeted by NeuRBF, 2023; FLAIR, 2026; and MLP-Splatting, 2026). Note an important nuance for *semantically pretrained* encoders (such as SatCLIP or Climplicit): genuinely similar climates or biomes on different continents (e.g., Mediterranean coasts) can legitimately share similar embeddings, so reading `far_neighbor_rate` alongside `distance_spearman_local` and `local_to_global_kernel_ratio` distinguishes intentional semantic analogs from pathological periodic/hash aliasing.

### Mathematical Definition

Given coordinates `(lon, lat)` and embeddings $Z \in \mathbb{R}^{N \times D}$, let $\hat{z}_i = z_i / \|z_i\|_2$ be L2-normalized embeddings, $K(x_i, x_j) = \hat{z}_i^\top \hat{z}_j$ be their pairwise cosine similarity kernel, and $d_{\text{geo}}(x_i, x_j)$ be their great-circle Haversine distance in kilometers.
For distance thresholds $d_{\text{local}}$ (default `500.0` km) and $d_{\text{far}}$ (default `2000.0` km), `spatial_locality_metrics` computes:

- **Far-field sidelobe tail (`far_field_sidelobe_p99`, `far_field_sidelobe_max`):** 99th percentile over sampled distant pairs and exact worst-case maximum of $K(x_i, x_j)$ over all pairs with $d_{\text{geo}}(x_i, x_j) > d_{\text{far}}$. High positive sidelobes indicate strong periodic phase recurrences or hash collisions (Instant-NGP, 2022).
- **Scale-free geodesic $k$-NN recall (`geo_knn_recall`), fixed-radius purity (`knn_geo_purity`), and far-neighbor collision rate (`far_neighbor_rate`):** letting $\mathcal{N}_k(i)$ and $\mathcal{N}_k^{\text{geo}}(i)$ be point $i$'s top-$k$ nearest neighbors in embedding space and on $S^2$ (excluding $i$),

  $$\text{Recall}_k = \frac{1}{N k} \sum_{i=1}^{N} \left|\mathcal{N}_k(i) \cap \mathcal{N}_k^{\text{geo}}(i)\right|, \qquad \text{Purity}_k = \frac{1}{N k} \sum_{i=1}^{N} \sum_{j \in \mathcal{N}_k(i)} \mathbf{1}\!\left[d_{\text{geo}}(x_i, x_j) \le d_{\text{local}}\right], \qquad \text{FarRate}_k = \frac{1}{N k} \sum_{i=1}^{N} \sum_{j \in \mathcal{N}_k(i)} \mathbf{1}\!\left[d_{\text{geo}}(x_i, x_j) > d_{\text{far}}\right].$$

  `geo_knn_recall` attains `1.0` for any exact distance-preserving encoder regardless of sample density $N$, avoiding the spherical-cap density ceiling of fixed-radius `knn_geo_purity`.

- **Distance-preservation rank correlations (`distance_spearman_local`, `distance_spearman_global`):** Spearman rank correlation $\rho$ between geodesic distance $d_{\text{geo}}(x_i, x_j)$ and Euclidean embedding distance $\|z_i - z_j\|_2$ restricted to local-to-regional pairs ($d_{\text{geo}} \le d_{\text{far}}$) and across all sampled pairs (up to `max_pairs=4096`).
- **Local-to-global kernel ratio (`local_to_global_kernel_ratio`):** signal-to-sidelobe contrast comparing average local cosine affinity against average far-field magnitude:

  $$R_{\text{loc/glob}} = \frac{\mathbb{E}\!\left[K(x_i, x_j) \mid d_{\text{geo}}(x_i, x_j) \le d_{\text{local}}\right]}{\mathbb{E}\!\left[\left|K(x_i, x_j)\right| \mid d_{\text{geo}}(x_i, x_j) > d_{\text{far}}\right]}.$$

`analyze_spectral_and_locality` wraps `spherical_harmonic_power_spectrum` (scalar summaries), `alpha_req`, `effective_rank`, `hyperspherical_uniformity`, `weight_stable_rank` summary (for `torch.nn.Module` encoders), and `spatial_locality_metrics` into a single flat dictionary.

### Example

```python
from neuralftw.analysis import (
    analyze_spectral_and_locality,
    sample_sphere_points,
    spatial_locality_metrics,
)
from neuralftw.models import get_model

encoder = get_model('satclip', device='cpu')
lon, lat = sample_sphere_points(n=512, seed=0)
emb = encoder.encode(lon, lat)

loc = spatial_locality_metrics(lon, lat, emb, k=10, local_km=500.0, far_km=2000.0)
print(
    f'sidelobe_p99={loc["far_field_sidelobe_p99"]:.3f}, '
    f'knn_purity={loc["knn_geo_purity"]:.3f}, '
    f'far_rate={loc["far_neighbor_rate"]:.3f}, '
    f'loc/glob={loc["local_to_global_kernel_ratio"]:.2f}'
)

# Combined spectral, rank, uniformity, and locality diagnostic bundle
bundle = analyze_spectral_and_locality(encoder, lmax=32, n_points=512, seed=0)
print(f'l_95={bundle["l_95"]:.0f}, RankMe={bundle["effective_rank"]:.2f}')
```

---

## 7. Rate-Resolution Efficiency, ONNX Quantization Fidelity, and 1D Geodesic Spline Density

Implemented in [`src/neuralftw/analysis/codec.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/codec.py): `linear_cka`, `embedding_quantization_drift`, `analyze_quantization_drift`, `rate_resolution_metrics`, and `geodesic_spline_density`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** This family views a location encoder through three complementary lenses: **JPEG file size vs. sharpness**, **lossless-vs-compressed geometry preservation**, and **origami crease density**.
    **Rate-Resolution Efficiency (`rate_resolution_metrics`)** treats the checkpoint as a compressed codec of Earth and asks how many bits on disk it spends for every spherical-harmonic degree of freedom or every resolved spatial patch.
    **ONNX Quantization Fidelity (`linear_cka`, `embedding_quantization_drift`, `analyze_quantization_drift`)** checks whether shrinking a model from FP32 to FP16, INT8, or INT4 keeps the global structure (`linear_cka`), worst-case tail points (`cosine_p05`), and nearest-neighbor rankings (`knn_overlap_at_k`) intact.
    **1D Geodesic Spline Density (`geodesic_spline_density`)** walks straight along great-circle cross-sections of the globe and counts how many "origami creases" per 1,000 km the network folds into the landscape (exact ReLU activation flips for piecewise-linear PyTorch networks, plus output turning points and total variation for any smooth or black-box model).

    **Why it is useful to look at.** As Kim & Fridovich-Keil (NeurIPS 2025) showed in *Grids Often Outperform INRs at Compressing Dense Signals*, disk footprint is essential when judging pure MLPs against explicit grids or multi-gigabyte hash tables (`nerf-earth` is `4,306 MiB` vs. `6.26 MiB` for `satclip-vit16-l40`), motivating INR compression work like TINC (2023) and MoRIC (2025). On quantized ONNX exports (see [Formats & ONNX Quantization](../models/quantization.md)), mean cosine similarity alone can look reassuring (`0.97`) while worst-case 5th-percentile drift (`cosine_p05`) or scrambled neighbors (`knn_overlap_at_k`) silently hurt k-NN retrieval and regional extrapolation. Finally, 1D geodesic spline density brings SplineCam's (Humayun et al., CVPR 2023 Highlight) partition-complexity lens to Earth-scale encoders, distinguishing densely partitioned ReLU/hash fields from low-crease smooth networks.

### Mathematical Definition

- **Linear Centered Kernel Alignment (`linear_cka`, Kornblith et al., 2019).** Given two float64 embedding matrices $X, Y \in \mathbb{R}^{N \times D}$ with column-centered versions $X_c, Y_c$:

  $$\operatorname{CKA}_{\text{lin}}(X, Y) = \frac{\left\|Y_c^\top X_c\right\|_F^2}{\left\|X_c^\top X_c\right\|_F \left\|Y_c^\top Y_c\right\|_F} \in [0, 1].$$

  Invariant to orthogonal rotations and isotropic scaling; returns `NaN` if either matrix has zero variance.

- **Quantization drift (`embedding_quantization_drift`, `analyze_quantization_drift`).** Given reference embeddings $R = \{r_i\}_{i=1}^N$ (typically `fp32`) and quantized embeddings $Q = \{q_i\}_{i=1}^N$ evaluated at the same coordinates, computes:
  - `cosine_mean` and `cosine_p05` (mean and 5th percentile of $\frac{r_i^\top q_i}{\|r_i\|_2 \|q_i\|_2}$),
  - `relative_l2_error`: $\frac{\frac{1}{N}\sum_i \|q_i - r_i\|_2}{\max\left(\frac{1}{N}\sum_i \|r_i\|_2,\, \varepsilon\right)}$,
  - `linear_cka`: $\operatorname{CKA}_{\text{lin}}(R, Q)$,
  - `knn_overlap_at_k`: mean fraction of top-$k$ Euclidean neighbors shared between $R$ and $Q$.

  `analyze_quantization_drift` runs this across ONNX precisions from `ONNX_PRESET_PRECISIONS[model_name]` (measuring `.onnx` plus any companion `.onnx.data` external tensor sidecar) and adds `ref_disk_mib`, `disk_mib`, and `compression_ratio = ref_disk_mib / disk_mib`.

- **Rate-resolution efficiency (`rate_resolution_metrics`).** Converting checkpoint size `disk_mib` to total bits $B = \text{disk\_mib} \times 1024^2 \times 8$:

  $$\text{bits\_per\_harmonic\_dof} = \frac{B}{(\ell_{95} + 1)^2}, \qquad \text{bits\_per\_resolved\_cell} = B \sin^2\!\left(\frac{\min(h_{1/2},\, \pi R)}{2 R}\right), \qquad \text{score\_per\_mib} = \frac{S}{\text{disk\_mib}}.$$

  Here $(\ell_{95} + 1)^2$ is the exact number of real spherical-harmonic basis functions up to degree $\ell_{95}$, and $1 / \sin^2(h_{1/2} / (2R))$ counts exact spherical caps of geodesic radius `half_sill_km` tiling $S^2$. Passing `lmax` additionally flags `l_95_saturated` when $\ell_{95} \ge \ell_{\max} - 1$. Any omitted or non-finite input yields `None` for the corresponding metric.

- **1D geodesic spline density (`geodesic_spline_density`, SplineCam 1D slice, Humayun et al., 2023).** Samples `n_transects` (default `8`) random great-circle arcs of length $L_{\text{arc}}$ (`arc_km=2000.0`) at `steps_per_transect` (`256`) uniformly spaced points $x_0, \dots, x_{M-1}$:
  - **Piecewise-linear hyperplane crossings (PyTorch CPWL models):** registers forward pre-hooks on `nn.ReLU`, `nn.LeakyReLU`, and `nn.PReLU` modules (`n_cpwl_modules`), records the concatenated binary sign code $\mathbf{s}(x_t) = \mathbf{1}[a(x_t) > 0]$, and counts Hamming bit flips $\sum_{t,j} \mathbf{1}[s_j(x_{t+1}) \ne s_j(x_t)]$ normalized per $1{,}000\text{ km}$ (`relu_transitions_per_1000km`, matching the continuum-limit 1D linear-region crossing density without step-spacing clipping) alongside `relu_step_saturation` (fraction of sample steps with at least one flip; both `None` when `n_cpwl_modules == 0`).
  - **Black-box output turning-point density (`turning_points_per_1000km`):** works on *every* encoder (SIREN, GELU, hash-grid, ONNX) by counting ULP-guarded slope sign reversals $\operatorname{sign}(\Delta f_d(x_t)) \ne \operatorname{sign}(\Delta f_d(x_{t-1}))$ averaged across active channels and normalized per $1{,}000\text{ km}$.
  - **Geodesic total variation (`total_variation_per_1000km`):** mean embedding path length per $1{,}000\text{ km}$,

    $$\operatorname{TV}_{1000\text{km}} = \frac{1000}{L_{\text{arc}}} \sum_{t=0}^{M-2} \left\|f(x_{t+1}) - f(x_t)\right\|_2.$$

### Example

```python
from neuralftw.analysis import (
    analyze_quantization_drift,
    geodesic_spline_density,
    rate_resolution_metrics,
)
from neuralftw.models import get_model

encoder = get_model('geoclip', device='cpu')

# 1D geodesic spline / turning-point complexity along random great circles
spline = geodesic_spline_density(
    encoder, n_transects=8, steps_per_transect=256, arc_km=2000.0, seed=0
)
print(
    f'CPWL modules={spline["n_cpwl_modules"]}, '
    f'ReLU transitions/1000km={spline["relu_transitions_per_1000km"]}, '
    f'turning pts/1000km={spline["turning_points_per_1000km"]:.1f}, '
    f'TV/1000km={spline["total_variation_per_1000km"]:.2f}'
)

# Rate-resolution efficiency from disk footprint + l_95 + half-sill distance
rate = rate_resolution_metrics(
    disk_mib=36.20, l_95=46, half_sill_km=138.8, downstream_score=0.61
)
print(
    f'bits/SH DoF={rate["bits_per_harmonic_dof"]:.0f}, '
    f'bits/cell={rate["bits_per_resolved_cell"]:.0f}, '
    f'score/MiB={rate["score_per_mib"]:.4f}'
)

# ONNX FP32 vs. FP16 / INT8 / INT4 quantization geometry drift
drift_rows = analyze_quantization_drift('satclip', n_points=512, k=10)
for row in drift_rows:
    print(
        f'{row["precision"]}: {row["compression_ratio"]:.2f}x, '
        f'CKA={row["linear_cka"]:.5f}, '
        f'cos_p05={row["cosine_p05"]:.5f}, '
        f'kNN@10={row["knn_overlap_at_k"]:.3f}'
    )
```

---

## 8. Cross-Model Representation Alignment and Directional Information Imbalance

Implemented in [`src/neuralftw/analysis/alignment.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/alignment.py): `mutual_knn_alignment`, `information_imbalance`, `geo_information_imbalance`, `cross_model_alignment`, and `analyze_alignment`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Every previous metric scores one encoder in isolation. This family lays two different atlases of Earth side by side on the exact same probe locations.
    **Linear CKA** asks whether both atlases share the same global linear map layout (up to rotation and scaling).
    **Mutual $k$-NN Alignment** (Platonic Representation Hypothesis, Huh et al., ICML 2024) checks whether both atlases agree on which $k$ places are most similar to every city or biome—even if one atlas twists space nonlinearly.
    **Directional Information Imbalance** ($\Delta(A \to B)$, Glielmo et al., PNAS Nexus 2022) goes one step further and asks an **asymmetric** question: *if two places are indistinguishable in Atlas A, are they also close in Atlas B?* A detailed topographic map can predict a coarse climate map ($\Delta(\text{topo} \to \text{climate}) \approx 0$), whereas the climate map cannot uniquely recover exact coordinates ($\Delta(\text{climate} \to \text{topo}) \gg 0$) because similar climates recur on different continents.

    **Why it is useful to look at.** Pairwise alignment reveals whether encoders trained on completely different architectures (SH+SIREN, RFF+ReLU, Hash Grid, Voronoi Attention, ViT) and modalities (Sentinel-2, Flickr street photos, iNaturalist species, OpenStreetMap, climate) converge toward a single shared representation of Earth—and whether that convergence holds globally or only over terrestrial land. Meanwhile, plotting $\Delta(\text{emb} \to \text{geo})$ against $\Delta(\text{geo} \to \text{emb})$ partitions every encoder into four clean regimes: bijective coordinate maps (both low), smooth semantic/climate compressors ($\Delta(\text{emb}\to\text{geo}) \gg \Delta(\text{geo}\to\text{emb})$), rough yet location-injective hash/high-frequency fields ($\Delta(\text{geo}\to\text{emb}) > \Delta(\text{emb}\to\text{geo})$), and collapsed/aliased encoders (both high).

### Mathematical Definition

Given two embedding matrices $X \in \mathbb{R}^{N \times D_x}$ and $Y \in \mathbb{R}^{N \times D_y}$ on the same $N$ locations, pairwise distances are computed scale-safely in float64 using either Euclidean chord distance on row-normalized unit vectors (`metric='cosine'`, strictly monotone with cosine distance while preserving precision near zero separation) or shifted max-scaled Euclidean distance (`metric='euclidean'`). Distance ties at the $k$-th neighbor boundary are resolved deterministically via exact expected membership weights $w_i^X(j) \in [0, 1]$ under independent uniform tie-breaking:

- **Mutual $k$-NN alignment (`mutual_knn_alignment`, Huh et al., ICML 2024):**

  $$\operatorname{mKNN}_k(X, Y) = \frac{1}{N k} \sum_{i=1}^{N} \sum_{j \ne i} w_i^X(j)\, w_i^Y(j) \in [0, 1].$$

  Constant representations yield the exact random-chance baseline $k / (N - 1)$ rather than spurious `1.0`.

- **Directional Information Imbalance (`information_imbalance`, Glielmo et al., PNAS Nexus 2022):** letting $r_Y(i, j) \in [1, N - 1]$ be the average neighbor rank of point $j$ from point $i$ in space $Y$ (excluding self),

  $$\Delta(X \to Y) = \frac{2}{N} \cdot \frac{1}{N k} \sum_{i=1}^{N} \sum_{j \ne i} w_i^X(j)\, r_Y(i, j).$$

  $\Delta(X \to Y)$ approaches $(k + 1) / N \to 0$ when $X$ determines local neighborhoods in $Y$, and equals `1.0` when $X$ carries no information about $Y$ (including whenever either space is constant).

- **Geographic Information Imbalance (`geo_information_imbalance`):** evaluates $\Delta(\text{emb} \to \text{geo})$, $\Delta(\text{geo} \to \text{emb})$, and their signed asymmetry $\Delta(\text{emb} \to \text{geo}) - \Delta(\text{geo} \to \text{emb})$ against exact unit-sphere geodesic distances (with exact zero cosine at the poles and ULP-tolerant tie grouping). Note that on unnormalized encoders, the signed asymmetry can vary with `metric` (`'cosine'` vs. `'euclidean'`) and `k`.

- **Pairwise zoo matrices (`cross_model_alignment`, `analyze_alignment`):** computes all $M \times M$ `linear_cka`, `mutual_knn`, and asymmetric `information_imbalance` matrices across a mapping of encoders on a shared jittered equal-area Fibonacci sphere grid (`land_only=False` for global or `land_only=True` for terrestrial Earth), plus per-model `geo_imbalance` in a single shared pass while streaming one target rank matrix at a time ($O(N^2)$ memory).

### Example

```python
from neuralftw.analysis import analyze_alignment, geo_information_imbalance
from neuralftw.models import get_model

encoders = {
    name: get_model(name, device='cpu')
    for name in ('xyz', 'satclip', 'geoclip', 'sinr')
}
res = analyze_alignment(encoders, n_points=512, k_knn=10, land_only=True, seed=0)
print('Land CKA matrix:\n', res['linear_cka'])
print('Land Info Imbalance D(i -> j):\n', res['information_imbalance'])
print('Geo imbalance (satclip):', res['geo_imbalance']['satclip'])
```

---

## 9. Multi-Scale Local Dimensionality, Variance Decay, and Pointwise LID

Implemented in [`src/neuralftw/analysis/multiscale.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/multiscale.py): `pointwise_local_intrinsic_dim`, `spatial_lid_heterogeneity`, `multiscale_dimensionality`, and `analyze_multiscale`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Global intrinsic dimension (`intrinsic_dim.py`) and global effective rank (`spectral.py`) collapse the whole planet and all length scales into single numbers. This family puts two parameter-free magnifying glasses on the representation:
    **Pointwise Local Intrinsic Dimension (`spatial_lid_heterogeneity`)** measures the local dimensionality at *every* individual terrestrial coordinate (`land_only=True`) and reports both median local dimensionality and within-land spatial heterogeneity (`p90/p10`)—telling apart uniform 2D land sheets (`p90/p10 ≈ 1.6–2.0×`) from encoders that concentrate 3.5×–5.2× higher intrinsic dimensionality onto complex/populated regions (`sled-s2`, `gair`, `mind-3072`, `climplicit`, `nerf-earth`, `tte`). For models trained or defined on the literal entire globe (`land_only=False`), it also reports land-vs-ocean LID ratios (`lid_land_ocean_ratio`).
    **Multi-Scale Local Dimensionality (`multiscale_dimensionality`)** drops circular patches of radius 10 km, 100 km, and 1,000 km across terrestrial land (filtering every reference point, disk center, and within-disk sample to land when `land_only=True`) and measures (1) the unbiased fraction of total variance occurring *inside* an $r$-km patch (`within_variance_fraction`, exact `1.0` for spatial white noise), (2) how many independent directions the embedding twists through inside a single patch (`local_effective_rank_median` and `local_effective_rank_p90_p10_ratio`), and (3) what fraction of patches are completely flat (`constant_disk_fraction`, catching discrete coordinate grids).

    **Why it is useful to look at.** On a smooth 2D land surface, a 10 km patch should span roughly a 2D tangent plane (`local_effective_rank ≈ 1.5–2.0`). Deviations immediately fingerprint distinct mechanisms: discrete $0.25^\circ$ tokenization makes `terramind-base` drop to `1.1` with `8.2%` constant land disks; high-frequency RFF/NeRF encoders already fold into `4.7–11.8` local dimensions inside 10 km; and **FP16 ONNX activation rounding** inflates `local_effective_rank_10km` by `3.6–4.2×` on ultra-smooth encoders (`csp-fmow`, `csp-inat`) whose true 10 km variation sits below 1 FP16 ULP—a failure invisible to global CKA (`1.00000`) that weight-only INT8/INT4 avoids completely.

### Mathematical Definition

- **Pointwise Local Intrinsic Dimension (`pointwise_local_intrinsic_dim`, `spatial_lid_heterogeneity`, Levina & Bickel, NeurIPS 2004):** for each point $i$ with strictly positive sorted $k$-NN distances $0 < d_1(i) \le \dots \le d_k(i)$,

  $$\widehat{\operatorname{LID}}_k(i) = \left(\frac{1}{k - 1} \sum_{j=1}^{k-1} \ln \frac{d_k(i)}{d_j(i)}\right)^{-1}.$$

  `spatial_lid_heterogeneity` evaluates pointwise LID on an equal-area jittered Fibonacci grid (`land_only=True` restricts all probe coordinates to terrestrial land so ocean extrapolations never enter the $k$-NN graph; `land_only=False` evaluates the full sphere and splits `lid_land_median`, `lid_ocean_median`, and `lid_land_ocean_ratio` for literal full-globe models), reporting `lid_median`, `lid_p90_p10_ratio`, and `zero_distance_fraction`.

- **Parameter-free multi-scale variance and local effective rank (`multiscale_dimensionality`):** evaluates an equal-area reference grid ($N_{\text{global}} = 1024$, shared with LID inside `analyze_multiscale`) and, for each sorted radius $r \in \text{radii\_km}$ (seeded order-independently via `SeedSequence` on `(seed, r)`), samples $M$ equal-area disk centers $\times q$ area-uniform spherical-cap points inside radius $r$ (filtered strictly to land when `land_only=True`):
  - **Unbiased within-disk variance fraction (`within_variance_fraction`):** uses `ddof=1` on both numerator ($M(q - 1)$) and denominator ($N_{\text{global}} - 1$) so spatial white noise has exact expectation `1.0` at any $q \ge 2$ and $D$:

    $$\operatorname{WVF}(r) = \frac{\frac{1}{M(q - 1)} \sum_{i=1}^{M} \sum_{j=1}^{q} \left\|z_{ij} - \mu_i\right\|_2^2}{\frac{1}{N_{\text{global}} - 1} \sum_{n=1}^{N_{\text{global}}} \left\|z_n - \bar{z}\right\|_2^2}.$$

  - **Local effective rank (`local_effective_rank_median`, `local_effective_rank_p90_p10_ratio`, plus land/ocean splits when `land_only=False`) and `constant_disk_fraction`:** shifts and centers each disk *before* any global scaling (preventing catastrophic cancellation on small-amplitude patches), flags exact zero-residual disks in `constant_disk_fraction`, and computes batched per-disk entropy effective rank $\operatorname{eRank}(\Sigma_i(r))$ (Roy & Vetterli, 2007) directly on unit-scaled per-disk residuals (`0.0` on constant disks).

### Example

```python
from neuralftw.analysis import analyze_multiscale
from neuralftw.models import get_model

encoder = get_model('nerf-earth', device='cpu')
ms = analyze_multiscale(
    encoder,
    radii_km=(10.0, 100.0, 1000.0),
    n_centers=256,
    n_samples_per_disk=16,
    land_only=True,
    include_antarctica=False,
    seed=0,
)
print(
    f'Land LID={ms["lid"]["lid_median"]:.2f} (p90/p10={ms["lid"]["lid_p90_p10_ratio"]:.2f}x), '
    f'WVF@100km={ms["per_scale"][100.0]["within_variance_fraction"]:.3f}, '
    f'local_eRank@1000km={ms["per_scale"][1000.0]["local_effective_rank_median"]:.2f}'
)
```

---

## Full-Zoo Evaluation (41 Models, 31 ONNX Presets — Terrestrial Land Protocol)

Because 33 of the 35 pretrained neural encoders in the zoo were trained exclusively or overwhelmingly on **terrestrial land** (Sentinel-2 land tiles, Flickr geotagged photos, iNaturalist observations, CHELSA land climate, OSM graphs, HydroSHEDS river basins, MajorTOM/AlphaEarth land mosaics, Wikipedia/Overture labels), evaluating them over open ocean (71% of Earth's surface) mixes in out-of-distribution water extrapolations that severely dilute rank, locality, alignment, and multi-scale dimensionality. Only **8 models** span the literal entire globe (the 6 closed-form analytic baselines `xyz`, `sincos`, `nerf`, `spherical-harmonics`, `sh40`, `rff3072`, plus `terranova` and `terranova-st` trained on full-Earth WorldTensor including ocean variables and open-ocean `OCN` support).

- **Terrestrial apples-to-apples protocol:** All 41 PyTorch encoders (Apple Silicon `device='mps'`) and all 31 ONNX presets (`114` rows, `device='cpu'`, `num_threads=4`) are evaluated strictly on **ice-free terrestrial land** (`land_only=True, include_antarctica=False`), matching [`results/implicit_resolution.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/implicit_resolution.csv) and [`results/intrinsic_dim.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/intrinsic_dim.csv): `analyze_geometry(..., n_points=256, eps_km=10.0, roughness_radius_km=10.0, include_autograd=True, land_only=True, include_antarctica=False, seed=0)` (with Chukotka land antimeridian crossings and Arctic vs. tropical land polar ratios), `analyze_spectral_and_locality(..., n_points=1024, k=10, local_km=500.0, far_km=2000.0, land_only=True, include_antarctica=False, seed=0)`, `geodesic_spline_density(..., n_transects=8, steps_per_transect=256, arc_km=2000.0, land_only=True, include_antarctica=False, seed=0)`, `analyze_alignment(..., n_points=1024, k_knn=10, k_imbalance=1, metric='cosine', land_only=True, include_antarctica=False, seed=0)`, and `analyze_multiscale(..., radii_km=(10.0, 100.0, 1000.0), n_centers=256, n_samples_per_disk=16, n_points=1024, lid_k=20, land_only=True, include_antarctica=False, seed=0)` (with every reference point, disk center, and within-disk sample filtered to land).
- **Full-globe-only metrics:** Ocean-dependent diagnostics (`spatial_adaptivity_index`, `l_95` / full-sphere SHT `lmax=48, oversample=2`, `global_lid_land_ocean_ratio`, `bits_per_harmonic_dof`, and full-globe pairwise alignment) are computed **exclusively** for the 8 `full_globe` models and left blank (`—`) for the 33 land-trained encoders.
- **Temporal convention:** `month=6` for `climplicit` (256-d monthly output across both PyTorch and ONNX evaluations) and `year=2020` for `mind`, `mind-3072`, `mind-head`, and `terranova-st`.
- **MPS & autograd coverage:** All 41 PyTorch encoders ran natively on MPS with zero CPU fallbacks. Double-backward `tangent_jacobian_autograd` succeeded on 40 of 41 encoders (`autograd_ok=True`); `terramind-base` is non-differentiable (`autograd_ok=False`) because its $0.25^\circ$ discrete coordinate tokenizer disconnects `(lon, lat)` from the ViT backbone.
- **Raw CSVs:** [`results/inr_metrics.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_metrics.csv), [`results/inr_quantization_drift.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_quantization_drift.csv), [`results/inr_multiscale_and_alignment.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_multiscale_and_alignment.csv), [`results/inr_alignment_pairwise.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_alignment_pairwise.csv) (`1,681` terrestrial `41 × 41` pairs + `64` full-globe `8 × 8` pairs), and [`results/inr_quantization_multiscale_alignment.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_quantization_multiscale_alignment.csv).

### Geometry, Spectral, Locality, and Spline Metrics (41 Models, Terrestrial Land, `device='mps'`)

| Model | Domain | Architecture | Lip. (med / km) | Land Grad p95/med | SAI* | Seam Jump | Polar Mag | AD-FD | $\ell_{95}$* | $\alpha$-ReQ | RankMe | Unif. | Geo kNN Recall | ReLU Cross / 1k km | Turning Pts / 1k km |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `climplicit` | land | Planar lon/lat + H-SIREN | 0.07234 | 3.54× | — | 24.16 | 2.09 | 0.0083 | — | 1.59 | 15.61 | -2.56 | 0.355 | — | 8.2 |
| `csp-fmow` | land | Multiscale sin/cos + GELU | 0.00049 | 1.46× | — | 1138.29 | 2.09 | 0.0062 | — | 2.95 | 3.74 | -0.01 | 0.769 | — | 0.4 |
| `csp-inat` | land | Multiscale sin/cos + ReLU | 0.00352 | 1.75× | — | 1845.68 | 1.26 | 0.0053 | — | 3.74 | 1.38 | -0.02 | 0.635 | 6.1 | 0.3 |
| `gair` | land | Multi-scale RFF + ReLU | 0.04038 | 1.23× | — | 7.57 | 0.94 | 0.5717 | — | 1.65 | 12.69 | -3.19 | 0.107 | 103,983.8 | 66.4 |
| `galileo-tiny` | land | 3D XYZ + ViT (EO FM) | 0.00222 | 3.12× | — | 1.00 | 0.15 | 0.0005 | — | 2.19 | 12.34 | -0.31 | 0.661 | — | 1.2 |
| `galileo-tiny-dec` | land | 3D XYZ + ViT Decoder (EO FM) | 0.00217 | 3.34× | — | 1.00 | 0.15 | 0.0017 | — | 2.24 | 11.58 | -0.10 | 0.572 | — | 1.2 |
| `geoclip` | land | Multi-scale RFF + ReLU | 0.01222 | 1.15× | — | 2.62 | 1.02 | 0.6406 | — | 1.25 | 152.26 | -3.26 | 0.490 | 99,676.9 | 73.0 |
| `geoclosp` | land | SH (L=10) + SIREN | 0.00098 | 2.22× | — | 1.00 | 0.85 | 0.0003 | — | 3.13 | 6.99 | -1.67 | 0.573 | — | 0.7 |
| `gtloc` | land | Multi-scale RFF + ReLU | 0.01652 | 1.13× | — | 4.00 | 1.05 | 0.6663 | — | 1.25 | 167.47 | -3.40 | 0.529 | 106,332.2 | 76.2 |
| `hydroloc` | land | Equal-Earth + ReSIREN | 0.09738 | 1.49× | — | 114.62 | 1.57 | 0.0010 | — | 1.46 | 150.60 | -3.69 | 0.813 | — | 1.8 |
| `le-sinr` | land | Sin/Cos + Residual ReLU | 0.01280 | 3.34× | — | 1.00 | 1.66 | 0.0364 | — | 2.00 | 22.27 | -2.04 | 0.712 | 213.2 | 4.8 |
| `mind` | land | Equal-Earth + ReSIREN | 0.20091 | 1.95× | — | 27.97 | 1.82 | 0.0296 | — | 1.14 | 33.77 | -3.28 | 0.652 | — | 14.5 |
| `mind-3072` | land | Equal-Earth + ReSIREN | 2.10665 | 1.46× | — | 24.78 | 1.73 | 0.0432 | — | 0.89 | 594.18 | -3.95 | 0.793 | — | 16.5 |
| `mind-head` | land | Equal-Earth + ReSIREN | 0.34553 | 2.49× | — | 22.83 | 1.62 | 0.0342 | — | 1.59 | 21.65 | -3.13 | 0.390 | — | 17.2 |
| `nerf` | globe | Analytic NeRF PE | 0.36030 | 1.10× | 1.01 | 1.00 | 1.03 | 0.9918 | 46 | 0.38 | 88.40 | -3.87 | 0.177 | — | 29.6 |
| `nerf-earth` | land | Spherical Hash Grid + SIREN | 0.01102 | 2.41× | — | 0.98 | 0.68 | 0.7146 | — | 2.05 | 44.37 | -0.97 | 0.478 | — | 68.3 |
| `nerf-earth-hashgrid-depth4` | land | Spherical Hash Grid + SIREN | 0.00172 | 3.14× | — | 0.96 | 1.16 | 0.1286 | — | 2.49 | 16.56 | -2.61 | 0.804 | — | 22.7 |
| `nerf-earth-smooth-global` | land | Spherical Hash Grid + SIREN | 0.00216 | 1.80× | — | 0.85 | 1.05 | 0.1551 | — | 2.40 | 9.49 | -2.08 | 0.777 | — | 23.9 |
| `osmgraphclip` | land | SH (L=40) + SIREN | 0.19481 | 1.36× | — | 1.00 | 0.84 | 0.0027 | — | 2.90 | 15.92 | -3.19 | 0.477 | — | 4.4 |
| `osmgraphclip-a-l10` | land | SH (L=10) + SIREN | 0.05930 | 1.37× | — | 1.00 | 0.88 | 0.0003 | — | 2.75 | 15.88 | -3.23 | 0.837 | — | 0.7 |
| `osmgraphclip-a-l40` | land | SH (L=40) + SIREN | 0.21868 | 1.40× | — | 1.00 | 1.20 | 0.0013 | — | 2.19 | 20.46 | -3.56 | 0.510 | — | 2.8 |
| `osmgraphclip-ms-l10` | land | SH (L=10) + SIREN | 0.04044 | 1.64× | — | 1.00 | 0.81 | 0.0003 | — | 2.27 | 16.92 | -2.99 | 0.775 | — | 0.8 |
| `rff3072` | globe | Analytic multi-scale RFF | 0.56128 | 1.01× | 1.00 | 1.00 | 1.00 | 0.0412 | 42 | 1.05 | 411.21 | -3.76 | 0.935 | — | 2.3 |
| `satclip` | land | SH (L=40) + SIREN | 0.13753 | 1.64× | — | 1.00 | 1.05 | 0.0011 | — | 2.49 | 28.60 | -3.46 | 0.455 | — | 2.5 |
| `satclip-resnet18-l10` | land | SH (L=10) + SIREN | 0.03525 | 1.57× | — | 1.00 | 0.78 | 0.0003 | — | 2.18 | 22.64 | -2.87 | 0.764 | — | 0.7 |
| `satclip-resnet18-l40` | land | SH (L=40) + SIREN | 0.12350 | 1.65× | — | 1.00 | 1.05 | 0.0009 | — | 2.33 | 33.11 | -3.51 | 0.462 | — | 2.2 |
| `satclip-resnet50-l10` | land | SH (L=10) + SIREN | 0.03413 | 1.44× | — | 1.00 | 0.92 | 0.0003 | — | 2.18 | 28.67 | -3.00 | 0.786 | — | 0.7 |
| `satclip-resnet50-l40` | land | SH (L=40) + SIREN | 0.13223 | 1.58× | — | 1.00 | 1.13 | 0.0009 | — | 2.47 | 35.79 | -3.58 | 0.477 | — | 2.2 |
| `satclip-vit16-l10` | land | SH (L=10) + SIREN | 0.03793 | 1.60× | — | 1.00 | 0.69 | 0.0003 | — | 2.27 | 19.58 | -2.79 | 0.743 | — | 0.7 |
| `sh40` | globe | Analytic SH (L=40) | 0.04104 | 1.09× | 0.99 | 1.00 | 1.26 | 0.0004 | 39 | 0.94 | 427.53 | -3.93 | 0.489 | — | 1.1 |
| `sincos` | globe | Analytic planar sin/cos | 0.00019 | 1.95× | 0.93 | 1.00 | 4.77 | 0.0001 | 3 | 2.21 | 2.94 | -1.36 | 0.909 | — | 0.1 |
| `sinr` | land | Sin/Cos + Residual ReLU | 0.01038 | 3.91× | — | 1.00 | 1.26 | 0.0364 | — | 1.78 | 21.60 | -2.45 | 0.680 | 166.0 | 0.8 |
| `sled` | land | Multi-scale RFF + ReLU | 0.03483 | 3.15× | — | 73.51 | 2.22 | 0.0596 | — | 2.11 | 33.61 | -2.30 | 0.421 | 3,113.0 | 7.2 |
| `sled-s2` | land | Multi-scale RFF + ReLU | 0.04140 | 3.08× | — | 63.72 | 2.42 | 0.0637 | — | 2.00 | 37.46 | -2.65 | 0.436 | 3,388.6 | 7.4 |
| `spherical-harmonics` | globe | Analytic SH (L=3) | 0.00034 | 1.00× | 1.00 | 1.00 | 1.00 | 0.0001 | 3 | 1.63 | 9.67 | -2.39 | 1.000 | — | 0.1 |
| `taxabind` | land | Multi-scale RFF + ReLU | 0.00834 | 1.20× | — | 2.32 | 1.03 | 0.6728 | — | 1.48 | 73.56 | -2.81 | 0.375 | 86,713.8 | 76.1 |
| `terramind-base` | land | 0.25-deg Tokenized ViT (EO FM) | 0.01491 | 2.11× | — | 0.28 | 1.01 | — | — | 2.34 | 3.37 | -0.00 | 0.111 | — | 23.8 |
| `terranova` | globe | WIRE-UNet + Hash Grid | 0.24112 | 1.98× | 3.84 | 0.80 | 1.50 | 0.2461 | 38 | 0.60 | 46.64 | -3.75 | 0.458 | — | 32.5 |
| `terranova-st` | globe | WIRE-UNet + Hash Grid + ST Cross-Attn | 0.19510 | 1.93× | 3.52 | 0.79 | 1.49 | 0.2429 | 38 | 0.61 | 45.74 | -3.57 | 0.521 | — | 32.0 |
| `tte` | land | Spherical Voronoi + Register Attn | 0.00338 | 2.79× | — | 1.01 | 1.31 | 0.0483 | — | 2.03 | 64.65 | -3.53 | 0.577 | 819.3 | 5.1 |
| `xyz` | globe | Analytic 3D unit vector | 0.00016 | 1.00× | 1.00 | 1.00 | 1.00 | 0.0001 | 1 | 0.68 | 2.86 | -1.60 | 1.000 | — | 0.0 |

*`SAI*` (land/ocean Lipschitz ratio) and $\ell_{95}$* (full-sphere SHT) are reported exclusively for the 8 literal full-globe models.

### ONNX Quantization Drift & Rate-Resolution (31 Presets, Terrestrial Land, `device='cpu'`)

#### Median Drift by Quantization Tier (Non-Reference Rows, Terrestrial Land)

| Precision | Presets | Median Compression | Median Cosine Mean | Median Cosine $p_{05}$ | Median Rel. $L_2$ Err | Median Linear CKA | Median Land kNN@10 | Median Bits / Cell |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | 27 | 1.83× | 1.000000 | 1.000000 | 0.00036 | 1.000000 | 0.9996 | 96,420 |
| `int8` | 27 | 2.94× | 0.999974 | 0.999951 | 0.00676 | 0.999989 | 0.9953 | 69,647 |
| `int4` | 29 | 3.82× | 0.995652 | 0.992403 | 0.08936 | 0.997974 | 0.9520 | 56,587 |

#### Per-Preset Quantization Drift & Rate-Resolution (31 ONNX Presets, Terrestrial Land)

| Model | Ref | Ref (MiB) | INT4 (MiB) | INT4 Comp. | INT8 Rel. $L_2$ | INT8 kNN@10 | INT4 Cos Mean | INT4 Cos $p_{05}$ | INT4 Rel. $L_2$ | INT4 CKA | INT4 kNN@10 | Ref Bits / Cell | INT4 Bits / Cell |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `climplicit` | `fp32` | 15.65 | 2.62 | 5.98× | 0.01877 | 0.972 | 0.957841 | 0.900136 | 0.24762 | 0.983793 | 0.693 | 266,364 | 44,531 |
| `csp-fmow` | `fp32` | 0.81 | 0.17 | 4.82× | 0.00322 | 0.995 | 0.997026 | 0.996577 | 0.07721 | 0.992428 | 0.969 | 138,478 | 28,739 |
| `csp-inat` | `fp32` | 0.79 | 0.15 | 5.15× | 0.00345 | 0.984 | 0.999757 | 0.999465 | 0.04234 | 0.994410 | 0.867 | 149,968 | 29,114 |
| `gair` | `fp32` | 39.20 | 6.40 | 6.13× | 0.00782 | 0.987 | 0.990079 | 0.982736 | 0.11036 | 0.999843 | 0.863 | 3,085,954 | 503,827 |
| `geoclip` | `fp32` | 36.20 | 5.92 | 6.11× | 0.01202 | 0.994 | 0.984588 | 0.978166 | 0.17444 | 0.993586 | 0.888 | 36,040 | 5,895 |
| `geoclosp` | `fp32` | 2.42 | 0.63 | 3.82× | 0.00676 | 0.992 | 0.995190 | 0.987730 | 0.09253 | 0.995633 | 0.917 | 165,493 | 43,291 |
| `gtloc` | `fp32` | 36.19 | 5.92 | 6.11× | 0.01310 | 0.992 | 0.981878 | 0.972625 | 0.18588 | 0.992523 | 0.879 | 59,108 | 9,671 |
| `hydroloc` | `fp32` | 4.07 | 0.70 | 5.83× | 0.01501 | 0.996 | 0.978038 | 0.973521 | 0.20927 | 0.994647 | 0.968 | 89,413 | 15,348 |
| `le-sinr` | `fp32` | 2.33 | 0.42 | 5.53× | 0.01656 | 0.988 | 0.976248 | 0.938357 | 0.20978 | 0.980463 | 0.878 | 270,637 | 48,907 |
| `mind` | `int8` | 112.49 | 69.46 | 1.62× | — | — | 0.990547 | 0.982701 | 0.13160 | 0.994138 | 0.944 | 5,550,781 | 3,427,410 |
| `mind-3072` | `int8` | 112.49 | 69.46 | 1.62× | — | — | 0.929408 | 0.908032 | 0.37215 | 0.990210 | 0.907 | 245,775 | 151,758 |
| `nerf-earth` | `fp32` | 4306.15 | 611.47 | 7.04× | 0.00961 | 0.988 | 0.999163 | 0.998189 | 0.03921 | 0.998411 | 0.952 | 92,727,602 | 13,167,283 |
| `nerf-earth-hashgrid-depth4` | `fp32` | 7.36 | 1.84 | 4.00× | 0.02430 | 0.997 | 0.928913 | 0.754360 | 0.34666 | 0.980687 | 0.960 | 893,319 | 223,299 |
| `nerf-earth-smooth-global` | `fp32` | 6.36 | 1.68 | 3.79× | 0.01263 | 0.997 | 0.978565 | 0.948397 | 0.19949 | 0.999203 | 0.978 | 910,091 | 239,887 |
| `osmgraphclip` | `fp32` | 5.98 | 4.51 | 1.33× | 0.00193 | 0.998 | 0.999666 | 0.999580 | 0.02582 | 0.999893 | 0.986 | 91,208 | 68,710 |
| `osmgraphclip-a-l10` | `fp32` | 2.04 | 0.73 | 2.81× | 0.00206 | 0.999 | 0.999601 | 0.999493 | 0.02830 | 0.999858 | 0.991 | 152,364 | 54,216 |
| `osmgraphclip-a-l40` | `fp32` | 5.98 | 4.51 | 1.33× | 0.00152 | 0.999 | 0.999781 | 0.999741 | 0.02095 | 0.999900 | 0.983 | 54,884 | 41,346 |
| `osmgraphclip-ms-l10` | `fp32` | 2.04 | 0.73 | 2.81× | 0.00276 | 0.999 | 0.999263 | 0.999098 | 0.03834 | 0.999845 | 0.994 | 152,648 | 54,317 |
| `satclip` | `fp32` | 5.96 | 4.48 | 1.33× | 0.00225 | 0.998 | 0.999468 | 0.999371 | 0.03264 | 0.999843 | 0.984 | 57,580 | 43,324 |
| `satclip-resnet18-l10` | `fp32` | 2.04 | 0.72 | 2.82× | 0.00323 | 1.000 | 0.998922 | 0.998644 | 0.04620 | 0.999825 | 0.991 | 162,973 | 57,701 |
| `satclip-resnet18-l40` | `fp32` | 5.96 | 4.48 | 1.33× | 0.00238 | 0.999 | 0.999383 | 0.999260 | 0.03512 | 0.999794 | 0.988 | 58,244 | 43,823 |
| `satclip-resnet50-l10` | `fp32` | 2.04 | 0.72 | 2.82× | 0.00337 | 1.000 | 0.998823 | 0.998603 | 0.04845 | 0.999763 | 0.992 | 159,827 | 56,587 |
| `satclip-resnet50-l40` | `fp32` | 5.96 | 4.48 | 1.33× | 0.00230 | 0.999 | 0.999433 | 0.999332 | 0.03365 | 0.999782 | 0.984 | 57,654 | 43,380 |
| `satclip-vit16-l10` | `fp32` | 2.04 | 0.72 | 2.82× | 0.00287 | 1.000 | 0.999112 | 0.998884 | 0.04200 | 0.999832 | 0.990 | 168,659 | 59,714 |
| `sinr` | `fp32` | 2.08 | 0.38 | 5.48× | 0.01726 | 0.983 | 0.962434 | 0.899535 | 0.25150 | 0.992443 | 0.844 | 318,039 | 57,997 |
| `sled` | `fp32` | 54.16 | 8.78 | 6.17× | 0.00668 | 0.992 | 0.996199 | 0.993466 | 0.08426 | 0.997974 | 0.927 | 803,233 | 130,215 |
| `sled-s2` | `fp32` | 54.16 | 8.78 | 6.17× | 0.00717 | 0.993 | 0.995652 | 0.992403 | 0.08936 | 0.998592 | 0.931 | 966,694 | 156,715 |
| `taxabind` | `fp32` | 36.20 | 5.92 | 6.11× | 0.01188 | 0.987 | 0.984518 | 0.972261 | 0.16747 | 0.991989 | 0.860 | 585,534 | 95,770 |
| `terranova` | `fp32` | 193.15 | — | — | — | — | — | — | — | — | — | 1,052,365 | — |
| `terranova-st` | `fp32` | 589.33 | — | — | — | — | — | — | — | — | — | 4,240,075 | — |
| `tte` | `fp32` | 13.14 | 7.37 | 1.78× | 0.01980 | 0.993 | 0.967524 | 0.950509 | 0.25255 | 0.991789 | 0.921 | 179,151 | 100,437 |

### Cross-Model Alignment, Information Imbalance, Multi-Scale Local Dimensionality, and Pointwise LID (41 Models, Terrestrial Land, `device='mps'`)

Mean CKA and Mutual $k$-NN columns average pairwise terrestrial alignment against all other *learned* encoders (`35` trained models excluding the 6 analytic baselines). Every point, disk center, and within-disk sample lies strictly on ice-free terrestrial land.

| Model | Domain | Architecture | Land $\Delta(e\to g)$ | Land $\Delta(g\to e)$ | Land Asym | Land CKA (mean) | Land mKNN (mean) | Land LID (med) | Land LID p90/p10 | Global LID L/O* | Land WVF 10/100/1k km | Land Local eRank 10/100/1k km | Const Disk 10km |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `climplicit` | land | Planar lon/lat + H-SIREN | 0.167 | 0.096 | +0.072 | 0.280 | 0.307 | 12.12 | 3.73 | — | 0.003 / 0.097 / 0.463 | 1.7 / 3.0 / 7.0 | 0% |
| `csp-fmow` | land | Multiscale sin/cos + GELU | 0.003 | 0.005 | -0.002 | 0.279 | 0.546 | 2.11 | 1.66 | — | 0.000 / 0.005 / 0.054 | 1.5 / 1.5 / 1.6 | 0% |
| `csp-inat` | land | Multiscale sin/cos + ReLU | 0.005 | 0.006 | -0.001 | 0.249 | 0.462 | 2.05 | 2.08 | — | 0.000 / 0.002 / 0.028 | 1.2 / 1.2 / 1.2 | 0% |
| `gair` | land | Multi-scale RFF + ReLU | 0.500 | 0.470 | +0.031 | 0.129 | 0.089 | 27.72 | 4.07 | — | 0.124 / 0.250 / 0.362 | 4.7 / 12.6 / 12.9 | 0% |
| `galileo-tiny` | land | 3D XYZ + ViT (EO FM) | 0.008 | 0.007 | +0.001 | 0.487 | 0.522 | 2.75 | 2.99 | — | 0.000 / 0.007 / 0.227 | 1.5 / 1.6 / 2.6 | 0% |
| `galileo-tiny-dec` | land | 3D XYZ + ViT Decoder (EO FM) | 0.016 | 0.014 | +0.003 | 0.469 | 0.469 | 3.11 | 3.24 | — | 0.000 / 0.009 / 0.265 | 1.4 / 1.5 / 2.5 | 0% |
| `geoclip` | land | Multi-scale RFF + ReLU | 0.018 | 0.015 | +0.003 | 0.512 | 0.408 | 22.77 | 2.22 | — | 0.152 / 0.360 / 0.647 | 5.8 / 11.9 / 13.1 | 0% |
| `geoclosp` | land | SH (L=10) + SIREN | 0.015 | 0.009 | +0.006 | 0.280 | 0.455 | 3.19 | 2.82 | — | 0.000 / 0.007 / 0.341 | 1.5 / 1.5 / 2.3 | 0% |
| `gtloc` | land | Multi-scale RFF + ReLU | 0.023 | 0.018 | +0.006 | 0.467 | 0.435 | 24.90 | 3.61 | — | 0.145 / 0.343 / 0.663 | 6.3 / 11.5 / 12.9 | 0% |
| `hydroloc` | land | Equal-Earth + ReSIREN | 0.004 | 0.003 | +0.001 | 0.431 | 0.540 | 4.69 | 2.25 | — | 0.000 / 0.031 / 0.505 | 1.8 / 2.1 / 6.6 | 0% |
| `le-sinr` | land | Sin/Cos + Residual ReLU | 0.005 | 0.006 | -0.001 | 0.529 | 0.552 | 2.59 | 2.48 | — | 0.000 / 0.008 / 0.183 | 1.5 / 1.8 / 3.2 | 0% |
| `mind` | land | Equal-Earth + ReSIREN | 0.007 | 0.007 | +0.000 | 0.563 | 0.544 | 4.13 | 2.43 | — | 0.001 / 0.042 / 0.302 | 1.9 / 4.4 / 5.3 | 0% |
| `mind-3072` | land | Equal-Earth + ReSIREN | 0.003 | 0.003 | -0.000 | 0.465 | 0.576 | 16.54 | 3.83 | — | 0.010 / 0.243 / 0.784 | 2.0 / 5.6 / 12.0 | 0% |
| `mind-head` | land | Equal-Earth + ReSIREN | 0.085 | 0.039 | +0.046 | 0.480 | 0.363 | 5.72 | 2.76 | — | 0.004 / 0.092 / 0.399 | 1.9 / 3.8 / 5.1 | 0% |
| `nerf` | globe | Analytic NeRF PE | 0.403 | 0.080 | +0.323 | 0.226 | 0.142 | 29.78 | 1.78 | 0.98 | 0.433 / 0.642 / 0.843 | 11.8 / 12.9 / 13.5 | 0% |
| `nerf-earth` | land | Spherical Hash Grid + SIREN | 0.014 | 0.047 | -0.033 | 0.416 | 0.409 | 6.75 | 3.64 | — | 0.063 / 0.189 / 0.515 | 2.9 / 5.0 / 7.0 | 0% |
| `nerf-earth-hashgrid-depth4` | land | Spherical Hash Grid + SIREN | 0.004 | 0.004 | -0.001 | 0.448 | 0.541 | 2.45 | 2.19 | — | 0.000 / 0.010 / 0.157 | 1.8 / 3.0 / 2.8 | 0% |
| `nerf-earth-smooth-global` | land | Spherical Hash Grid + SIREN | 0.004 | 0.004 | -0.001 | 0.449 | 0.556 | 3.12 | 1.99 | — | 0.000 / 0.007 / 0.085 | 2.0 / 4.0 / 4.0 | 0% |
| `osmgraphclip` | land | SH (L=40) + SIREN | 0.027 | 0.015 | +0.012 | 0.363 | 0.390 | 7.05 | 2.30 | — | 0.001 / 0.056 / 0.416 | 1.8 / 2.6 / 6.7 | 0% |
| `osmgraphclip-a-l10` | land | SH (L=10) + SIREN | 0.003 | 0.003 | +0.000 | 0.434 | 0.563 | 2.64 | 1.86 | — | 0.000 / 0.004 / 0.254 | 1.9 / 1.9 / 3.1 | 0% |
| `osmgraphclip-a-l40` | land | SH (L=40) + SIREN | 0.023 | 0.009 | +0.014 | 0.261 | 0.396 | 7.66 | 2.36 | — | 0.001 / 0.045 / 0.574 | 1.8 / 2.2 / 6.5 | 0% |
| `osmgraphclip-ms-l10` | land | SH (L=10) + SIREN | 0.003 | 0.003 | +0.000 | 0.443 | 0.561 | 2.77 | 2.09 | — | 0.000 / 0.005 / 0.235 | 1.8 / 1.8 / 3.2 | 0% |
| `rff3072` | globe | Analytic multi-scale RFF | 0.002 | 0.002 | -0.000 | 0.476 | 0.564 | 14.11 | 1.67 | 1.00 | 0.011 / 0.249 / 0.659 | 2.2 / 7.1 / 12.5 | 0% |
| `satclip` | land | SH (L=40) + SIREN | 0.034 | 0.018 | +0.016 | 0.433 | 0.429 | 6.67 | 2.59 | — | 0.000 / 0.040 / 0.565 | 1.8 / 2.1 / 6.0 | 0% |
| `satclip-resnet18-l10` | land | SH (L=10) + SIREN | 0.004 | 0.003 | +0.000 | 0.542 | 0.574 | 2.71 | 1.99 | — | 0.000 / 0.005 / 0.245 | 1.7 / 1.7 / 3.0 | 0% |
| `satclip-resnet18-l40` | land | SH (L=40) + SIREN | 0.032 | 0.015 | +0.018 | 0.429 | 0.428 | 6.68 | 2.60 | — | 0.000 / 0.039 / 0.577 | 1.7 / 2.0 / 5.9 | 0% |
| `satclip-resnet50-l10` | land | SH (L=10) + SIREN | 0.003 | 0.003 | +0.000 | 0.544 | 0.581 | 2.61 | 1.81 | — | 0.000 / 0.005 / 0.259 | 1.7 / 1.7 / 3.0 | 0% |
| `satclip-resnet50-l40` | land | SH (L=40) + SIREN | 0.029 | 0.014 | +0.015 | 0.418 | 0.443 | 6.53 | 2.68 | — | 0.000 / 0.037 / 0.587 | 1.8 / 2.0 / 5.9 | 0% |
| `satclip-vit16-l10` | land | SH (L=10) + SIREN | 0.004 | 0.004 | +0.000 | 0.542 | 0.568 | 2.69 | 1.97 | — | 0.000 / 0.004 / 0.236 | 1.7 / 1.7 / 2.8 | 0% |
| `sh40` | globe | Analytic SH (L=40) | 0.003 | 0.010 | -0.007 | 0.256 | 0.383 | 12.94 | 3.95 | 1.00 | 0.000 / 0.047 / 0.857 | 1.9 / 2.1 / 7.6 | 0% |
| `sincos` | globe | Analytic planar sin/cos | 0.002 | 0.002 | -0.000 | 0.289 | 0.545 | 2.06 | 1.65 | 0.98 | 0.000 / 0.000 / 0.016 | 1.9 / 1.9 / 1.8 | 0% |
| `sinr` | land | Sin/Cos + Residual ReLU | 0.005 | 0.006 | -0.000 | 0.412 | 0.535 | 2.75 | 3.26 | — | 0.000 / 0.014 / 0.216 | 1.4 / 1.6 / 3.1 | 0% |
| `sled` | land | Multi-scale RFF + ReLU | 0.060 | 0.077 | -0.017 | 0.176 | 0.314 | 7.35 | 3.84 | — | 0.001 / 0.048 / 0.540 | 1.7 / 2.1 / 5.2 | 0% |
| `sled-s2` | land | Multi-scale RFF + ReLU | 0.055 | 0.082 | -0.027 | 0.187 | 0.319 | 7.97 | 5.21 | — | 0.001 / 0.045 / 0.518 | 1.7 / 2.1 / 5.2 | 0% |
| `spherical-harmonics` | globe | Analytic SH (L=3) | 0.002 | 0.002 | +0.000 | 0.413 | 0.571 | 2.09 | 1.61 | 0.99 | 0.000 / 0.001 / 0.045 | 1.9 / 1.9 / 2.0 | 0% |
| `taxabind` | land | Multi-scale RFF + ReLU | 0.045 | 0.053 | -0.008 | 0.408 | 0.321 | 18.83 | 2.42 | — | 0.121 / 0.301 / 0.603 | 6.2 / 10.3 / 11.4 | 0% |
| `terramind-base` | land | 0.25-deg Tokenized ViT (EO FM) | 0.488 | 0.302 | +0.186 | 0.114 | 0.104 | 6.16 | 2.30 | — | 0.023 / 0.162 / 0.621 | 1.1 / 2.6 / 2.6 | 8.2% |
| `terranova` | globe | WIRE-UNet + Hash Grid | 0.074 | 0.016 | +0.058 | 0.272 | 0.396 | 13.07 | 2.22 | 1.90 | 0.014 / 0.189 / 0.725 | 2.0 / 4.6 / 9.2 | 0% |
| `terranova-st` | globe | WIRE-UNet + Hash Grid + ST Cross-Attn | 0.044 | 0.008 | +0.035 | 0.288 | 0.438 | 11.63 | 2.24 | 1.81 | 0.010 / 0.151 / 0.696 | 2.0 / 4.6 / 8.9 | 0% |
| `tte` | land | Spherical Voronoi + Register Attn | 0.010 | 0.015 | -0.005 | 0.438 | 0.500 | 5.57 | 3.59 | — | 0.001 / 0.046 / 0.582 | 1.6 / 1.9 / 5.7 | 0% |
| `xyz` | globe | Analytic 3D unit vector | 0.002 | 0.002 | +0.000 | 0.307 | 0.571 | 2.07 | 1.61 | 0.99 | 0.000 / 0.000 / 0.013 | 1.9 / 1.9 / 1.9 | 0% |

*`Global LID L/O*` is populated exclusively for the 8 literal full-globe models.

### Quantized ONNX Alignment & Multi-Scale Shift (31 Presets, Terrestrial Land, `device='cpu'`)

| Precision | Presets | Median Land CKA | Min Land CKA | Median Land mKNN | Min Land mKNN | Median $\Delta(q\to r)$ | Max $\Delta(q\to r)$ | Median $|\Delta\text{LID}|/\text{LID}$ | Median $|\Delta\text{lER}_{10}|/\text{lER}_{10}$ | Max $|\Delta\text{lER}_{10}|/\text{lER}_{10}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | 27 | 1.00000 | 1.0000 | 0.9997 | 0.994 | 0.00196 | 0.0020 | 0.02% | 1.19% | **321.9%** |
| `int8` | 27 | 0.99999 | 0.9999 | 0.9961 | 0.969 | 0.00196 | 0.0020 | 0.11% | 0.03% | 0.6% |
| `int4` | 29 | 0.99819 | 0.9768 | 0.9453 | 0.675 | 0.00208 | 0.0087 | 0.57% | 0.27% | 2.1% |

### Key Takeaways

- **Removing open-ocean coordinates eliminates severe out-of-distribution distortion on land-trained encoders.** Because 33 of 35 pretrained encoders were trained on terrestrial land, evaluating on the full sphere (71% ocean) previously suppressed `geo_knn_recall` by 2–3× (`satclip` `0.187 -> 0.455`, `osmgraphclip` `0.186 -> 0.477`, `climplicit` `0.201 -> 0.355`), suppressed `RankMe` by 2–4× (`nerf-earth` `11.9 -> 44.4`, `sinr` `5.1 -> 21.6`, `le-sinr` `10.0 -> 22.3`, `taxabind` `17.6 -> 73.6`), and created an ocean-only non-monotone local-rank artifact on `nerf-earth` (`4.0 -> 3.1 -> 3.3` globally vs. cleanly monotone `2.9 -> 5.0 -> 7.0` strictly on land). Ocean-dependent full-sphere diagnostics (`SAI`, SHT $\ell_{95}$, `Global LID L/O`) are therefore reported exclusively for the 8 literal full-globe models (6 analytic bases + `terranova`, `terranova-st`).
- **Terrestrial topology defects and intra-land gradient adaptivity separate architectures cleanly without water.** Evaluated strictly on land crossing $\pm 180^\circ$ (Chukotka, `65.1°N–71.5°N`), native spherical encoders remain seamless (`0.98–1.01×`), whereas non-wrapping planar and Equal-Earth projections still tear severely (`csp-inat` `1,846×`, `csp-fmow` `1,138×`, `hydroloc` `114.6×`, `sled` `73.5×`, `sled-s2` `63.7×`, `mind` `28.0×`, `climplicit` `24.2×`). Between Arctic land ($\ge 75^\circ$) and tropical land ($\le 30^\circ$), planar encodings stretch east-west (`sincos` `4.77×`, `sled-s2` `2.42×`, `sled` `2.22×`, `climplicit`/`csp-fmow` `2.09×`), while EO ViTs `galileo-tiny` and `galileo-tiny-dec` attenuate high-Arctic sensitivity to `0.15×`. Within land, `local_lipschitz_p95 / median` reveals strong terrestrial hotspot concentration in `sinr` (`3.91×`), `climplicit` (`3.54×`), `le-sinr` (`3.34×`), `galileo-tiny-dec` (`3.34×`), `sled` (`3.15×`), `nerf-earth-hashgrid-depth4` (`3.14×`), and `tte` (`2.79×`) versus uniform analytic baselines (`1.00–1.09×`), while full-globe `terranova` (`3.84×`) and `terranova-st` (`3.52×`) also concentrate sensitivity on land relative to ocean (`SAI`).
- **Derivative smoothness, cone collapse, and geodesic spline density on land.** At comparable terrestrial resolution (`half_sill_km` `300–650 km`), $C^\infty$-smooth SH+SIREN (`satclip` `0.0011`, `osmgraphclip-a-l40` `0.0013`) and `hydroloc` (`0.0010`) keep `ad_fd_discrepancy` 200×–700× cleaner than hash-grid/WIRE hybrids (`terranova*` `0.243–0.246`, `nerf-earth` `0.715`) and multi-scale RFFs (`gair` `0.572`, `geoclip` `0.641`, `gtloc` `0.666`, `taxabind` `0.673`, `nerf` `0.992`). Pure-land 2,000 km transects expose a four-order-of-magnitude spread in CPWL ReLU crossings (`csp-inat` `6.1`, `sinr` `166`, `le-sinr` `213`, `tte` `819`, `sled*` `3,113–3,389`, `taxabind` `86,714`, `geoclip` `99,677`, `gair` `103,984`, `gtloc` `106,332` per 1,000 km). Strictly on land, `mind-3072` (`RankMe = 594.2`, `unif = -3.95`, $\alpha = 0.89$, `sidelobe = 0.079`, `recall = 0.793`), `hydroloc` (`150.6`, `-3.69`, `0.813`), `gtloc` (`167.5`, `-3.40`), and `geoclip` (`152.3`, `-3.26`) lead full-rank capacity, whereas `terramind-base` (`unif = -0.005`, `RankMe = 3.37`, `recall = 0.111`), `csp-fmow` (`-0.009`, `3.74`), `csp-inat` (`-0.017`, `1.38`), and `galileo-tiny*` (`-0.10` to `-0.31`) remain cone-collapsed even strictly on land.
- **Terrestrial Platonic convergence and directional Information Imbalance.** Across all 595 learned terrestrial model pairs, median `Land Linear CKA` is `0.386` (same-family median `0.42`, cross-architecture median `0.37`) and median `Land mKNN@10` is `0.455` (same-family `0.50`, cross-architecture `0.44`), with top cross-architecture/cross-modality pairs reaching `CKA = 0.75–0.80` (`le-sinr` ↔ `mind` `0.795`, `mind` ↔ `satclip-resnet18-l10` `0.791`, `satclip` ↔ `tte` `0.790`, `geoclip` ↔ `mind` `0.780`, `galileo-tiny` ↔ `satclip-resnet18-l10` `0.766`, `le-sinr` ↔ `nerf-earth-smooth-global` `0.754`). Directional terrestrial Information Imbalance cleanly partitions bijective coordinate maps (`xyz`, `satclip-l10`, `mind`, `hydroloc`, `galileo-tiny`: both $\le 0.008$), smooth semantic/periodic aliasers (`nerf` `+0.323`, `terramind-base` `+0.186`, `climplicit` `+0.072`, `terranova` `+0.058`, `mind-head` `+0.046` vs. `mind` `0.000`), rough yet location-injective encoders (`nerf-earth` `-0.033`, `sled-s2` `-0.027`, `sled` `-0.017`), and collapsed/tokenized encoders (`gair` `0.500/0.470`, `terramind-base` `0.488/0.302`).
- **Within-land Pointwise LID heterogeneity, multi-scale local rank, and FP16 micro-staircasing.** Evaluated strictly on land, pointwise LID separates uniform low-D sheets (`xyz`, `spherical-harmonics`, `csp-fmow`, `satclip-l10`: `LID = 2.1–2.7`, `p90/p10 = 1.61–1.99×`) from strongly heterogeneous terrestrial capacity allocators (`sled-s2` `5.21×`, `gair` `4.07×`, `sled` `3.84×`, `mind-3072` `3.83×`, `climplicit` `3.73×`, `nerf-earth` `3.64×`, `gtloc` `3.61×`, `tte` `3.59×`) and uniformly folded high-D sheets (`nerf` `29.8` at `1.78×`, `geoclip` `22.8` at `2.22×`). Across terrestrial disks (`10 -> 100 -> 1,000 km`), `within_variance_fraction` grows monotonically across all 41 models; `terramind-base` is uniquely flagged by `8.2%` constant 10 km land disks (`local_erank_10km = 1.1`); `nerf-earth` is cleanly monotone on land (`2.9 -> 5.0 -> 7.0`); and high-frequency RFF/PE encoders already fold into `4.7–11.8` dims inside 10 km (`nerf` `11.8`, `gtloc` `6.3`, `taxabind` `6.2`, `geoclip` `5.8`, `gair` `4.7`). On land-only ONNX quantization (`114` rows), weight-only `INT8` (`2.94×` smaller) stays inside the safe zone on every preset (`Land CKA >= 0.9999`, `Land mKNN >= 0.969`, `|ΔlER_10| <= 0.6%`); `INT4` (`3.82×` smaller) keeps 10 km rank smooth (`<= 2.1%` shift) while drifting macro land neighborhoods most on `climplicit` (`mKNN = 0.675`, `kNN@10 = 0.693`) and `sinr` (`0.826`); and **FP16** activation rounding (`ULP ≈ 1.1e-3`) inflates 10 km terrestrial local rank by **`+321.9%` (`1.54 -> 6.48`, `4.2×`) on `csp-fmow`** and **`+260.7%` (`1.21 -> 4.36`, `3.6×`) on `csp-inat`** despite `Land CKA = 1.00000`. On rate-resolution efficiency (`bits_per_resolved_cell`), `geoclip` INT4 (`5.92 MiB`, `139 km`, `5,895 bits/cell`) and `hydroloc` INT4 (`0.70 MiB`, `652 km`, `15,348 bits/cell`) dominate the compact Pareto frontier.

---

## References

- **Agrawal et al. (NeurIPS 2022).** Kumar Krishna Agrawal, Arnab Kumar Mondal, Arna Ghosh, and Blake Richards. *$\alpha$-ReQ: Assessing Representation Quality in Self-Supervised Learning by Measuring Eigenspectrum Decay*. Advances in Neural Information Processing Systems (NeurIPS), 2022.
- **Analytic-Splatting (ECCV 2024 Oral).** Zhihao Liang, Qi Zhang, Wenbo Hu, Ying Feng, Lei Zhu, and Kui Jia. *Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration*. European Conference on Computer Vision (ECCV), 2024.
- **BACON (CVPR 2022).** David B. Lindell, Dave Van Veen, Jeong Joon Park, and Gordon Wetzstein. *BACON: Band-limited Coordinate Networks for Multiscale Scene Representation*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.
- **Chetan et al. (CVPR 2025).** Aditya Chetan, Guandao Yang, Zichen Wang, Steve Marschner, and Bharath Hariharan. *Accurate Differential Operators for Hybrid Neural Fields*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025.
- **FINER (CVPR 2024).** Zhen Liu, Hao Zhu, Qi Zhang, Jingde Fu, Weibing Deng, Zhan Ma, Yanwen Guo, and Xun Cao. *FINER: Flexible Spectral-bias Tuning in Implicit NEural Representation by Variable-periodic Activation Functions*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.
- **FLAIR (CVPR 2026 Findings).** Sukhun Ko, Seokhyun Youn, Dahyeon Kye, Kyle Min, Chanho Eom, and Jihyong Oh. *FLAIR: Frequency- and Locality-Aware Implicit Neural Representations*. CVPR Findings, 2026 (`arXiv:2508.13544`).
- **Garrido et al. (ICML 2023).** Quentin Garrido, Randall Balestriero, Laurent Najman, and Yann LeCun. *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank*. International Conference on Machine Learning (ICML), 2023.
- **Glielmo et al. (PNAS Nexus 2022).** Aldo Glielmo, Claudio Zeni, Bingqing Cheng, Gábor Csányi, and Alessandro Laio. *Ranking the Information Content of Distance Measures*. PNAS Nexus, 1(2), pgac039, 2022.
- **Huh et al. (ICML 2024).** Minyoung Huh, Brian Cheung, Tongzhou Wang, and Phillip Isola. *The Platonic Representation Hypothesis*. International Conference on Machine Learning (ICML), 2024.
- **Hyung et al. (NeurIPS 2024).** Junha Hyung, Susung Hong, Sungwon Hwang, Jaeseong Lee, Jaegul Choo, and Jin-Hwa Kim. *Effective Rank Analysis and Regularization for Enhanced 3D Gaussian Splatting*. Advances in Neural Information Processing Systems (NeurIPS), 2024.
- **Instant-NGP (SIGGRAPH 2022).** Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. ACM Transactions on Graphics (SIGGRAPH), 2022.
- **Kim & Fridovich-Keil (NeurIPS 2025).** Namhoon Kim and Sara Fridovich-Keil. *Grids Often Outperform Implicit Neural Representations at Compressing Dense Signals*. Advances in Neural Information Processing Systems (NeurIPS), 2025.
- **Kornblith et al. (ICML 2019).** Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton. *Similarity of Neural Network Representations Revisited*. International Conference on Machine Learning (ICML), 2019.
- **Levina & Bickel (NeurIPS 2004).** Elizaveta Levina and Peter J. Bickel. *Maximum Likelihood Estimation of Intrinsic Dimension*. Advances in Neural Information Processing Systems (NeurIPS), 2004.
- **McGinnis et al. (ICLR 2026).** Julian McGinnis, Suprosanna Shit, Florian A. Hölzl, Paul Friedrich, Paul Büschl, Vasiliki Sideri-Lampretsa, Mark Mühlau, Philippe Cattin, Bjoern Menze, Daniel Rueckert, and Benedikt Wiestler. *Beyond Uniformity: Regularizing Implicit Neural Representations through a Lipschitz Lens*. International Conference on Learning Representations (ICLR), 2026.
- **McGinnis et al. (ICML 2026).** Julian McGinnis, Florian Hölzl, Suprosanna Shit, Florentin Bieder, Paul Friedrich, Mark Mühlau, Björn Menze, Daniel Rueckert, and Benedikt Wiestler. *Optimizing Rank for High-Fidelity Implicit Neural Representations*. International Conference on Machine Learning (ICML), 2026 (`arXiv:2512.14366`).
- **Mip-Splatting (CVPR 2024).** Zehao Yu, Anpei Chen, Binbin Huang, Torsten Sattler, and Andreas Geiger. *Mip-Splatting: Alias-free 3D Gaussian Splatting*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.
- **MLP-Splatting (ECCV 2026).** Shinjeong Kim, Yuzhou Cheng, Xin Kong, Paul H. J. Kelly, and Andrew J. Davison. *MLP-Splatting: Object-Centric Neural Fields*. European Conference on Computer Vision (ECCV), 2026 (`arXiv:2606.03877`).
- **MoRIC (NeurIPS 2025).** Gen Li, Haotian Wu, and Deniz Gündüz. *MoRIC: Modular Region-Based Implicit Codec*. Advances in Neural Information Processing Systems (NeurIPS), 2025.
- **NeST-Splatting (ICCV 2025).** Xin Zhang, An-Pei Chen, Jincheng Xiong, Pinxuan Dai, Yu-Jun Shen, and Wei-Wei Xu. *Neural Shell Texture Splatting: More Details and Fewer Primitives*. IEEE/CVF International Conference on Computer Vision (ICCV), 2025.
- **NeuRBF (ICCV 2023 Oral).** Zhang Chen, Zhong Li, Liangchen Song, Lele Chen, Jingyi Yu, Junsong Yuan, and Yi Xu. *NeuRBF: A Neural Fields Representation with Adaptive Radial Basis Functions*. IEEE/CVF International Conference on Computer Vision (ICCV), 2023.
- **Roy & Vetterli (EUSIPCO 2007).** Olivier Roy and Martin Vetterli. *The Effective Rank: A Measure of Effective Dimensionality*. European Signal Processing Conference (EUSIPCO), 2007.
- **Rußwurm et al. (ICLR 2024 Spotlight).** Marc Rußwurm, Konstantin Klemmer, Esther Rolf, Robin Zbinden, and Devis Tuia. *Geographic Location Encoding with Spherical Harmonics and Sinusoidal Representation Networks*. International Conference on Learning Representations (ICLR), 2024.
- **Shi et al. (CVPR 2024).** Kexuan Shi, Xingyu Zhou, and Shuhang Gu. *Improved Implicit Neural Representation with Fourier Reparameterized Training*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.
- **Spectral-GS (SIGGRAPH Asia 2025).** Letian Huang, Jie Guo, Jialin Dan, Ruoyu Fu, Shujie Wang, Yuanqi Li, and Yanwen Guo. *Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy*. ACM Transactions on Graphics (SIGGRAPH Asia), 2025.
- **SplineCam (CVPR 2023 Highlight).** Ahmed Imtiaz Humayun, Randall Balestriero, Guha Balakrishnan, and Richard G. Baraniuk. *SplineCam: Exact Visualization and Characterization of Deep Network Geometry and Decision Boundaries*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2023.
- **TINC (CVPR 2023).** Runzhao Yang, Tingxiong Xiao, Yuxiao Cheng, Jinli Suo, and Qionghai Dai. *TINC: Tree-structured Implicit Neural Compression*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2023.
- **Wang & Isola (ICML 2020).** Tongzhou Wang and Phillip Isola. *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*. International Conference on Machine Learning (ICML), 2020.
- **WIRE (CVPR 2023).** Vishwanath Saragadam, Daniel LeJeune, Jasper Tan, Guha Balakrishnan, Ashok Veeraraghavan, and Richard G. Baraniuk. *WIRE: Wavelet Implicit Neural Representations*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2023.
- **Zip-NeRF (ICCV 2023).** Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, and Peter Hedman. *Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields*. IEEE/CVF International Conference on Computer Vision (ICCV), 2023.
