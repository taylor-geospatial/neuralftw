# INR Representation Metrics

Downstream CoordBench scores measure how well a geographic location encoder $f: S^2 \to \mathbb{R}^D$ supports a specific probe on a specific dataset, but accuracy alone hides *how* the encoder represents the Earth.
Two encoders with nearly identical $R^2$ can behave very differently across continents versus oceans, across the antimeridian ($\pm 180^\circ$) or poles, under automatic differentiation, or after INT8/INT4 ONNX quantization.

NeuralFTW's `neuralftw.analysis` package pairs three existing spatial-diagnostic pillars with seven representation-geometry, spectral, and codec metric families adapted from Implicit Neural Representation (INR), NeRF, and 3D Gaussian Splatting (3DGS) research:

| Module | Diagnostic Pillar | Primary Question Answered |
|---|---|---|
| [`variogram.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/variogram.py) *(existing)* | [Implicit Spatial Resolution](implicit-resolution.md) | At what isotropic geodesic lag (`half_sill_km`) do embeddings decorrelate? |
| [`intrinsic_dim.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/intrinsic_dim.py) *(existing)* | [Intrinsic Dimension & PR](implicit-resolution.md#intrinsic-dimension-and-participation-ratio-100-km-grid) | How many linear (`PR`) and local nonlinear (`TwoNN`, `MLE`, `TLE`, `FisherS`) dimensions do embeddings span? |
| [`profile.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/profile.py) *(existing)* | [Compute Profiling](../getting-started/cli.md#throughput-flops-macs-and-memory-profiling) | How fast and memory-intensive is inference across PyTorch and ONNX backends? |
| [`geometry.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/geometry.py) *(families 1, 3, 4)* | Pullback Geometry, Spherical Topology & Smoothness | How strongly and anisotropically does $f$ stretch land vs. ocean, are there seam/polar defects, and are its gradients smooth and faithful? |
| [`spectral.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/spectral.py) *(families 2, 5, 6)* | Spherical Harmonics, Eigenspectrum Rank & Locality | What spherical-harmonic frequencies carry energy, is the eigenspectrum or weight rank collapsing, and do distant places collide? |
| [`codec.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/codec.py) *(family 7)* | Rate-Resolution, Quantization Drift & Spline Density | How many bits on disk buy each resolved spatial unit, does quantization preserve geometry, and how densely does $f$ fold space? |

## Quick-Reference Summary

| Family | Key Metric(s) | Plain-English Intuition | Ideal Direction / Range | Access Mode | Key Paper(s) |
|---|---|---|---|---|---|
| **1. Pullback Metric** | `local_lipschitz_median`, `anisotropy_median`, `area_distortion_median`, `dirichlet_energy`, `spatial_adaptivity_index` | How hard and unevenly the rubber map sheet stretches locally, and whether land gets finer stretch than ocean. | Task-dependent `local_lipschitz`; `anisotropy` near `1.0`; `spatial_adaptivity_index > 1.0` for land-focused encoders. | Black-box (`FD`) / PyTorch (`autograd`) | Hyung et al. (2024); Spectral-GS (2025); NeuRBF (2023); FLAIR (2026); NeST-Splatting (2025); McGinnis et al. (ICLR 2026) |
| **2. SH Spectrum** | `l_90`, `l_95`, `l_99`, `nyquist_km_95`, `spectral_decay_slope`, `spectral_entropy` | Bass-vs-treble equalizer on the globe: where 95% of spatial energy ends and how smoothly detail rolls off. | Higher `l_95` (smaller `nyquist_km_95`) for fine tasks; moderate positive decay slope; higher `spectral_entropy` = multi-scale coverage. | Black-box | BACON (2022); WIRE (2023); FINER (2024); Shi et al. (2024); Rußwurm et al. (2024); Spectral-GS (2025) |
| **3. Spherical Topology** | `seam_jump_ratio`, `polar_magnification_ratio`, `polar_anisotropy_ratio`, `ew_ns_ratio` | Whether the globe wallpaper tears at $\pm 180^\circ$ or pinches east-west near the poles. | All four ratios near `1.0` (seam/pole invariant and directionally isotropic). | Black-box | Rußwurm et al. (2024) |
| **4. Smoothness & Derivatives** | `ad_fd_discrepancy` (`mean_discrepancy`), `local_roughness_ratio`, `laplacian_norm_median`, `curvature_to_gradient_ratio` | Smooth silk vs. crumpled foil: whether autodiff slopes match macroscopic slopes and whether sub-grid ripples alias. | `ad_fd_discrepancy` near `0.0` at small $\epsilon$; low `local_roughness_ratio` and controlled `curvature_to_gradient_ratio`. | PyTorch (`ad_fd`) / Black-box (`roughness`) | Chetan et al. (2025); Zip-NeRF (2023); Mip-Splatting (2024); Analytic-Splatting (2024) |
| **5. Spectrum Rank & Uniformity** | `alpha_req`, `effective_rank`, `mean_stable_rank` (`weight_stable_rank`), `hyperspherical_uniformity` | How many crayons out of $D$ are actively used, whether MLP weights collapse in rank, and how evenly points tile the hypersphere. | `alpha_req` near `1.0–2.0`; higher `effective_rank` & `mean_stable_rank`; more negative `hyperspherical_uniformity`. | Black-box / PyTorch (`weight_stable_rank`) | Agrawal et al. (2022); RankMe (2023); Hyung et al. (2024); McGinnis et al. (ICML 2026); Wang & Isola (2020) |
| **6. Spatial Locality** | `far_field_sidelobe_p99`, `knn_geo_purity`, `far_neighbor_rate`, `distance_spearman_local`, `local_to_global_kernel_ratio` | Clean local spotlight vs. hall-of-mirrors doppelgänger coordinates caused by periodic aliasing or hash collisions. | Low `far_field_sidelobe_p99` & `far_neighbor_rate`; high `knn_geo_purity`, `distance_spearman_local`, and `local_to_global_kernel_ratio`. | Black-box | Instant-NGP (2022); NeuRBF (2023); FLAIR (2026); MLP-Splatting (2026) |
| **7. Codec & Splines** | `linear_cka`, `cosine_p05`, `knn_overlap_at_k`, `bits_per_harmonic_dof`, `bits_per_resolved_cell`, `relu_transitions_per_1000km`, `turning_points_per_1000km` | Storage efficiency (bits per resolved feature), geometric fidelity after quantization, and origami crease density along transects. | `linear_cka`, `cosine_p05`, `knn_overlap_at_k` near `1.0`; lower bits per DoF/cell; higher `score_per_mib`; task-appropriate spline density. | Black-box / PyTorch (`relu_transitions`) | Kim & Fridovich-Keil (2025); MoRIC (2025); TINC (2023); SplineCam (2023); Kornblith et al. (2019) |

---

## 1. Pullback Riemannian Metric, Anisotropy, and Spatial Adaptivity

Implemented in [`src/neuralftw/analysis/geometry.py`](https://github.com/taylor-geospatial/neuralftw/blob/main/src/neuralftw/analysis/geometry.py): `tangent_jacobian_fd`, `tangent_jacobian_autograd`, `pullback_metric_stats`, and `analyze_geometry`.

!!! tip "Plain-English Explanation"
    **What it actually represents.** Imagine printing the globe on a flexible rubber map sheet and stretching it into the encoder's high-dimensional embedding space. At any coordinate on Earth, the pullback metric tells you four things about that rubber sheet: how hard it is stretched along its steepest direction (*local Lipschitz sensitivity*, or local zoom level), whether it stretches evenly like a circle or pulls into a skinny needle in one direction (*anisotropy*), how much a small patch of ground expands in feature area (*area distortion*), and whether the encoder spends more of its stretching budget on complex continents than on featureless open ocean (*Spatial Adaptivity Index*).

    **Why it is useful to look at.** Global half-sill distance (`variogram.py`) averages sensitivity across the entire planet into one scalar. Two encoders can post the exact same half-sill distance and similar CoordBench scores while hiding very different pathologies: one might waste half its capacity oscillating over the Pacific Ocean (`spatial_adaptivity_index ≈ 1`), while another might collapse locally into 1D needle-like directions (`anisotropy >> 1`, the exact degeneracy studied in 3D Gaussian Splatting by Hyung et al., 2024 and Spectral-GS, 2025) or exhibit sharp Lipschitz spikes (`local_lipschitz_p95 / median >> 1`) that destabilize spatial extrapolation and inverse optimization (McGinnis et al., ICLR 2026).

### Mathematical Definition

At each coordinate $x = (\lambda, \phi) \in S^2$ (longitude $\lambda$, latitude $\phi$ in degrees, Earth radius $R = 6{,}371\text{ km}$), let $(\hat{e}_E, \hat{e}_N)$ denote the orthonormal local tangent frame pointing due East ($90^\circ$ bearing) and due North ($0^\circ$ bearing).
The tangent Jacobian $J(x) = [\partial_E f(x),\, \partial_N f(x)] \in \mathbb{R}^{D \times 2}$ measures embedding change per kilometer:

- **Black-box geodesic finite differences (`tangent_jacobian_fd`).** Displaces $x$ by $\pm \epsilon$ km along exact spherical geodesics (reusing the direct spherical geodesic formulation of `variogram.py`):

  $$\partial_E f(x) \approx \frac{f\big(\exp_x(+\epsilon \hat{e}_E)\big) - f\big(\exp_x(-\epsilon \hat{e}_E)\big)}{2\epsilon}, \qquad \partial_N f(x) \approx \frac{f\big(\exp_x(+\epsilon \hat{e}_N)\big) - f\big(\exp_x(-\epsilon \hat{e}_N)\big)}{2\epsilon}.$$

- **Exact PyTorch autograd (`tangent_jacobian_autograd`).** Differentiates $f$ with respect to $(\lambda, \phi)$ in degrees and converts to per-kilometer tangent derivatives with the spherical metric factors (clamping $\cos\phi$ away from zero near the exact poles for numerical stability across CPU, MPS, and CUDA):

  $$\partial_E f(x) = \frac{180}{\pi R \cos\phi}\,\frac{\partial f}{\partial \lambda}, \qquad \partial_N f(x) = \frac{180}{\pi R}\,\frac{\partial f}{\partial \phi}.$$

The **pullback Riemannian metric tensor** induced on $S^2$ by $f$ is the $2 \times 2$ positive semidefinite matrix

$$G(x) = J(x)^\top J(x) \in \mathbb{R}^{2 \times 2}.$$

Let $\sigma_1(x) \ge \sigma_2(x) \ge 0$ be the singular values of $J(x)$ (equivalently, $\sigma_1(x)^2, \sigma_2(x)^2$ are the eigenvalues of $G(x)$). From $J(x)$, `pullback_metric_stats` computes:

- **Local Lipschitz sensitivity:** $L(x) = \|J(x)\|_2 = \sigma_1(x)$, summarized by `local_lipschitz_median`, `local_lipschitz_p95`, and `local_lipschitz_max`.
- **Local anisotropy (condition number):** $\kappa(x) = \sigma_1(x) / \max(\sigma_2(x), \varepsilon)$, summarized by `anisotropy_median` and `anisotropy_p95`. Values near `1.0` indicate conformal, disk-like local geometry; large values indicate stretched, needle-like local collapse (Hyung et al., 2024; Spectral-GS, 2025).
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

`spherical_harmonic_power_spectrum` evaluates $a_{\ell m}^{(d)}$ numerically without planar-grid distortion using exact Gauss–Legendre quadrature in $\mu = \cos\theta = \sin(\text{lat})$ with $\ell_{\max} + 1$ latitude nodes and uniform-longitude FFT across $2\ell_{\max} + 2$ longitudes.
Summing across orders $m$ and channels $d$ yields the **rotation-invariant angular power spectrum**:

$$C_\ell = \frac{1}{2\ell + 1} \sum_{m=-\ell}^{\ell} \sum_{d=1}^{D} \left|a_{\ell m}^{(d)}\right|^2, \qquad \ell = 0, 1, \dots, \ell_{\max}.$$

From $\{C_\ell\}$ and the Parseval degree energy $E_\ell = (2\ell + 1) C_\ell = \sum_{m=-\ell}^{\ell} \sum_{d=1}^{D} \left|a_{\ell m}^{(d)}\right|^2$, the function derives:

- **Effective spherical bandwidth (`l_90`, `l_95`, `l_99`):** smallest non-DC degree $L \ge 1$ capturing fraction $q \in \{0.90, 0.95, 0.99\}$ of total non-DC Parseval degree energy (returning `0` if total non-DC energy is zero):

  $$\ell_q = \min\left\{L \ge 1 : \frac{\sum_{\ell=1}^{L} E_\ell}{\sum_{\ell=1}^{\ell_{\max}} E_\ell} \ge q\right\}.$$

- **Effective Nyquist resolution (`nyquist_km_95`):** half-wavelength on Earth corresponding to $\ell_{95}$ (`NaN` if $\ell_{95} = 0$):

  $$h_{\text{Nyquist}, 95} = \frac{\pi R}{\ell_{95}}.$$

- **Spectral decay slope (`spectral_decay_slope`):** power-law decay exponent $\beta$ estimated by ordinary least squares on $\ln C_\ell \approx c - \beta \ln \ell$ across positive bins with $\ell \ge 1$. Larger $\beta$ indicates stronger low-frequency bias; smaller $\beta$ indicates flatter, higher-frequency spectra.
- **Normalized spectral entropy (`spectral_entropy`):** Shannon entropy of the normalized angular power distribution $p_\ell = C_\ell / \sum_{k=0}^{\ell_{\max}} C_k$ scaled to $[0, 1]$ (paralleling covariance spectral entropy in Spectral-GS, 2025):

  $$H_{\text{spec}} = -\frac{1}{\ln(\ell_{\max} + 1)} \sum_{\ell=0}^{\ell_{\max}} p_\ell \ln p_\ell \in [0, 1].$$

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

  Because the geodesic separation between $(180^\circ - \varepsilon, \phi_i)$ and $(-180^\circ + \varepsilon, \phi_i)$ shrinks with latitude as $d_i = 2 R \arcsin(\cos\phi_i \sin\varepsilon)$, the estimator draws matched-lag baseline pairs at the same latitudes with identical great-circle distance $d_i$ and reports `seam_l2_median`, `baseline_l2_median`, and their ratio:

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

- **Autodiff vs. finite-difference Jacobian discrepancy (`ad_fd_jacobian_discrepancy`, PyTorch-only).** Across a list of geodesic step scales $\epsilon \in \text{eps\_km\_list}$ (default `(0.1, 1.0, 10.0)` km), computes the median relative Frobenius discrepancy between the exact PyTorch autograd tangent Jacobian $J_{\text{AD}}(x)$ and the central geodesic finite-difference Jacobian $J_{\text{FD}}^{(\epsilon)}(x)$:

  $$\delta(\epsilon) = \operatorname{median}_{x} \frac{\left\|J_{\text{AD}}(x) - J_{\text{FD}}^{(\epsilon)}(x)\right\|_F}{\max\left(\left\|J_{\text{AD}}(x)\right\|_F,\, \varepsilon_{\text{num}}\right)}.$$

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
ad_fd = ad_fd_jacobian_discrepancy(encoder, lon, lat, eps_km_list=(0.1, 1.0, 10.0))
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

Given an embedding matrix $Z \in \mathbb{R}^{N \times D}$ (converted to float64 and column-centered to $\tilde{Z} = Z - \bar{Z}$), let $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_r > 0$ be the positive eigenvalues of the centered covariance matrix $\Sigma = \frac{1}{N}\tilde{Z}^\top \tilde{Z}$ (or standardized correlation matrix across columns with $\text{std} > 10^{-8}$ when `standardize=True` in `effective_rank`):

- **$\alpha$-ReQ eigenspectrum power-law decay (`alpha_req`, Agrawal et al., 2022).** Fits a power law $\lambda_k \propto k^{-\alpha}$ over rank indices $k \in [\text{min\_rank}, \text{max\_rank}]$ via OLS in log-log space (returning `NaN` if fewer than 2 positive eigenvalues exist):

  $$\ln \lambda_k \approx c - \alpha \ln k.$$

  Values near $\alpha \in [1, 2]$ typically signal balanced multiscale variance; very large $\alpha$ flags rapid spectral collapse, while $\alpha < 1$ signals flat, noise-like spectra.

- **Entropy effective rank (`effective_rank`, Roy & Vetterli, 2007; RankMe, Garrido et al., 2023; Hyung et al., 2024).** Exponential of the Shannon entropy of the normalized eigenvalue distribution $p_i = \lambda_i / \sum_{j=1}^r \lambda_j$ (returning `NaN` if degenerate):

  $$\operatorname{eRank}(\Sigma) = \exp\!\left(-\sum_{i=1}^{r} p_i \ln p_i\right) \in [1, r].$$

  Unlike linear Participation Ratio $\text{PR} = (\sum \lambda_i)^2 / \sum \lambda_i^2$, `effective_rank` smoothly weights the entire tail of positive eigenvalues and always satisfies $\text{PR} \le \operatorname{eRank}(\Sigma) \le r$.

- **Weight stable rank (`weight_stable_rank`, PyTorch-only, McGinnis et al., ICML 2026).** For every 2D parameter tensor $W \in \mathbb{R}^{m \times n}$ in `module.named_parameters()`, computes the ratio of squared Frobenius norm to squared spectral norm:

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

- **Far-field sidelobe tail (`far_field_sidelobe_p99`, `far_field_sidelobe_max`):** 99th percentile and maximum of $K(x_i, x_j)$ over sampled distant pairs with $d_{\text{geo}}(x_i, x_j) > d_{\text{far}}$. High positive sidelobes indicate strong periodic phase recurrences or hash collisions (Instant-NGP, 2022).
- **Embedding $k$-NN geographic purity (`knn_geo_purity`) and far-neighbor collision rate (`far_neighbor_rate`):** letting $\mathcal{N}_k(i)$ be point $i$'s top-$k$ nearest neighbors in embedding space (excluding $i$),

  $$\text{Purity}_k = \frac{1}{N k} \sum_{i=1}^{N} \sum_{j \in \mathcal{N}_k(i)} \mathbf{1}\!\left[d_{\text{geo}}(x_i, x_j) \le d_{\text{local}}\right], \qquad \text{FarRate}_k = \frac{1}{N k} \sum_{i=1}^{N} \sum_{j \in \mathcal{N}_k(i)} \mathbf{1}\!\left[d_{\text{geo}}(x_i, x_j) > d_{\text{far}}\right].$$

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

  $$\text{bits\_per\_harmonic\_dof} = \frac{B}{(\ell_{95} + 1)^2}, \qquad \text{bits\_per\_resolved\_cell} = \frac{B}{4\pi R^2 / (\pi h_{1/2}^2)} = \frac{B\,h_{1/2}^2}{4 R^2}, \qquad \text{score\_per\_mib} = \frac{S}{\text{disk\_mib}}.$$

  Here $(\ell_{95} + 1)^2$ is the exact number of real spherical-harmonic basis functions up to degree $\ell_{95}$, and $4\pi R^2 / (\pi h_{1/2}^2)$ counts non-overlapping disks of radius `half_sill_km` tiling Earth's surface. Any omitted input (`None` or non-positive resolution) yields `None` for the corresponding metric.

- **1D geodesic spline density (`geodesic_spline_density`, SplineCam 1D slice, Humayun et al., 2023).** Samples `n_transects` (default `8`) random great-circle arcs of length $L_{\text{arc}}$ (`arc_km=2000.0`) at `steps_per_transect` (`256`) uniformly spaced points $x_0, \dots, x_{M-1}$:
  - **Piecewise-linear activation transitions (PyTorch CPWL models):** registers forward pre-hooks on `nn.ReLU`, `nn.LeakyReLU`, and `nn.PReLU` modules (`n_cpwl_modules`), records the concatenated binary sign code $\mathbf{s}(x_t) = \mathbf{1}[a(x_t) > 0]$, and counts adjacent sign-pattern changes normalized per $1{,}000\text{ km}$ (`relu_transitions_per_1000km`, or `None` when `n_cpwl_modules == 0`).
  - **Black-box output turning-point density (`turning_points_per_1000km`):** works on *every* encoder (SIREN, GELU, hash-grid, ONNX) by counting slope sign reversals $\operatorname{sign}(\Delta f_d(x_t)) \ne \operatorname{sign}(\Delta f_d(x_{t-1}))$ averaged across active channels and normalized per $1{,}000\text{ km}$.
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

## Full-Zoo Evaluation (41 Models, 31 ONNX Presets)

We evaluated all seven metric families across every non-product standalone encoder in the zoo (`resolve_profile_models('all')`, 41 PyTorch models) on Apple Silicon (`device='mps'`), and ran ONNX quantization drift and rate-resolution analysis across all 31 ONNX presets (`114` model-precision rows) on CPU (`device='cpu'`, `num_threads=4`, `n_points=512`, `k=10`).

- **Protocol:** `analyze_geometry(enc, n_points=256, eps_km=10.0, roughness_radius_km=10.0, include_autograd=True, land_mask=True, seed=0)`, `analyze_spectral_and_locality(enc, lmax=48, n_points=1024, k=10, local_km=500.0, far_km=2000.0, seed=0)`, and `geodesic_spline_density(enc, n_transects=8, steps_per_transect=256, arc_km=2000.0, seed=0)`.
- **Temporal convention:** `month=6` for `climplicit` (256-d monthly output) and `year=2020` for `mind`, `mind-3072`, `mind-head`, and `terranova-st`, matching [`results/implicit_resolution.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/implicit_resolution.csv) and [`results/intrinsic_dim.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/intrinsic_dim.csv).
- **MPS & autograd coverage:** All 41 PyTorch encoders ran natively on MPS with zero CPU fallbacks. Double-backward `tangent_jacobian_autograd` succeeded on 40 of 41 encoders (`autograd_ok=True`); `terramind-base` is non-differentiable (`autograd_ok=False`) because its $0.25^\circ$ discrete coordinate tokenizer disconnects `(lon, lat)` from the ViT backbone.
- **Raw CSVs:** Full 60-column per-model outputs are stored in [`results/inr_metrics.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_metrics.csv) and all 114 quantization and rate-resolution rows in [`results/inr_quantization_drift.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_quantization_drift.csv).

### Geometry, Spectral, Locality, and Spline Metrics (41 Models, `device='mps'`)

| Model | Architecture | Local Lipschitz (med / km) | Anisotropy (med) | SAI (land/ocean) | Seam Jump | Polar Mag | AD-FD | $\ell_{95}$ | $\alpha$-ReQ | RankMe | Unif. | Far-Field $p_{99}$ | ReLU Trans / 1k km | Turning Pts / 1k km |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `climplicit` | Planar lon/lat + H-SIREN | 0.07634 | 1.99 | 1.02 | 33.58 | 2.62 | 0.0064 | 43 | 2.20 | 21.40 | -2.79 | 0.741 | — | 9.5 |
| `csp-fmow` | Multiscale sin/cos + GELU | 0.00046 | 2.17 | 1.10 | 1220.59 | 2.84 | 0.0430 | 7 | 6.00 | 4.50 | -0.01 | 1.000 | — | 0.5 |
| `csp-inat` | Multiscale sin/cos + ReLU | 0.00390 | 4.38 | 0.85 | 801.40 | 2.14 | 0.0287 | 5 | 5.30 | 1.53 | -0.02 | 1.000 | 8.0 | 0.4 |
| `gair` | Multi-scale RFF + ReLU | 0.04040 | 1.27 | 1.00 | 1.69 | 0.93 | 0.4113 | 42 | 2.04 | 20.60 | -3.13 | 0.562 | 127.5 | 71.3 |
| `galileo-tiny` | 3D XYZ + ViT (EO FM) | 0.00138 | 2.43 | 1.74 | 0.73 | 0.36 | 0.0054 | 14 | 2.80 | 13.65 | -0.34 | 0.985 | — | 0.5 |
| `galileo-tiny-dec` | 3D XYZ + ViT Decoder (EO FM) | 0.00146 | 2.99 | 1.79 | 0.69 | 0.53 | 0.0157 | 16 | 4.58 | 11.08 | -0.12 | 0.996 | — | 0.6 |
| `geoclip` | Multi-scale RFF + ReLU | 0.01233 | 1.19 | 1.00 | 2.15 | 1.04 | 0.4645 | 46 | 1.27 | 179.61 | -3.20 | 0.434 | 127.5 | 75.8 |
| `geoclosp` | SH ($L=10$) + SIREN | 0.00059 | 2.09 | 1.73 | 0.69 | 1.85 | 0.0026 | 16 | 3.88 | 7.34 | -1.09 | 0.957 | — | 0.6 |
| `gtloc` | Multi-scale RFF + ReLU | 0.01650 | 1.18 | 0.99 | 2.92 | 1.07 | 0.4835 | 45 | 1.31 | 148.19 | -3.25 | 0.423 | 127.5 | 77.6 |
| `hydroloc` | Equal-Earth + ReSIREN | 0.09982 | 1.61 | 0.95 | 69.22 | 1.52 | 0.0027 | 39 | 1.27 | 230.52 | -3.89 | 0.144 | — | 2.6 |
| `le-sinr` | Sin/Cos + Residual ReLU | 0.01330 | 2.29 | 0.85 | 0.67 | 2.09 | 0.0198 | 12 | 3.42 | 10.01 | -1.59 | 0.895 | 88.3 | 4.6 |
| `mind` | Equal-Earth + ReSIREN | 0.17124 | 1.69 | 1.33 | 28.54 | 2.34 | 0.0165 | 37 | 0.92 | 41.30 | -3.69 | 0.376 | — | 13.2 |
| `mind-3072` | Equal-Earth + ReSIREN | 1.80368 | 1.61 | 1.31 | 18.55 | 2.15 | 0.0252 | 45 | 0.93 | 607.00 | -3.98 | 0.053 | — | 16.1 |
| `mind-head` | Equal-Earth + ReSIREN | 0.24126 | 1.79 | 1.62 | 20.29 | 2.18 | 0.0219 | 41 | 1.51 | 24.71 | -3.44 | 0.671 | — | 16.5 |
| `nerf` | Analytic NeRF PE | 0.35909 | 1.25 | 1.01 | 0.74 | 1.03 | 0.7478 | 47 | 0.38 | 90.13 | -3.91 | 0.249 | — | 28.8 |
| `nerf-earth` | Spherical Hash Grid + SIREN | 0.00226 | 2.01 | 10.72 | 1.08 | 1.02 | 0.5734 | 39 | 4.35 | 11.89 | -0.73 | 0.993 | — | 63.0 |
| `nerf-earth-hashgrid-depth4` | Spherical Hash Grid + SIREN | 0.00094 | 1.90 | 2.49 | 0.63 | 0.77 | 0.0929 | 7 | 3.54 | 17.01 | -2.44 | 0.859 | — | 23.1 |
| `nerf-earth-smooth-global` | Spherical Hash Grid + SIREN | 0.00161 | 1.68 | 1.46 | 0.75 | 0.83 | 0.1093 | 5 | 3.17 | 12.06 | -2.10 | 0.895 | — | 24.4 |
| `osmgraphclip` | SH ($L=40$) + SIREN | 0.21185 | 1.38 | 0.92 | 0.99 | 1.05 | 0.0031 | 44 | 2.75 | 19.54 | -3.13 | 0.611 | — | 4.6 |
| `osmgraphclip-a-l10` | SH ($L=10$) + SIREN | 0.04459 | 1.39 | 1.36 | 0.76 | 0.99 | 0.0020 | 15 | 2.69 | 16.31 | -2.54 | 0.754 | — | 0.7 |
| `osmgraphclip-a-l40` | SH ($L=40$) + SIREN | 0.20470 | 1.44 | 1.05 | 0.86 | 1.15 | 0.0021 | 41 | 2.87 | 20.39 | -3.36 | 0.557 | — | 2.9 |
| `osmgraphclip-ms-l10` | SH ($L=10$) + SIREN | 0.03444 | 1.43 | 1.22 | 0.94 | 0.89 | 0.0019 | 19 | 2.55 | 22.24 | -2.57 | 0.710 | — | 0.9 |
| `rff3072` | Analytic multi-scale RFF | 0.56120 | 1.02 | 1.00 | 1.01 | 0.99 | 0.0281 | 45 | 1.02 | 514.16 | -3.87 | 0.154 | — | 2.3 |
| `satclip` | SH ($L=40$) + SIREN | 0.13791 | 1.44 | 1.09 | 0.98 | 1.08 | 0.0018 | 39 | 2.59 | 30.16 | -3.20 | 0.613 | — | 2.4 |
| `satclip-resnet18-l10` | SH ($L=10$) + SIREN | 0.02608 | 1.55 | 1.46 | 0.86 | 1.12 | 0.0022 | 15 | 2.37 | 27.59 | -2.12 | 0.799 | — | 0.7 |
| `satclip-resnet18-l40` | SH ($L=40$) + SIREN | 0.11574 | 1.48 | 1.13 | 1.03 | 1.02 | 0.0018 | 39 | 2.47 | 33.36 | -3.15 | 0.621 | — | 2.2 |
| `satclip-resnet50-l10` | SH ($L=10$) + SIREN | 0.02474 | 1.54 | 1.57 | 0.89 | 1.20 | 0.0022 | 15 | 2.43 | 33.67 | -2.31 | 0.758 | — | 0.6 |
| `satclip-resnet50-l40` | SH ($L=40$) + SIREN | 0.12356 | 1.44 | 1.14 | 0.93 | 1.03 | 0.0017 | 39 | 2.62 | 35.82 | -3.27 | 0.586 | — | 2.1 |
| `satclip-vit16-l10` | SH ($L=10$) + SIREN | 0.02718 | 1.60 | 1.55 | 0.89 | 1.01 | 0.0022 | 15 | 2.43 | 23.04 | -2.06 | 0.827 | — | 0.7 |
| `sh40` | Analytic SH ($L=40$) | 0.04106 | 1.10 | 0.99 | 1.00 | 1.28 | 0.0015 | 39 | 1.20 | 622.35 | -3.96 | 0.127 | — | 1.3 |
| `sincos` | Analytic planar sin/cos | 0.00019 | 1.19 | 0.93 | 1.00 | 5.44 | 0.0007 | 3 | 1.39 | 3.31 | -1.68 | 0.958 | — | 0.1 |
| `sinr` | Sin/Cos + Residual ReLU | 0.01164 | 2.73 | 0.78 | 0.73 | 2.89 | 0.0176 | 7 | 2.20 | 5.12 | -2.05 | 0.906 | 79.9 | 0.9 |
| `sled` | Multi-scale RFF + ReLU | 0.03348 | 2.13 | 1.30 | 38.97 | 2.80 | 0.0431 | 41 | 2.81 | 36.01 | -2.07 | 0.795 | 127.5 | 8.9 |
| `sled-s2` | Multi-scale RFF + ReLU | 0.03784 | 2.05 | 1.29 | 25.43 | 3.06 | 0.0485 | 40 | 2.64 | 41.44 | -2.36 | 0.759 | 127.5 | 9.6 |
| `spherical-harmonics` | Analytic SH ($L=3$) | 0.00034 | 1.00 | 1.00 | 1.00 | 1.00 | 0.0009 | 3 | 0.14 | 14.90 | -2.94 | 0.746 | — | 0.2 |
| `taxabind` | Multi-scale RFF + ReLU | 0.00833 | 1.24 | 1.00 | 2.39 | 1.07 | 0.4856 | 41 | 1.59 | 17.60 | -1.74 | 0.902 | 127.5 | 77.6 |
| `terramind-base` | 0.25-deg Tokenized ViT (EO FM) | 0.01489 | 3.69 | 0.98 | 3.38e10 | 0.86 | — | 42 | 3.52 | 3.07 | -0.00 | 1.000 | — | 35.2 |
| `terranova` | WIRE-UNet + Hash Grid | 0.08142 | 1.81 | 3.84 | 0.47 | 2.04 | 0.1588 | 41 | 6.68 | 44.01 | -3.76 | 0.380 | — | 28.1 |
| `terranova-st` | WIRE-UNet + Hash Grid + ST Cross-Attn | 0.07051 | 1.77 | 3.52 | 0.49 | 2.00 | 0.1539 | 40 | 9.54 | 41.92 | -3.56 | 0.429 | — | 27.6 |
| `tte` | Spherical Voronoi + Register Attn | 0.00141 | 2.29 | 3.06 | 0.80 | 1.73 | 0.0229 | 33 | 3.50 | 52.61 | -2.75 | 0.706 | 114.8 | 4.1 |
| `xyz` | Analytic 3D unit vector | 0.00016 | 1.00 | 1.00 | 1.00 | 1.00 | 0.0008 | 1 | 0.05 | 3.00 | -2.08 | 0.927 | — | 0.1 |

### ONNX Quantization Drift & Rate-Resolution (31 Presets, 114 Rows, `device='cpu'`)

Across the 31 ONNX presets, 27 provide all four precisions (`fp32` reference plus `fp16`, `int8`, `int4`), `mind` and `mind-3072` start from `int8` reference (`int8`, `int4`), and `terranova` and `terranova-st` ship `fp32` only. Rate-resolution metrics join ONNX on-disk sizes with $\ell_{95}$ from [`results/inr_metrics.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/inr_metrics.csv) and `half_sill_km` from [`results/implicit_resolution.csv`](https://github.com/taylor-geospatial/neuralftw/blob/main/results/implicit_resolution.csv).

#### Median Drift by Quantization Tier (Non-Reference Rows)

| Precision | Presets | Median Compression | Median Cosine Mean | Median Cosine $p_{05}$ | Median Rel. $L_2$ Err | Median Linear CKA | Median kNN@10 | Median Bits / SH DoF | Median Bits / Cell |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | 27 | 1.83× | 1.000000 | 1.000000 | 0.00034 | 1.000000 | 0.9996 | 55,204 | 96,722 |
| `int8` | 27 | 2.94× | 0.999978 | 0.999949 | 0.00592 | 0.999991 | 0.9955 | 31,830 | 69,870 |
| `int4` | 29 | 3.82× | 0.995784 | 0.992009 | 0.08799 | 0.998514 | 0.9420 | 23,648 | 56,764 |

#### Per-Preset Quantization Drift & Rate-Resolution (31 ONNX Presets)

| Model | Ref | Ref (MiB) | INT4 (MiB) | INT4 Comp. | INT8 Rel. $L_2$ | INT8 kNN@10 | INT4 Cos Mean | INT4 Cos $p_{05}$ | INT4 Rel. $L_2$ | INT4 CKA | INT4 kNN@10 | Ref Bits / SH DoF | INT4 Bits / SH DoF | INT4 Bits / Cell |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `climplicit` | `fp32` | 15.65 | 2.62 | 5.98× | 0.02606 | 0.966 | 0.939027 | 0.864606 | 0.32364 | 0.975913 | 0.689 | 67,796 | 11,334 | 44,561 |
| `csp-fmow` | `fp32` | 0.81 | 0.17 | 4.82× | 0.00312 | 0.992 | 0.997107 | 0.996655 | 0.07601 | 0.993251 | 0.950 | 106,186 | 22,037 | 28,936 |
| `csp-inat` | `fp32` | 0.79 | 0.15 | 5.15× | 0.00321 | 0.978 | 0.999717 | 0.999436 | 0.04780 | 0.990877 | 0.780 | 184,590 | 35,836 | 29,336 |
| `gair` | `fp32` | 39.20 | 6.40 | 6.13× | 0.00847 | 0.985 | 0.989767 | 0.982916 | 0.11953 | 0.999567 | 0.853 | 177,827 | 29,033 | 505,411 |
| `geoclip` | `fp32` | 36.20 | 5.92 | 6.11× | 0.01252 | 0.988 | 0.983358 | 0.976401 | 0.18091 | 0.990804 | 0.851 | 137,464 | 22,483 | 5,895 |
| `geoclosp` | `fp32` | 2.42 | 0.63 | 3.82× | 0.00592 | 0.989 | 0.996234 | 0.990961 | 0.07951 | 0.994012 | 0.873 | 70,346 | 18,402 | 43,409 |
| `gtloc` | `fp32` | 36.19 | 5.92 | 6.11× | 0.01248 | 0.990 | 0.982765 | 0.973263 | 0.17750 | 0.994167 | 0.868 | 143,463 | 23,472 | 9,671 |
| `hydroloc` | `fp32` | 4.07 | 0.70 | 5.83× | 0.01522 | 0.996 | 0.977205 | 0.972365 | 0.21311 | 0.989519 | 0.925 | 21,335 | 3,662 | 15,362 |
| `le-sinr` | `fp32` | 2.33 | 0.42 | 5.53× | 0.01522 | 0.987 | 0.978489 | 0.948557 | 0.20015 | 0.989857 | 0.858 | 115,699 | 20,908 | 49,134 |
| `mind` | `int8` | 112.49 | 69.46 | 1.62× | — | — | 0.965896 | 0.912697 | 0.22008 | 0.980410 | 0.804 | 653,484 | 403,503 | 3,434,152 |
| `mind-3072` | `int8` | 112.49 | 69.46 | 1.62× | — | — | 0.889555 | 0.846625 | 0.46248 | 0.981946 | 0.785 | 445,950 | 275,359 | 151,771 |
| `nerf-earth` | `fp32` | 4306.15 | 611.47 | 7.04× | 0.00548 | 0.986 | 0.999543 | 0.998638 | 0.02798 | 0.999817 | 0.960 | 22,576,633 | 3,205,873 | 13,178,566 |
| `nerf-earth-hashgrid-depth4` | `fp32` | 7.36 | 1.84 | 4.00× | 0.01729 | 0.997 | 0.957994 | 0.870108 | 0.26332 | 0.989113 | 0.971 | 964,955 | 241,205 | 224,384 |
| `nerf-earth-smooth-global` | `fp32` | 6.36 | 1.68 | 3.79× | 0.01104 | 0.999 | 0.983649 | 0.965783 | 0.17504 | 0.998374 | 0.981 | 1,480,998 | 390,370 | 241,265 |
| `osmgraphclip` | `fp32` | 5.98 | 4.51 | 1.33× | 0.00227 | 0.997 | 0.999478 | 0.999087 | 0.03060 | 0.999788 | 0.970 | 24,775 | 18,664 | 68,751 |
| `osmgraphclip-a-l10` | `fp32` | 2.04 | 0.73 | 2.81× | 0.00216 | 0.999 | 0.999552 | 0.999371 | 0.02980 | 0.999804 | 0.981 | 66,980 | 23,833 | 54,377 |
| `osmgraphclip-a-l40` | `fp32` | 5.98 | 4.51 | 1.33× | 0.00166 | 0.998 | 0.999723 | 0.999565 | 0.02288 | 0.999859 | 0.979 | 28,441 | 21,426 | 41,361 |
| `osmgraphclip-ms-l10` | `fp32` | 2.04 | 0.73 | 2.81× | 0.00307 | 0.997 | 0.999066 | 0.998509 | 0.04232 | 0.999700 | 0.977 | 42,867 | 15,253 | 54,479 |
| `satclip` | `fp32` | 5.96 | 4.48 | 1.33× | 0.00230 | 0.998 | 0.999416 | 0.999235 | 0.03384 | 0.999796 | 0.974 | 31,239 | 23,505 | 43,340 |
| `satclip-resnet18-l10` | `fp32` | 2.04 | 0.72 | 2.82× | 0.00329 | 0.999 | 0.998881 | 0.998531 | 0.04704 | 0.999723 | 0.976 | 66,793 | 23,648 | 57,885 |
| `satclip-resnet18-l40` | `fp32` | 5.96 | 4.48 | 1.33× | 0.00242 | 0.998 | 0.999345 | 0.999166 | 0.03600 | 0.999790 | 0.977 | 31,239 | 23,505 | 43,840 |
| `satclip-resnet50-l10` | `fp32` | 2.04 | 0.72 | 2.82× | 0.00345 | 0.998 | 0.998745 | 0.998406 | 0.04989 | 0.999692 | 0.980 | 66,793 | 23,648 | 56,764 |
| `satclip-resnet50-l40` | `fp32` | 5.96 | 4.48 | 1.33× | 0.00236 | 0.997 | 0.999383 | 0.999173 | 0.03490 | 0.999764 | 0.972 | 31,239 | 23,505 | 43,396 |
| `satclip-vit16-l10` | `fp32` | 2.04 | 0.72 | 2.82× | 0.00293 | 0.998 | 0.999083 | 0.998827 | 0.04261 | 0.999796 | 0.979 | 66,793 | 23,648 | 59,911 |
| `sinr` | `fp32` | 2.08 | 0.38 | 5.48× | 0.01194 | 0.987 | 0.975937 | 0.913975 | 0.14952 | 0.998777 | 0.867 | 273,072 | 49,796 | 58,352 |
| `sled` | `fp32` | 54.16 | 8.78 | 6.17× | 0.00703 | 0.991 | 0.995784 | 0.992956 | 0.08799 | 0.997856 | 0.898 | 257,575 | 41,756 | 130,292 |
| `sled-s2` | `fp32` | 54.16 | 8.78 | 6.17× | 0.00745 | 0.989 | 0.995226 | 0.992009 | 0.09339 | 0.998514 | 0.903 | 270,292 | 43,818 | 156,826 |
| `taxabind` | `fp32` | 36.20 | 5.92 | 6.11× | 0.00884 | 0.987 | 0.989175 | 0.976111 | 0.12436 | 0.998856 | 0.870 | 172,142 | 28,156 | 95,832 |
| `terranova` | `fp32` | 193.15 | — | — | — | — | — | — | — | — | — | 918,501 | — | — |
| `terranova-st` | `fp32` | 589.33 | — | — | — | — | — | — | — | — | — | 2,940,886 | — | — |
| `tte` | `fp32` | 13.14 | 7.37 | 1.78× | 0.01652 | 0.996 | 0.976257 | 0.958739 | 0.21403 | 0.995781 | 0.942 | 95,364 | 53,463 | 100,491 |

### Key Takeaways

- **Spherical topology defects separate native-sphere encoders from planar and Equal-Earth models.** Analytic `xyz` and `spherical-harmonics` match exact spherical theory (anisotropy `1.00`, seam `1.00`, polar magnification `1.00`). At the antimeridian, `terramind-base` records `3.38e10` because $0.25^\circ$ coordinate rounding makes median $0.10^\circ$ interior pairs identical (`baseline_l2_median = 0.0`) while $\pm 179.95^\circ$ map to distinct tokens (and rank-1 cell-boundary FD steps push `anisotropy_p95` to `1.68e10`). Non-periodic degree encodings tear sharply in `csp-fmow` (`1220.59×`) and `csp-inat` (`801.40×`), while Equal-Earth and planar inputs show persistent seam jumps in `hydroloc` (`69.22×`), `sled` (`38.97×`), `climplicit` (`33.58×`), `mind` (`28.54×`), `sled-s2` (`25.43×`), `mind-head` (`20.29×`), and `mind-3072` (`18.55×`). Near the poles, `sincos` (`5.44×`), `sled-s2` (`3.06×`), `sinr` (`2.89×`), `csp-fmow` (`2.84×`), `sled` (`2.80×`), and `climplicit` (`2.62×`) magnify east-west gradients, whereas EO foundation encoders `galileo-tiny` (`0.36×`) and `galileo-tiny-dec` (`0.53×`) attenuate polar sensitivity.
- **Land-adaptive capacity and derivative fidelity distinguish architectural families.** Analytic baselines stay near `SAI = 1.00`, whereas land-trained hybrid hash-grid, Voronoi, and EO-FM encoders concentrate sensitivity over land: `nerf-earth` (`10.72×`), `terranova` (`3.84×`), `terranova-st` (`3.52×`), `tte` (`3.06×`), `nerf-earth-hashgrid-depth4` (`2.49×`), `galileo-tiny-dec` (`1.79×`), and `galileo-tiny` (`1.74×`). On `ad_fd_discrepancy`, $C^\infty$-smooth SH+SIREN encoders stay near zero (`0.0017–0.0031`), followed by `galileo-tiny` (`0.0054`) and `climplicit` (`0.0064`); hash-grid and WIRE hybrids jump sharply (`nerf-earth-hashgrid-depth4` `0.0929`, `terranova-st` `0.1539`, `terranova` `0.1588`, `nerf-earth` `0.5734`); and high-frequency RFF/NeRF models alias strongly across 10 km steps (`gair` `0.4113`, `geoclip` `0.4645`, `gtloc` `0.4835`, `taxabind` `0.4856`, `nerf` `0.7478`, with `71.3–77.6` turning points / 1,000 km for RFF capsules). Note that `csp-fmow` uses `GELU` (`0` CPWL modules) while `csp-inat` uses `LeakyReLU` (`2` CPWL modules, `8.0` transitions / 1,000 km).
- **Spectral bandwidth, rank, uniformity, and locality expose both rich capacity and collapse.** Effective spherical bandwidth peaks in `nerf` ($\ell_{95}=47$), `geoclip` ($46$), and `gtloc`/`mind-3072`/`rff3072` ($45$). Among pretrained models, `mind-3072` (`RankMe = 607.00`, `uniformity = -3.98`, `far_field_sidelobe_p99 = 0.053`) and `hydroloc` (`RankMe = 230.52`, `uniformity = -3.89`, `sidelobe_p99 = 0.144`) achieve the broadest spectral capacity and cleanest hyperspherical spread alongside analytic `sh40` (`622.35`, `-3.96`) and `rff3072` (`514.16`, `-3.87`). At the opposite extreme, `terramind-base` (`uniformity = -0.004`, `RankMe = 3.07`, `far_neighbor_rate = 0.855`), `csp-fmow` (`-0.01`, `4.50`), `csp-inat` (`-0.02`, `1.53`), and `galileo-tiny-dec` (`-0.12`, `11.08`) exhibit severe directional concentration and near-unit far-field sidelobes (`0.996–1.000`).
- **Quantization drift stays negligible through INT8 and splits sharply by architecture at INT4.** Across 27 `fp16` exports (median `1.83×` compression), drift is virtually lossless (median `cosine_mean = 1.000000`, `rel_l2 = 0.00034`, `kNN@10 = 0.9996`, `CKA >= 0.999996`). Across 27 `int8` exports (median `2.94×`), drift remains small (median `cosine_mean = 0.999978`, `rel_l2 = 0.00592`, `kNN@10 = 0.9955`), with `osmgraphclip-a-l40` tightest (`rel_l2 = 0.00166`) and deep 16-layer `climplicit` loosest (`rel_l2 = 0.02606`, `kNN@10 = 0.966`). At `int4` (`n=29`, median `3.82×`), deep sinusoidal/H-SIREN networks and small hash grids degrade fastest: `mind-3072` vs. `int8` (`cos_mean = 0.889555`, `cos_p05 = 0.846625`, `rel_l2 = 0.46248`, `kNN@10 = 0.785`), `climplicit` (`cos_mean = 0.939027`, worst `CKA = 0.975913` and `kNN@10 = 0.689`), and `nerf-earth-hashgrid-depth4` (`rel_l2 = 0.26332`). By contrast, SH+SIREN checkpoints (`osmgraphclip-a-l40` `rel_l2 = 0.02288`, `kNN@10 = 0.979`; `osmgraphclip-a-l10` `kNN@10 = 0.981`) and `nerf-earth` (`7.04×`, `4,306` to `611.5 MiB`, `cos_mean = 0.999543`, `rel_l2 = 0.02798`, `kNN@10 = 0.960`) stay remarkably resilient. On rate-resolution efficiency, `hydroloc` spends the fewest bits per harmonic DoF (`21,335` FP32; `3,662` INT4) and `geoclip` leads bits per resolved cell (`36,041` FP32; `5,895` INT4), roughly three orders of magnitude leaner than `nerf-earth` (`22.6M` bits/DoF and `92.8M` bits/cell at FP32; `3.21M` and `13.18M` at INT4) and `terranova-st` (`2.94M` bits/DoF and `4.24M` bits/cell at FP32).

---

## References

- **Agrawal et al. (NeurIPS 2022).** Kumar Krishna Agrawal, Arnab Kumar Mondal, Arna Ghosh, and Blake Richards. *$\alpha$-ReQ: Assessing Representation Quality in Self-Supervised Learning by Measuring Eigenspectrum Decay*. Advances in Neural Information Processing Systems (NeurIPS), 2022.
- **Analytic-Splatting (ECCV 2024 Oral).** Zhihao Liang, Qi Zhang, Wenbo Hu, Ying Feng, Lei Zhu, and Kui Jia. *Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration*. European Conference on Computer Vision (ECCV), 2024.
- **BACON (CVPR 2022).** David B. Lindell, Dave Van Veen, Jeong Joon Park, and Gordon Wetzstein. *BACON: Band-limited Coordinate Networks for Multiscale Scene Representation*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.
- **Chetan et al. (CVPR 2025).** Aditya Chetan, Guandao Yang, Zichen Wang, Steve Marschner, and Bharath Hariharan. *Accurate Differential Operators for Hybrid Neural Fields*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025.
- **FINER (CVPR 2024).** Zhen Liu, Hao Zhu, Qi Zhang, Jingde Fu, Weibing Deng, Zhan Ma, Yanwen Guo, and Xun Cao. *FINER: Flexible Spectral-bias Tuning in Implicit NEural Representation by Variable-periodic Activation Functions*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.
- **FLAIR (CVPR 2026 Findings).** Sukhun Ko, Seokhyun Youn, Dahyeon Kye, Kyle Min, Chanho Eom, and Jihyong Oh. *FLAIR: Frequency- and Locality-Aware Implicit Neural Representations*. CVPR Findings, 2026 (`arXiv:2508.13544`).
- **Garrido et al. (ICML 2023).** Quentin Garrido, Randall Balestriero, Laurent Najman, and Yann LeCun. *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank*. International Conference on Machine Learning (ICML), 2023.
- **Hyung et al. (NeurIPS 2024).** Junha Hyung, Susung Hong, Sungwon Hwang, Jaeseong Lee, Jaegul Choo, and Jin-Hwa Kim. *Effective Rank Analysis and Regularization for Enhanced 3D Gaussian Splatting*. Advances in Neural Information Processing Systems (NeurIPS), 2024.
- **Instant-NGP (SIGGRAPH 2022).** Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. ACM Transactions on Graphics (SIGGRAPH), 2022.
- **Kim & Fridovich-Keil (NeurIPS 2025).** Namhoon Kim and Sara Fridovich-Keil. *Grids Often Outperform Implicit Neural Representations at Compressing Dense Signals*. Advances in Neural Information Processing Systems (NeurIPS), 2025.
- **Kornblith et al. (ICML 2019).** Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton. *Similarity of Neural Network Representations Revisited*. International Conference on Machine Learning (ICML), 2019.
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
