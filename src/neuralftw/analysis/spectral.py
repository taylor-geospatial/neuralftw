# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Spherical harmonic spectrum, eigenspectrum rank, and spatial locality metrics."""

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import KDTree
from scipy.special import logsumexp, sph_harm_y
from scipy.stats import spearmanr
from torch import Tensor, nn

from .alignment import _sample_land_points, _validate_bool
from .variogram import EARTH_RADIUS_KM, _haversine_km, sample_sphere_points

if TYPE_CHECKING:
    from ..models._base import LocationEncoder

_REL_ENERGY_TOL: float = 1e-12
_SLOPE_REL_POWER_TOL: float = 1e-8
_EXCLUDED_WEIGHT_MODULES: tuple[type[nn.Module], ...] = (
    nn.Embedding,
    nn.EmbeddingBag,
    nn.ParameterList,
    nn.ParameterDict,
)


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    """Validate that *value* is a non-boolean integer at least *minimum*."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}, got {value!r}.')
    return value


def _validate_positive_float(value: Any, name: str) -> float:
    """Validate that *value* is a finite non-boolean positive float."""
    if isinstance(value, bool) or not np.isfinite(val := float(value)) or val <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}.')
    return val


def _to_float64_2d(
    embeddings: NDArray[np.floating[Any]] | Tensor,
) -> NDArray[np.float64]:
    """Validate and convert a finite real 2D embedding array or tensor to float64."""
    if isinstance(embeddings, Tensor):
        if embeddings.dtype == torch.bool or embeddings.is_complex():
            raise ValueError('embeddings must be a real numeric 2D array or tensor.')
        arr = embeddings.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        raw = np.asarray(embeddings)
        if raw.dtype == np.bool_ or np.iscomplexobj(raw):
            raise ValueError('embeddings must be a real numeric 2D array or tensor.')
        arr = raw.astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(
            'embeddings must be a 2D array with at least 2 samples and 1 feature.'
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError('embeddings must contain only finite values.')
    return arr


def _l2_normalize_rows(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """L2-normalize non-zero rows of a 2D float64 array."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms > 0.0, norms, 1.0)


def _lonlat_to_unit_xyz(
    lon: NDArray[np.float64], lat: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Convert WGS84 ``(lon, lat)`` degrees to 3D unit-sphere Cartesian vectors."""
    rlon = np.radians(lon)
    rlat = np.radians(lat)
    cos_lat = np.cos(rlat)
    return np.column_stack(
        (cos_lat * np.cos(rlon), cos_lat * np.sin(rlon), np.sin(rlat))
    )


def _log_log_decay_slope(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Return power-law decay exponent ``beta`` in ``y ~ x^(-beta)`` via log-log OLS."""
    if x.shape[0] < 2:
        return float('nan')
    lx = np.log(x)
    ly = np.log(y)
    lx_c = lx - float(np.mean(lx))
    ly_c = ly - float(np.mean(ly))
    return float(-np.dot(lx_c, ly_c) / np.dot(lx_c, lx_c))


def _covariance_eigvals(
    embeddings: NDArray[np.floating[Any]] | Tensor, *, standardize: bool = False
) -> NDArray[np.float64]:
    """Return descending positive eigenvalues of the centered covariance in float64."""
    arr = _to_float64_2d(embeddings)
    # Shift by first row before column centering so constant arrays cancel exactly.
    shifted = arr - arr[:1]
    centered = shifted - shifted.mean(axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(centered)))
    if max_abs <= 0.0:
        return np.empty(0, dtype=np.float64)
    centered = centered / max_abs

    if standardize:
        sd = centered.std(axis=0)
        max_sd = float(np.max(sd))
        active = sd > _REL_ENERGY_TOL * max_sd
        centered = centered[:, active] / sd[active]

    n_samples, n_features = centered.shape
    if n_samples >= n_features:
        gram = (centered.T @ centered) / float(n_samples)
    else:
        gram = (centered @ centered.T) / float(n_samples)
    eigvals = np.linalg.eigvalsh(gram)[::-1]
    return eigvals[eigvals > _REL_ENERGY_TOL * eigvals[0]]


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Compute Spearman rank correlation, returning nan for <2 or constant inputs."""
    if x.shape[0] < 2 or float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
        return float('nan')
    result: Any = spearmanr(x, y)
    return float(result.statistic)


def _matrix_stable_rank(mat: NDArray[np.float64]) -> float:
    """Compute scale-safe stable rank ``||W||_F^2 / ||W||_2^2`` for a 2D float64 matrix."""
    max_abs = float(np.max(np.abs(mat)))
    if max_abs <= 0.0:
        return 0.0
    scaled = mat / max_abs
    rows, cols = scaled.shape
    if max(rows, cols) > 4 * min(rows, cols):
        gram = scaled.T @ scaled if rows >= cols else scaled @ scaled.T
        eigvals = np.maximum(np.linalg.eigvalsh(gram), 0.0)
        return float(np.sum(eigvals) / eigvals[-1])
    svals = np.linalg.svd(scaled, compute_uv=False)
    rel = svals / svals[0]
    return float(np.sum(rel * rel))


def spherical_harmonic_power_spectrum(
    encoder: 'LocationEncoder',
    *,
    lmax: int = 32,
    oversample: int = 1,
    year: float | None = None,
    month: float | None = None,
    normalize: bool = False,
) -> dict[str, Any]:
    """Compute the spherical harmonic angular power spectrum of a location encoder.

    Evaluates *encoder* on a Gauss-Legendre latitude and uniform longitude
    quadrature grid (``(oversample * lmax + 1) x (2 * oversample * lmax + 2)``
    points) and projects the embeddings onto orthonormal complex spherical
    harmonics ``Y_l^m`` up to degree *lmax*. The angular power spectrum at degree
    ``l`` is:

    ``C_l = (1 / (2l + 1)) * sum_{m=-l}^{l} sum_{d=1}^{D} |a_{lm}^{(d)}|^2``

    Effective spherical bandwidth degrees ``l_90``, ``l_95``, and ``l_99``,
    ``spectral_decay_slope``, and ``spectral_entropy`` are all computed over
    non-DC degrees ``l >= 1`` so global embedding mean offsets do not distort
    spectral summaries.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        lmax: Maximum spherical harmonic degree (must be at least ``1``).
        oversample: Quadrature oversampling factor (integer >= 1). Setting
            ``oversample >= 2`` suppresses high-frequency aliasing above *lmax*.
        year: Optional scalar observation year broadcast to all quadrature points.
        month: Optional scalar observation month (1--12) broadcast to all points.
        normalize: If ``True``, L2-normalize embeddings at each grid point before
            computing the spherical harmonic transform.

    Returns:
        Dictionary containing:
            - ``'degrees'``: 1D int64 array ``0..lmax``.
            - ``'power'``: 1D float64 array of angular power ``C_l``.
            - ``'l_90'``, ``'l_95'``, ``'l_99'``: Int effective bandwidth degrees
              containing 90%, 95%, and 99% of cumulative non-DC energy (``0`` if
              non-DC energy is zero).
            - ``'nyquist_km_95'``: Half-wavelength Nyquist spatial resolution
              ``pi * EARTH_RADIUS_KM / l_95`` in km (``nan`` if ``l_95 == 0``).
            - ``'spectral_decay_slope'``: Positive decay exponent ``beta`` from OLS
              fit ``log(C_l) ~ -beta * log(l)`` over non-DC bins above the
              ``float32``-safe relative power floor ``1e-8 * max(C_{l>=1})``
              (``nan`` if fewer than 2 bins exceed the floor).
            - ``'spectral_entropy'``: Normalized Shannon entropy over non-DC
              angular power ``H(C_{1..lmax}) / log(lmax)`` in ``[0, 1]`` (``0.0``
              for ``lmax == 1``, ``nan`` if non-DC energy is zero).
            - ``'captured_energy_fraction'``: Fraction of non-DC quadrature energy
              captured within degrees ``1..lmax`` (in ``[0, 1]``, ``nan`` if
              non-DC energy is zero).

    Raises:
        ValueError: If *lmax* or *oversample* is less than 1 or *encoder*
            returns malformed/non-finite embeddings.
    """
    lmax_val = _validate_positive_int(lmax, 'lmax', minimum=1)
    osamp = _validate_positive_int(oversample, 'oversample', minimum=1)

    n_lat = osamp * lmax_val + 1
    n_lon = 2 * osamp * lmax_val + 2
    mu, weights = np.polynomial.legendre.leggauss(n_lat)
    mu_clipped = np.clip(mu, -1.0, 1.0)
    theta = np.arccos(mu_clipped)
    lat = np.degrees(np.arcsin(mu_clipped))
    phi = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    lon = (np.degrees(phi) + 180.0) % 360.0 - 180.0

    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing='ij')
    n_pts = n_lat * n_lon
    year_arr = None if year is None else np.full(n_pts, float(year), dtype=np.float64)
    month_arr = (
        None if month is None else np.full(n_pts, float(month), dtype=np.float64)
    )

    emb = _to_float64_2d(
        encoder.encode(
            lon_grid.ravel(), lat_grid.ravel(), year=year_arr, month=month_arr
        )
    )
    if emb.shape[0] != n_pts:
        raise ValueError(
            f'encoder returned {emb.shape[0]} rows for {n_pts} quadrature points.'
        )
    if normalize:
        emb = _l2_normalize_rows(emb)

    field = emb.reshape(n_lat, n_lon, emb.shape[1])
    lon_weight = 2.0 * np.pi / float(n_lon)
    grid_total_energy = float(
        lon_weight * np.sum(weights[:, None] * np.sum(field * field, axis=2))
    )
    # Real field: rfft captures m = 0..lmax; negative orders satisfy |a_{l,-m}| = |a_{l,m}|.
    lon_fft = lon_weight * np.fft.rfft(field, axis=1)

    degrees = np.arange(lmax_val + 1, dtype=np.int64)
    energy = np.zeros(lmax_val + 1, dtype=np.float64)
    power = np.zeros(lmax_val + 1, dtype=np.float64)
    for degree in range(lmax_val + 1):
        orders = np.arange(degree + 1, dtype=np.int64)
        # sph_harm_y(n, m, theta, 0.0) is purely real; multiply by GL weights.
        weighted_leg = weights[:, None] * np.real(
            sph_harm_y(degree, orders[None, :], theta[:, None], 0.0)
        )
        coeffs = np.einsum('im,imd->md', weighted_leg, lon_fft[:, : degree + 1, :])
        sq = coeffs.real * coeffs.real + coeffs.imag * coeffs.imag
        deg_energy = float(np.sum(sq[0]) + 2.0 * np.sum(sq[1:]))
        energy[degree] = deg_energy
        power[degree] = deg_energy / float(2 * degree + 1)

    total_energy = float(np.sum(energy))
    ref_energy = max(total_energy, grid_total_energy)
    grid_non_dc = max(grid_total_energy - float(energy[0]), 0.0)
    non_dc_energy = energy[1:]
    non_dc_sum = float(np.sum(non_dc_energy))
    if non_dc_sum <= _REL_ENERGY_TOL * ref_energy:
        l_90 = 0
        l_95 = 0
        l_99 = 0
        nyquist_km_95 = float('nan')
        decay_slope = float('nan')
        spectral_entropy = float('nan')
        captured_energy_fraction = (
            float('nan') if grid_non_dc <= _REL_ENERGY_TOL * ref_energy else 0.0
        )
    else:
        cum_frac = np.cumsum(non_dc_energy) / non_dc_sum
        l_90 = min(int(np.searchsorted(cum_frac, 0.90, side='left')) + 1, lmax_val)
        l_95 = min(int(np.searchsorted(cum_frac, 0.95, side='left')) + 1, lmax_val)
        l_99 = min(int(np.searchsorted(cum_frac, 0.99, side='left')) + 1, lmax_val)
        nyquist_km_95 = float(np.pi * EARTH_RADIUS_KM / float(l_95))

        non_dc_power = power[1:]
        max_non_dc_power = float(np.max(non_dc_power))
        pos_mask = non_dc_power > _SLOPE_REL_POWER_TOL * max_non_dc_power
        decay_slope = _log_log_decay_slope(
            degrees[1:][pos_mask].astype(np.float64), non_dc_power[pos_mask]
        )

        if lmax_val == 1:
            spectral_entropy = 0.0
        else:
            probs = non_dc_power / float(np.sum(non_dc_power))
            pos_probs = probs[probs > 0.0]
            raw_entropy = float(-np.sum(pos_probs * np.log(pos_probs)))
            spectral_entropy = float(
                np.clip(raw_entropy / np.log(float(lmax_val)), 0.0, 1.0)
            )

        captured_energy_fraction = float(
            np.clip(non_dc_sum / max(grid_non_dc, non_dc_sum), 0.0, 1.0)
        )

    return {
        'degrees': degrees,
        'power': power,
        'l_90': l_90,
        'l_95': l_95,
        'l_99': l_99,
        'nyquist_km_95': nyquist_km_95,
        'spectral_decay_slope': decay_slope,
        'spectral_entropy': spectral_entropy,
        'captured_energy_fraction': captured_energy_fraction,
    }


def alpha_req(
    embeddings: NDArray[np.floating[Any]] | Tensor,
    *,
    min_rank: int = 1,
    max_rank: int | None = None,
    variance_threshold: float | None = 0.999,
) -> float:
    """Compute the alpha-ReQ eigenspectrum power-law decay exponent in float64.

    Fits ``log(lambda_k) ~ -alpha * log(k)`` via ordinary least squares over the
    descending positive eigenvalues ``lambda_k`` of the centered sample covariance
    matrix for 1-indexed ranks ``k in [min_rank, stop]``. When *max_rank* is
    omitted, *variance_threshold* trims rank-bottleneck ``float32`` noise tails
    beyond cumulative explained variance (default ``0.999``).

    Args:
        embeddings: 2D array or PyTorch tensor of shape ``(N, D)`` with ``N >= 2``.
        min_rank: Inclusive 1-based starting eigenvalue rank (must be at least ``1``).
        max_rank: Optional inclusive 1-based ending eigenvalue rank (must be at least
            *min_rank* when specified). Overrides *variance_threshold*.
        variance_threshold: Optional cumulative explained-variance ceiling in
            ``(0, 1]`` used when *max_rank* is ``None``. Pass ``None`` to fit all
            positive eigenvalues above the relative numerical floor.

    Returns:
        Positive decay exponent ``alpha`` as a Python float, or ``nan`` if fewer than
        2 positive eigenvalues fall within the fit window.

    Raises:
        ValueError: If *embeddings* is invalid or rank/variance bounds are out of
            range.
    """
    min_r = _validate_positive_int(min_rank, 'min_rank', minimum=1)
    max_r: int | None = None
    if max_rank is not None:
        max_r = _validate_positive_int(max_rank, 'max_rank', minimum=min_r)
    vthresh: float | None = None
    if variance_threshold is not None:
        vthresh = _validate_positive_float(variance_threshold, 'variance_threshold')
        if vthresh > 1.0:
            raise ValueError(
                f'variance_threshold must lie in (0, 1], got {variance_threshold}.'
            )

    pos = _covariance_eigvals(embeddings, standardize=False)
    if max_r is not None:
        stop = min(max_r, pos.shape[0])
    elif vthresh is not None and pos.shape[0] > 0:
        cum_var = np.cumsum(pos) / float(np.sum(pos))
        stop = min(
            int(np.searchsorted(cum_var, vthresh, side='left')) + 1, pos.shape[0]
        )
    else:
        stop = pos.shape[0]

    start = min_r - 1
    selected = pos[start:stop]
    if selected.shape[0] < 2:
        return float('nan')
    ranks = np.arange(min_r, min_r + selected.shape[0], dtype=np.float64)
    return _log_log_decay_slope(ranks, selected)


def effective_rank(
    embeddings: NDArray[np.floating[Any]] | Tensor, *, standardize: bool = False
) -> float:
    """Compute the centered covariance entropy effective rank in float64.

    Computes ``exp(-sum_i p_i log(p_i))`` where ``p_i = lambda_i / sum_j lambda_j``
    are normalized positive eigenvalues ``lambda_i = sigma_i^2`` of the centered
    sample covariance matrix (the Shannon / Rényi-1 counterpart to participation
    ratio, and the squared-singular-value analogue of uncentered RankMe).

    Args:
        embeddings: 2D array or PyTorch tensor of shape ``(N, D)`` with ``N >= 2``.
        standardize: If ``True``, standardize non-constant columns (relative to
            the largest column standard deviation) before computing the covariance
            eigenspectrum.

    Returns:
        Entropy effective rank as a Python float, or ``nan`` if all dimensions have
        zero variance.

    Raises:
        ValueError: If *embeddings* is not a finite real 2D array/tensor with at
            least 2 samples and 1 feature.
    """
    pos = _covariance_eigvals(embeddings, standardize=standardize)
    if pos.shape[0] == 0:
        return float('nan')
    probs = pos / float(np.sum(pos))
    return float(np.exp(-np.sum(probs * np.log(probs))))


def weight_stable_rank(module: nn.Module) -> dict[str, Any]:
    """Compute stable rank ``||W||_F^2 / ||W||_2^2`` across 2D linear weight matrices.

    Inspects non-empty 2D operator weight matrices (``weight`` / ``*_weight``)
    in float64 on CPU while excluding lookup containers (``nn.Embedding``,
    ``nn.EmbeddingBag``, ``nn.ParameterList``, ``nn.ParameterDict``) and
    non-weight constants such as frozen Fourier frequency tables or Voronoi
    site coordinates.

    Args:
        module: PyTorch :class:`torch.nn.Module` to inspect.

    Returns:
        Dictionary with keys ``'mean_stable_rank'``, ``'min_stable_rank'``,
        ``'max_stable_rank'`` (all ``nan`` when no eligible 2D weight tensors
        exist), ``'n_weight_matrices'`` (int count), and ``'per_layer'``
        (``dict[str, float]`` mapping parameter name to stable rank).

    Raises:
        TypeError: If *module* is not a :class:`torch.nn.Module`.
        ValueError: If any eligible weight matrix contains non-finite values.
    """
    if not isinstance(module, nn.Module):
        raise TypeError(f'Expected an nn.Module, got {type(module).__name__}.')

    per_layer: dict[str, float] = {}
    seen_ids: set[int] = set()
    for mod_name, mod in module.named_modules():
        if isinstance(mod, _EXCLUDED_WEIGHT_MODULES):
            continue
        for param_name, param in mod.named_parameters(recurse=False):
            if param.ndim != 2 or param.numel() == 0:
                continue
            if param_name != 'weight' and not param_name.endswith('_weight'):
                continue
            pid = id(param)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            full_name = f'{mod_name}.{param_name}' if mod_name else param_name
            mat = param.detach().cpu().to(dtype=torch.float64).numpy()
            if not np.all(np.isfinite(mat)):
                raise ValueError(
                    f'Weight matrix {full_name!r} contains non-finite values.'
                )
            per_layer[full_name] = _matrix_stable_rank(mat)

    if not per_layer:
        return {
            'mean_stable_rank': float('nan'),
            'min_stable_rank': float('nan'),
            'max_stable_rank': float('nan'),
            'n_weight_matrices': 0,
            'per_layer': per_layer,
        }

    values = np.fromiter(per_layer.values(), dtype=np.float64)
    return {
        'mean_stable_rank': float(np.mean(values)),
        'min_stable_rank': float(np.min(values)),
        'max_stable_rank': float(np.max(values)),
        'n_weight_matrices': len(per_layer),
        'per_layer': per_layer,
    }


def hyperspherical_uniformity(
    embeddings: NDArray[np.floating[Any]] | Tensor,
    *,
    t: float = 2.0,
    max_samples: int = 2048,
    seed: int = 0,
) -> float:
    """Compute Wang & Isola hyperspherical uniformity loss on L2-normalized embeddings.

    Evaluates ``log(mean_{i != j} exp(-t * ||z_i - z_j||_2^2))`` on unit-normalized
    rows ``z_i`` using log-sum-exp for numerical stability. More negative values
    indicate more uniform coverage of the hypersphere; collapsed representations
    attain ``0.0``.

    Args:
        embeddings: 2D array or PyTorch tensor of shape ``(N, D)`` with ``N >= 2``.
        t: Positive Gaussian potential temperature parameter (default ``2.0``).
        max_samples: Maximum number of rows retained via deterministic subsampling
            to bound ``O(N^2)`` memory and compute.
        seed: Random seed used when ``N > max_samples``.

    Returns:
        Hyperspherical uniformity score as a Python float.

    Raises:
        ValueError: If *embeddings* is invalid, *t* is not finite and positive, or
            *max_samples* is less than 2.
    """
    arr = _to_float64_2d(embeddings)
    t_val = _validate_positive_float(t, 't')
    max_s = _validate_positive_int(max_samples, 'max_samples', minimum=2)

    if arr.shape[0] > max_s:
        rng = np.random.default_rng(seed)
        idx = rng.choice(arr.shape[0], size=max_s, replace=False)
        arr = arr[idx]

    unit = _l2_normalize_rows(arr)
    sq_norms = np.sum(unit * unit, axis=1)
    sq_dists = np.maximum(
        0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (unit @ unit.T)
    )
    iu, ju = np.triu_indices(unit.shape[0], k=1)
    pair_sq = sq_dists[iu, ju]
    return float(logsumexp(-t_val * pair_sq) - np.log(float(pair_sq.size)))


def spatial_locality_metrics(
    lon: NDArray[np.floating[Any]],
    lat: NDArray[np.floating[Any]],
    embeddings: NDArray[np.floating[Any]] | Tensor,
    *,
    k: int = 10,
    local_km: float = 500.0,
    far_km: float = 2000.0,
    max_pairs: int = 4096,
    seed: int = 0,
) -> dict[str, float]:
    """Measure spatial locality, far-field sidelobes, and periodic/hash collisions.

    Evaluates scale-free geodesic ``k``-NN recall alongside fixed-radius
    embedding ``k``-NN locality, exact worst-case far-field cosine sidelobes,
    local-vs-global distance rank preservation, and the local-to-global kernel
    contrast ratio.

    Args:
        lon: 1D array of longitudes in WGS84 degrees.
        lat: 1D array of latitudes in WGS84 degrees (``[-90, 90]``).
        embeddings: 2D array or PyTorch tensor of shape ``(N, D)`` matching *lon*
            and *lat*.
        k: Number of embedding nearest neighbors per point (``1 <= k < N``).
        local_km: Local neighborhood radius in kilometres.
        far_km: Far-field geodesic threshold in kilometres (``far_km > local_km``).
        max_pairs: Maximum number of sampled point pairs for pairwise statistics.
        seed: Random seed for reproducible tie-breaking and pair subsampling.

    Returns:
        Dictionary containing:
            - ``'far_field_sidelobe_p99'``: 99th percentile cosine similarity over
              pairs with geodesic distance ``> far_km`` (``nan`` if none).
            - ``'far_field_sidelobe_max'``: Exact maximum cosine similarity over
              all pairs with geodesic distance ``> far_km`` (``nan`` if none).
            - ``'geo_knn_recall'``: Scale-free mean overlap
              ``|emb_kNN(i) ∩ geo_kNN(i)| / k`` in ``[0, 1]`` (``1.0`` for exact
              distance-preserving embeddings regardless of sample density).
            - ``'knn_geo_purity'``: Fraction of embedding ``k``-NN pairs within
              ``local_km``.
            - ``'far_neighbor_rate'``: Fraction of embedding ``k``-NN pairs beyond
              ``far_km``.
            - ``'distance_spearman_local'``: Spearman rank correlation between
              geodesic and Euclidean embedding distance on pairs ``<= far_km``.
            - ``'distance_spearman_global'``: Spearman rank correlation between
              geodesic and Euclidean embedding distance on all sampled pairs.
            - ``'local_to_global_kernel_ratio'``: Mean cosine similarity at
              ``<= local_km`` divided by mean absolute cosine similarity at
              ``> far_km`` (``nan`` if either set is empty or denominator is 0).

    Raises:
        ValueError: If coordinate/embedding shapes, finiteness, *k*, distance
            thresholds, or *max_pairs* are invalid.
    """
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    emb = _to_float64_2d(embeddings)
    if lon_arr.ndim != 1 or lat_arr.ndim != 1 or lon_arr.shape != lat_arr.shape:
        raise ValueError('lon and lat must be 1D arrays of equal length.')
    if not (np.all(np.isfinite(lon_arr)) and np.all(np.isfinite(lat_arr))):
        raise ValueError('lon and lat must contain only finite values.')
    if np.any(np.abs(lat_arr) > 90.0):
        raise ValueError('lat must lie within [-90, 90] degrees.')
    n_pts = lon_arr.shape[0]
    if emb.shape[0] != n_pts:
        raise ValueError(
            f'embeddings row count ({emb.shape[0]}) must match lon/lat ({n_pts}).'
        )
    k_val = _validate_positive_int(k, 'k', minimum=1)
    if k_val >= n_pts:
        raise ValueError(f'k must satisfy 1 <= k < {n_pts}, got {k}.')
    local_r = _validate_positive_float(local_km, 'local_km')
    far_r = _validate_positive_float(far_km, 'far_km')
    if local_r >= far_r:
        raise ValueError(
            f'Expected finite 0 < local_km < far_km, got local_km={local_km}, '
            f'far_km={far_km}.'
        )
    max_p = _validate_positive_int(max_pairs, 'max_pairs', minimum=1)

    # Permute working order via seed so k-NN tie-breaking is invariant to input order.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_pts)
    lon_p = lon_arr[perm]
    lat_p = lat_arr[perm]
    emb_p = emb[perm]
    unit_emb = _l2_normalize_rows(emb_p)
    xyz = _lonlat_to_unit_xyz(lon_p, lat_p)
    cos_far_thresh = math.cos(min(far_r / EARTH_RADIUS_KM, math.pi))

    # Chunked cosine + geodesic k-NN avoids O(N^2) allocation and tracks exact far_max.
    chunk_size = 512
    local_hits = 0
    far_hits = 0
    recall_hits = 0
    exact_far_max = -np.inf
    col_idx = np.arange(n_pts)[None, :]
    for start in range(0, n_pts, chunk_size):
        stop = min(start + chunk_size, n_pts)
        rows = np.arange(stop - start)
        global_rows = np.arange(start, stop)

        sim = np.clip(unit_emb[start:stop] @ unit_emb.T, -1.0, 1.0)
        geo_dot = np.clip(xyz[start:stop] @ xyz.T, -1.0, 1.0)

        # Exact upper-triangle far-field maximum across all N*(N-1)/2 pairs.
        far_upper = (col_idx > global_rows[:, None]) & (geo_dot < cos_far_thresh)
        if np.any(far_upper):
            exact_far_max = max(exact_far_max, float(np.max(sim[far_upper])))

        sim[rows, global_rows] = -np.inf
        geo_dot[rows, global_rows] = -np.inf
        nbr_idx = np.argpartition(-sim, k_val - 1, axis=1)[:, :k_val]
        geo_nbr_idx = np.argpartition(-geo_dot, k_val - 1, axis=1)[:, :k_val]

        knn_dist = _haversine_km(
            lon_p[start:stop, None],
            lat_p[start:stop, None],
            lon_p[nbr_idx],
            lat_p[nbr_idx],
        )
        local_hits += int(np.sum(knn_dist <= local_r))
        far_hits += int(np.sum(knn_dist > far_r))
        recall_hits += sum(
            len(set(e_row).intersection(g_row))
            for e_row, g_row in zip(nbr_idx.tolist(), geo_nbr_idx.tolist(), strict=True)
        )

    total_knn = float(n_pts * k_val)
    geo_knn_recall = float(recall_hits) / total_knn
    knn_geo_purity = float(local_hits) / total_knn
    far_neighbor_rate = float(far_hits) / total_knn

    n_total_pairs = n_pts * (n_pts - 1) // 2
    if n_total_pairs <= max_p:
        pair_i, pair_j = np.triu_indices(n_pts, k=1)
        d_geo = _haversine_km(
            lon_p[pair_i], lat_p[pair_i], lon_p[pair_j], lat_p[pair_j]
        )
        cos_sim = np.clip(
            np.sum(unit_emb[pair_i] * unit_emb[pair_j], axis=1), -1.0, 1.0
        )
        emb_dist = np.linalg.norm(emb_p[pair_i] - emb_p[pair_j], axis=1)
        near_mask = d_geo <= far_r
        near_d_geo = d_geo[near_mask]
        near_emb_dist = emb_dist[near_mask]
        local_cos = cos_sim[d_geo <= local_r]
        far_cos = cos_sim[d_geo > far_r]
    else:
        pair_i = rng.integers(0, n_pts, size=max_p)
        offset = rng.integers(1, n_pts, size=max_p)
        pair_j = (pair_i + offset) % n_pts
        d_geo = _haversine_km(
            lon_p[pair_i], lat_p[pair_i], lon_p[pair_j], lat_p[pair_j]
        )
        cos_sim = np.clip(
            np.sum(unit_emb[pair_i] * unit_emb[pair_j], axis=1), -1.0, 1.0
        )
        emb_dist = np.linalg.norm(emb_p[pair_i] - emb_p[pair_j], axis=1)
        far_cos = cos_sim[d_geo > far_r]

        # Separate chord queries prevent subsampling near_pairs from starving local_cos.
        tree = KDTree(xyz)
        r_far = 2.0 * math.sin(min(far_r / (2.0 * EARTH_RADIUS_KM), 0.5 * math.pi))
        near_pairs = tree.query_pairs(r_far * (1.0 + 1e-9), output_type='ndarray')
        if near_pairs.shape[0] > max_p:
            sel = rng.choice(near_pairs.shape[0], size=max_p, replace=False)
            near_pairs = near_pairs[sel]
        ni = near_pairs[:, 0]
        nj = near_pairs[:, 1]
        near_d_all = _haversine_km(lon_p[ni], lat_p[ni], lon_p[nj], lat_p[nj])
        keep_near = near_d_all <= far_r
        ni = ni[keep_near]
        nj = nj[keep_near]
        near_d_geo = near_d_all[keep_near]
        near_emb_dist = np.linalg.norm(emb_p[ni] - emb_p[nj], axis=1)

        r_local = 2.0 * math.sin(min(local_r / (2.0 * EARTH_RADIUS_KM), 0.5 * math.pi))
        local_pairs = tree.query_pairs(r_local * (1.0 + 1e-9), output_type='ndarray')
        if local_pairs.shape[0] > max_p:
            sel_loc = rng.choice(local_pairs.shape[0], size=max_p, replace=False)
            local_pairs = local_pairs[sel_loc]
        li = local_pairs[:, 0]
        lj = local_pairs[:, 1]
        local_d = _haversine_km(lon_p[li], lat_p[li], lon_p[lj], lat_p[lj])
        keep_local = local_d <= local_r
        local_cos = np.clip(
            np.sum(unit_emb[li[keep_local]] * unit_emb[lj[keep_local]], axis=1),
            -1.0,
            1.0,
        )

    if far_cos.shape[0] == 0:
        far_p99 = float('nan')
        far_max = float('nan')
        mean_far_abs = 0.0
    else:
        far_p99 = float(np.percentile(far_cos, 99.0))
        far_max = max(float(np.max(far_cos)), exact_far_max)
        mean_far_abs = float(np.mean(np.abs(far_cos)))

    if local_cos.shape[0] == 0 or mean_far_abs <= 0.0:
        kernel_ratio = float('nan')
    else:
        kernel_ratio = float(np.mean(local_cos)) / mean_far_abs

    return {
        'far_field_sidelobe_p99': far_p99,
        'far_field_sidelobe_max': far_max,
        'geo_knn_recall': geo_knn_recall,
        'knn_geo_purity': knn_geo_purity,
        'far_neighbor_rate': far_neighbor_rate,
        'distance_spearman_local': _safe_spearman(near_d_geo, near_emb_dist),
        'distance_spearman_global': _safe_spearman(d_geo, emb_dist),
        'local_to_global_kernel_ratio': kernel_ratio,
    }


def analyze_spectral_and_locality(
    encoder: 'LocationEncoder',
    *,
    lmax: int = 32,
    oversample: int = 1,
    n_points: int = 1024,
    k: int = 10,
    local_km: float = 500.0,
    far_km: float = 2000.0,
    land_only: bool = False,
    include_antarctica: bool = True,
    include_sht: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Run spherical harmonic, eigenspectrum rank, uniformity, and locality analyses.

    Convenience wrapper combining scalar summaries from
    :func:`spherical_harmonic_power_spectrum`, :func:`alpha_req`,
    :func:`effective_rank`, :func:`hyperspherical_uniformity`,
    :func:`weight_stable_rank` (when *encoder* is a :class:`torch.nn.Module`), and
    :func:`spatial_locality_metrics` into a single flat dictionary.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        lmax: Maximum spherical harmonic degree for spectral analysis.
        oversample: Quadrature oversampling factor for SHT anti-aliasing.
        n_points: Number of uniform-area sample points for eigenspectrum,
            uniformity, and locality metrics.
        k: Number of embedding nearest neighbors for locality metrics.
        local_km: Local neighborhood radius in kilometres.
        far_km: Far-field geodesic threshold in kilometres.
        land_only: If ``True``, restrict eigenspectrum, uniformity, and locality
            coordinates strictly to terrestrial land. Recommended for
            land-trained encoders.
        include_antarctica: Whether Antarctica counts as land when ``land_only=True``.
        include_sht: If ``True``, run full-sphere Gauss-Legendre SHT. Set to
            ``False`` for land-only encoders so open-ocean coordinates are not
            evaluated (SHT fields are returned as ``nan``).
        year: Optional scalar observation year broadcast to all sampled points.
        month: Optional scalar observation month (1--12) broadcast to all points.
        seed: Random seed for reproducible sphere and pair sampling.

    Returns:
        Flat dictionary mapping scalar metric names to Python floats, including
        ``'n_points'`` and ``'embed_dim'``.

    Raises:
        ValueError: If any parameter is invalid.
    """
    lmax_val = _validate_positive_int(lmax, 'lmax', minimum=1)
    osamp = _validate_positive_int(oversample, 'oversample', minimum=1)
    n_pts = _validate_positive_int(n_points, 'n_points', minimum=2)
    k_val = _validate_positive_int(k, 'k', minimum=1)
    if k_val >= n_pts:
        raise ValueError(f'k must satisfy 1 <= k < {n_pts}, got {k}.')
    local_r = _validate_positive_float(local_km, 'local_km')
    far_r = _validate_positive_float(far_km, 'far_km')
    if local_r >= far_r:
        raise ValueError(
            f'Expected finite 0 < local_km < far_km, got local_km={local_km}, '
            f'far_km={far_km}.'
        )
    land_val = _validate_bool(land_only, name='land_only')
    antarctica_val = _validate_bool(include_antarctica, name='include_antarctica')
    sht_val = _validate_bool(include_sht, name='include_sht')

    if sht_val:
        sh = spherical_harmonic_power_spectrum(
            encoder,
            lmax=lmax_val,
            oversample=osamp,
            year=year,
            month=month,
            normalize=False,
        )
    else:
        nan = float('nan')
        sh = {
            'l_90': nan,
            'l_95': nan,
            'l_99': nan,
            'nyquist_km_95': nan,
            'spectral_decay_slope': nan,
            'spectral_entropy': nan,
            'captured_energy_fraction': nan,
        }

    if land_val:
        lon, lat = _sample_land_points(
            n_pts, include_antarctica=antarctica_val, seed=seed
        )
    else:
        lon, lat = sample_sphere_points(n_pts, seed=seed)
    year_arr = None if year is None else np.full(n_pts, float(year), dtype=np.float64)
    month_arr = (
        None if month is None else np.full(n_pts, float(month), dtype=np.float64)
    )
    emb = _to_float64_2d(encoder.encode(lon, lat, year=year_arr, month=month_arr))

    locality = spatial_locality_metrics(
        lon, lat, emb, k=k_val, local_km=local_r, far_km=far_r, seed=seed
    )

    if isinstance(encoder, nn.Module):
        wsr = weight_stable_rank(encoder)
        mean_sr = float(wsr['mean_stable_rank'])
        min_sr = float(wsr['min_stable_rank'])
        max_sr = float(wsr['max_stable_rank'])
        n_wm = float(wsr['n_weight_matrices'])
    else:
        mean_sr = float('nan')
        min_sr = float('nan')
        max_sr = float('nan')
        n_wm = 0.0

    return {
        'l_90': float(sh['l_90']),
        'l_95': float(sh['l_95']),
        'l_99': float(sh['l_99']),
        'nyquist_km_95': float(sh['nyquist_km_95']),
        'spectral_decay_slope': float(sh['spectral_decay_slope']),
        'spectral_entropy': float(sh['spectral_entropy']),
        'captured_energy_fraction': float(sh['captured_energy_fraction']),
        'alpha_req': alpha_req(emb),
        'effective_rank': effective_rank(emb),
        'hyperspherical_uniformity': hyperspherical_uniformity(emb, seed=seed),
        'mean_stable_rank': mean_sr,
        'min_stable_rank': min_sr,
        'max_stable_rank': max_sr,
        'n_weight_matrices': n_wm,
        'far_field_sidelobe_p99': locality['far_field_sidelobe_p99'],
        'far_field_sidelobe_max': locality['far_field_sidelobe_max'],
        'geo_knn_recall': locality['geo_knn_recall'],
        'knn_geo_purity': locality['knn_geo_purity'],
        'far_neighbor_rate': locality['far_neighbor_rate'],
        'distance_spearman_local': locality['distance_spearman_local'],
        'distance_spearman_global': locality['distance_spearman_global'],
        'local_to_global_kernel_ratio': locality['local_to_global_kernel_ratio'],
        'n_points': float(n_pts),
        'embed_dim': float(emb.shape[1]),
    }


__all__ = (
    'alpha_req',
    'analyze_spectral_and_locality',
    'effective_rank',
    'hyperspherical_uniformity',
    'spatial_locality_metrics',
    'spherical_harmonic_power_spectrum',
    'weight_stable_rank',
)
