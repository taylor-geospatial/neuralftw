# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Spherical harmonic spectrum, eigenspectrum rank, and spatial locality metrics."""

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import KDTree
from scipy.special import logsumexp, sph_harm_y
from scipy.stats import spearmanr
from torch import Tensor, nn

from .variogram import EARTH_RADIUS_KM, _haversine_km, sample_sphere_points

if TYPE_CHECKING:
    from ..models._base import LocationEncoder

_REL_ENERGY_TOL: float = 1e-12
_REL_DEGENERATE_TOL: float = 1e-24


def _to_float64_2d(
    embeddings: NDArray[np.floating[Any]] | Tensor,
) -> NDArray[np.float64]:
    """Validate and convert a 2D embedding array or tensor to float64."""
    if isinstance(embeddings, Tensor):
        arr = embeddings.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(
            'embeddings must be a 2D array with at least 2 samples and 1 feature.'
        )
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
    scale = float(np.mean(arr * arr))
    centered = arr - arr.mean(axis=0, keepdims=True)
    if standardize:
        sd = centered.std(axis=0)
        active = sd > 1e-8
        if not np.any(active):
            return np.empty(0, dtype=np.float64)
        centered = centered[:, active] / sd[active]
        scale = 1.0

    n_samples, n_features = centered.shape
    if n_samples >= n_features:
        gram = (centered.T @ centered) / float(n_samples)
    else:
        gram = (centered @ centered.T) / float(n_samples)
    eigvals = np.linalg.eigvalsh(gram)[::-1]
    if eigvals[0] <= _REL_DEGENERATE_TOL * scale:
        return np.empty(0, dtype=np.float64)
    return eigvals[eigvals > _REL_ENERGY_TOL * eigvals[0]]


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Compute Spearman rank correlation, returning nan for <2 or constant inputs."""
    if x.shape[0] < 2 or float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
        return float('nan')
    result: Any = spearmanr(x, y)
    return float(result.statistic)


def spherical_harmonic_power_spectrum(
    encoder: 'LocationEncoder',
    *,
    lmax: int = 32,
    year: float | None = None,
    month: float | None = None,
    normalize: bool = False,
) -> dict[str, Any]:
    """Compute the spherical harmonic angular power spectrum of a location encoder.

    Evaluates *encoder* on an exact Gauss-Legendre latitude and uniform longitude
    quadrature grid (``(lmax + 1) x (2 * lmax + 2)`` points) and projects the
    embeddings onto orthonormal complex spherical harmonics ``Y_l^m`` up to degree
    *lmax*. The angular power spectrum at degree ``l`` is:

    ``C_l = (1 / (2l + 1)) * sum_{m=-l}^{l} sum_{d=1}^{D} |a_{lm}^{(d)}|^2``

    Effective spherical bandwidth degrees ``l_90``, ``l_95``, and ``l_99`` are
    defined from cumulative Parseval degree energy ``E_l = (2l + 1) * C_l`` over
    non-DC degrees ``l >= 1``.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        lmax: Maximum spherical harmonic degree (must be at least ``1``).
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
            - ``'nyquist_km_95'``: Characteristic spatial wavelength
              ``pi * EARTH_RADIUS_KM / l_95`` in km (``nan`` if ``l_95 == 0``).
            - ``'spectral_decay_slope'``: Positive decay exponent ``beta`` from OLS
              fit ``log(C_l) ~ -beta * log(l)`` over positive ``l >= 1`` bins
              (``nan`` if fewer than 2 positive bins).
            - ``'spectral_entropy'``: Normalized Shannon entropy
              ``H(p_l) / log(lmax + 1)`` in ``[0, 1]`` (``nan`` if total power is 0).

    Raises:
        ValueError: If *lmax* is less than 1 or *encoder* returns malformed
            embeddings.
    """
    if lmax < 1:
        raise ValueError(f'lmax must be at least 1, got {lmax}.')

    n_lat = lmax + 1
    n_lon = 2 * lmax + 2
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
    # Real field: rfft captures m = 0..lmax; negative orders satisfy |a_{l,-m}| = |a_{l,m}|.
    lon_fft = (2.0 * np.pi / float(n_lon)) * np.fft.rfft(field, axis=1)

    degrees = np.arange(lmax + 1, dtype=np.int64)
    energy = np.zeros(lmax + 1, dtype=np.float64)
    power = np.zeros(lmax + 1, dtype=np.float64)
    for degree in range(lmax + 1):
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
    non_dc_energy = energy[1:]
    non_dc_sum = float(np.sum(non_dc_energy))
    if non_dc_sum <= _REL_ENERGY_TOL * total_energy:
        l_90 = 0
        l_95 = 0
        l_99 = 0
        nyquist_km_95 = float('nan')
        decay_slope = float('nan')
    else:
        cum_frac = np.cumsum(non_dc_energy) / non_dc_sum
        l_90 = min(int(np.searchsorted(cum_frac, 0.90, side='left')) + 1, lmax)
        l_95 = min(int(np.searchsorted(cum_frac, 0.95, side='left')) + 1, lmax)
        l_99 = min(int(np.searchsorted(cum_frac, 0.99, side='left')) + 1, lmax)
        nyquist_km_95 = float(np.pi * EARTH_RADIUS_KM / float(l_95))

        non_dc_power = power[1:]
        max_non_dc_power = float(np.max(non_dc_power))
        pos_mask = non_dc_power > _REL_ENERGY_TOL * max_non_dc_power
        decay_slope = _log_log_decay_slope(
            degrees[1:][pos_mask].astype(np.float64), non_dc_power[pos_mask]
        )

    total_power = float(np.sum(power))
    if total_power <= 0.0:
        spectral_entropy = float('nan')
    else:
        probs = power / total_power
        pos_probs = probs[probs > 0.0]
        raw_entropy = float(-np.sum(pos_probs * np.log(pos_probs)))
        spectral_entropy = float(
            np.clip(raw_entropy / np.log(float(lmax + 1)), 0.0, 1.0)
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
    }


def alpha_req(
    embeddings: NDArray[np.floating[Any]] | Tensor,
    *,
    min_rank: int = 1,
    max_rank: int | None = None,
) -> float:
    """Compute the alpha-ReQ eigenspectrum power-law decay exponent in float64.

    Fits ``log(lambda_k) ~ -alpha * log(k)`` via ordinary least squares over the
    descending positive eigenvalues ``lambda_k`` of the centered sample covariance
    matrix for 1-indexed ranks ``k in [min_rank, max_rank]``.

    Args:
        embeddings: 2D array or PyTorch tensor of shape ``(N, D)`` with ``N >= 2``.
        min_rank: Inclusive 1-based starting eigenvalue rank (must be at least ``1``).
        max_rank: Optional inclusive 1-based ending eigenvalue rank (must be at least
            *min_rank* when specified).

    Returns:
        Positive decay exponent ``alpha`` as a Python float, or ``nan`` if fewer than
        2 positive eigenvalues fall within ``[min_rank, max_rank]``.

    Raises:
        ValueError: If *embeddings* is invalid or rank bounds are out of range.
    """
    if min_rank < 1:
        raise ValueError(f'min_rank must be at least 1, got {min_rank}.')
    if max_rank is not None and max_rank < min_rank:
        raise ValueError(f'max_rank must be >= min_rank ({min_rank}), got {max_rank}.')

    pos = _covariance_eigvals(embeddings, standardize=False)
    start = min_rank - 1
    stop = pos.shape[0] if max_rank is None else min(max_rank, pos.shape[0])
    selected = pos[start:stop]
    if selected.shape[0] < 2:
        return float('nan')
    ranks = np.arange(min_rank, min_rank + selected.shape[0], dtype=np.float64)
    return _log_log_decay_slope(ranks, selected)


def effective_rank(
    embeddings: NDArray[np.floating[Any]] | Tensor, *, standardize: bool = False
) -> float:
    """Compute the Roy-Vetterli / RankMe entropy effective rank in float64.

    Computes ``exp(-sum_i p_i log(p_i))`` where ``p_i = lambda_i / sum_j lambda_j``
    are normalized positive eigenvalues of the centered sample covariance matrix.

    Args:
        embeddings: 2D array or PyTorch tensor of shape ``(N, D)`` with ``N >= 2``.
        standardize: If ``True``, standardize non-constant columns (``std > 1e-8``)
            before computing the covariance eigenspectrum.

    Returns:
        Entropy effective rank as a Python float, or ``nan`` if all dimensions have
        zero variance.

    Raises:
        ValueError: If *embeddings* is not a 2D array/tensor with at least 2 samples
            and 1 feature.
    """
    pos = _covariance_eigvals(embeddings, standardize=standardize)
    if pos.shape[0] == 0:
        return float('nan')
    probs = pos / float(np.sum(pos))
    return float(np.exp(-np.sum(probs * np.log(probs))))


def weight_stable_rank(module: nn.Module) -> dict[str, Any]:
    """Compute stable rank ``||W||_F^2 / ||W||_2^2`` across 2D parameter matrices.

    Inspects all 2D parameter tensors in ``module.named_parameters()`` in float64
    on CPU and summarizes their stable ranks.

    Args:
        module: PyTorch :class:`torch.nn.Module` to inspect.

    Returns:
        Dictionary with keys ``'mean_stable_rank'``, ``'min_stable_rank'``,
        ``'max_stable_rank'`` (all ``nan`` when no 2D weight tensors exist),
        ``'n_weight_matrices'`` (int count), and ``'per_layer'``
        (``dict[str, float]`` mapping parameter name to stable rank).

    Raises:
        TypeError: If *module* is not a :class:`torch.nn.Module`.
    """
    if not isinstance(module, nn.Module):
        raise TypeError(f'Expected an nn.Module, got {type(module).__name__}.')

    per_layer: dict[str, float] = {}
    for name, param in module.named_parameters():
        if param.ndim != 2:
            continue
        mat = param.detach().cpu().to(dtype=torch.float64).numpy()
        svals = np.linalg.svd(mat, compute_uv=False)
        if svals.size == 0 or svals[0] <= 0.0:
            per_layer[name] = 0.0
        else:
            per_layer[name] = float(np.sum(svals * svals) / (svals[0] * svals[0]))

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
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f't must be finite and positive, got {t}.')
    if max_samples < 2:
        raise ValueError(f'max_samples must be at least 2, got {max_samples}.')

    if arr.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(arr.shape[0], size=max_samples, replace=False)
        arr = arr[idx]

    unit = _l2_normalize_rows(arr)
    sq_norms = np.sum(unit * unit, axis=1)
    sq_dists = np.maximum(
        0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (unit @ unit.T)
    )
    iu, ju = np.triu_indices(unit.shape[0], k=1)
    pair_sq = sq_dists[iu, ju]
    return float(logsumexp(-t * pair_sq) - np.log(float(pair_sq.size)))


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

    Evaluates embedding k-nearest-neighbor geographic locality alongside pairwise
    far-field cosine sidelobes, local-vs-global distance rank preservation, and the
    local-to-global kernel contrast ratio.

    Args:
        lon: 1D array of longitudes in WGS84 degrees.
        lat: 1D array of latitudes in WGS84 degrees.
        embeddings: 2D array or PyTorch tensor of shape ``(N, D)`` matching *lon*
            and *lat*.
        k: Number of embedding nearest neighbors per point (``1 <= k < N``).
        local_km: Local neighborhood radius in kilometres.
        far_km: Far-field geodesic threshold in kilometres (``far_km > local_km``).
        max_pairs: Maximum number of sampled point pairs for pairwise statistics.
        seed: Random seed for reproducible pair subsampling.

    Returns:
        Dictionary containing:
            - ``'far_field_sidelobe_p99'``: 99th percentile cosine similarity over
              pairs with geodesic distance ``> far_km`` (``nan`` if none).
            - ``'far_field_sidelobe_max'``: Maximum cosine similarity over pairs
              with geodesic distance ``> far_km`` (``nan`` if none).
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
        ValueError: If coordinate/embedding shapes, *k*, distance thresholds, or
            *max_pairs* are invalid.
    """
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    emb = _to_float64_2d(embeddings)
    if lon_arr.ndim != 1 or lat_arr.ndim != 1 or lon_arr.shape != lat_arr.shape:
        raise ValueError('lon and lat must be 1D arrays of equal length.')
    n_pts = lon_arr.shape[0]
    if emb.shape[0] != n_pts:
        raise ValueError(
            f'embeddings row count ({emb.shape[0]}) must match lon/lat ({n_pts}).'
        )
    if k < 1 or k >= n_pts:
        raise ValueError(f'k must satisfy 1 <= k < {n_pts}, got {k}.')
    if not (np.isfinite(local_km) and np.isfinite(far_km) and 0.0 < local_km < far_km):
        raise ValueError(
            f'Expected finite 0 < local_km < far_km, got local_km={local_km}, '
            f'far_km={far_km}.'
        )
    if max_pairs < 1:
        raise ValueError(f'max_pairs must be positive, got {max_pairs}.')

    unit_emb = _l2_normalize_rows(emb)

    # Chunked cosine k-NN avoids O(N^2) full matrix allocation for large N.
    chunk_size = 512
    local_hits = 0
    far_hits = 0
    for start in range(0, n_pts, chunk_size):
        stop = min(start + chunk_size, n_pts)
        sim = unit_emb[start:stop] @ unit_emb.T
        sim[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        nbr_idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        knn_dist = _haversine_km(
            lon_arr[start:stop, None],
            lat_arr[start:stop, None],
            lon_arr[nbr_idx],
            lat_arr[nbr_idx],
        )
        local_hits += int(np.sum(knn_dist <= local_km))
        far_hits += int(np.sum(knn_dist > far_km))

    total_knn = float(n_pts * k)
    knn_geo_purity = float(local_hits) / total_knn
    far_neighbor_rate = float(far_hits) / total_knn

    n_total_pairs = n_pts * (n_pts - 1) // 2
    rng = np.random.default_rng(seed)
    if n_total_pairs <= max_pairs:
        pair_i, pair_j = np.triu_indices(n_pts, k=1)
        d_geo = _haversine_km(
            lon_arr[pair_i], lat_arr[pair_i], lon_arr[pair_j], lat_arr[pair_j]
        )
        cos_sim = np.clip(
            np.sum(unit_emb[pair_i] * unit_emb[pair_j], axis=1), -1.0, 1.0
        )
        emb_dist = np.linalg.norm(emb[pair_i] - emb[pair_j], axis=1)
        near_mask = d_geo <= far_km
        near_d_geo = d_geo[near_mask]
        near_emb_dist = emb_dist[near_mask]
        local_cos = cos_sim[d_geo <= local_km]
        far_cos = cos_sim[d_geo > far_km]
    else:
        pair_i = rng.integers(0, n_pts, size=max_pairs)
        offset = rng.integers(1, n_pts, size=max_pairs)
        pair_j = (pair_i + offset) % n_pts
        d_geo = _haversine_km(
            lon_arr[pair_i], lat_arr[pair_i], lon_arr[pair_j], lat_arr[pair_j]
        )
        cos_sim = np.clip(
            np.sum(unit_emb[pair_i] * unit_emb[pair_j], axis=1), -1.0, 1.0
        )
        emb_dist = np.linalg.norm(emb[pair_i] - emb[pair_j], axis=1)
        far_cos = cos_sim[d_geo > far_km]

        # Exact spherical chord query ensures well-populated local statistics even
        # when local pairs represent <1% of all sphere pairs.
        xyz = _lonlat_to_unit_xyz(lon_arr, lat_arr)
        r_far = 2.0 * float(np.sin(min(far_km / (2.0 * EARTH_RADIUS_KM), 0.5 * np.pi)))
        near_pairs = KDTree(xyz).query_pairs(
            r_far * (1.0 + 1e-9), output_type='ndarray'
        )
        if near_pairs.shape[0] > max_pairs:
            sel = rng.choice(near_pairs.shape[0], size=max_pairs, replace=False)
            near_pairs = near_pairs[sel]
        ni = near_pairs[:, 0]
        nj = near_pairs[:, 1]
        near_d_all = _haversine_km(lon_arr[ni], lat_arr[ni], lon_arr[nj], lat_arr[nj])
        keep_near = near_d_all <= far_km
        ni = ni[keep_near]
        nj = nj[keep_near]
        near_d_geo = near_d_all[keep_near]
        near_emb_dist = np.linalg.norm(emb[ni] - emb[nj], axis=1)
        keep_local = near_d_geo <= local_km
        local_cos = np.clip(
            np.sum(unit_emb[ni[keep_local]] * unit_emb[nj[keep_local]], axis=1),
            -1.0,
            1.0,
        )

    if far_cos.shape[0] == 0:
        far_p99 = float('nan')
        far_max = float('nan')
        mean_far_abs = 0.0
    else:
        far_p99 = float(np.percentile(far_cos, 99.0))
        far_max = float(np.max(far_cos))
        mean_far_abs = float(np.mean(np.abs(far_cos)))

    if local_cos.shape[0] == 0 or mean_far_abs <= 0.0:
        kernel_ratio = float('nan')
    else:
        kernel_ratio = float(np.mean(local_cos)) / mean_far_abs

    return {
        'far_field_sidelobe_p99': far_p99,
        'far_field_sidelobe_max': far_max,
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
    n_points: int = 512,
    k: int = 10,
    local_km: float = 500.0,
    far_km: float = 2000.0,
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
        n_points: Number of uniform-area spherical sample points for eigenspectrum,
            uniformity, and locality metrics.
        k: Number of embedding nearest neighbors for locality metrics.
        local_km: Local neighborhood radius in kilometres.
        far_km: Far-field geodesic threshold in kilometres.
        year: Optional scalar observation year broadcast to all sampled points.
        month: Optional scalar observation month (1--12) broadcast to all points.
        seed: Random seed for reproducible sphere and pair sampling.

    Returns:
        Flat dictionary mapping scalar metric names to Python floats, including
        ``'n_points'`` and ``'embed_dim'``.

    Raises:
        ValueError: If any parameter is invalid.
    """
    if n_points < 2:
        raise ValueError(f'n_points must be at least 2, got {n_points}.')

    sh = spherical_harmonic_power_spectrum(
        encoder, lmax=lmax, year=year, month=month, normalize=False
    )

    lon, lat = sample_sphere_points(n_points, seed=seed)
    year_arr = (
        None if year is None else np.full(n_points, float(year), dtype=np.float64)
    )
    month_arr = (
        None if month is None else np.full(n_points, float(month), dtype=np.float64)
    )
    emb = _to_float64_2d(encoder.encode(lon, lat, year=year_arr, month=month_arr))

    locality = spatial_locality_metrics(
        lon, lat, emb, k=k, local_km=local_km, far_km=far_km, seed=seed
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
        'alpha_req': alpha_req(emb),
        'effective_rank': effective_rank(emb),
        'hyperspherical_uniformity': hyperspherical_uniformity(emb, seed=seed),
        'mean_stable_rank': mean_sr,
        'min_stable_rank': min_sr,
        'max_stable_rank': max_sr,
        'n_weight_matrices': n_wm,
        'far_field_sidelobe_p99': locality['far_field_sidelobe_p99'],
        'far_field_sidelobe_max': locality['far_field_sidelobe_max'],
        'knn_geo_purity': locality['knn_geo_purity'],
        'far_neighbor_rate': locality['far_neighbor_rate'],
        'distance_spearman_local': locality['distance_spearman_local'],
        'distance_spearman_global': locality['distance_spearman_global'],
        'local_to_global_kernel_ratio': locality['local_to_global_kernel_ratio'],
        'n_points': float(n_points),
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
