# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Multi-scale local dimensionality, variance decay, and pointwise LID heterogeneity."""

import math
import numbers
import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from ..viz import make_land_mask
from .alignment import (
    DistanceMetric,
    _displace_geodesic,
    _encode_with_temporal,
    _pairwise_distances,
    _sample_equal_area_points,
    _sample_land_points,
    _to_float64_2d,
    _validate_bool,
    _validate_int_range,
    _validate_metric,
    _validate_temporal_scalar,
)
from .variogram import EARTH_RADIUS_KM

if TYPE_CHECKING:
    from ..models._base import LocationEncoder

_REL_EIG_TOL: float = 1e-12
_MAX_RADIUS_KM: float = math.pi * EARTH_RADIUS_KM
_MAX_LAND_DISK_ATTEMPTS: int = 12


def _validate_positive_float(value: Any, *, name: str) -> float:
    """Validate that *value* is a finite non-boolean positive real number."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(val := float(value))
        or val <= 0.0
    ):
        raise ValueError(f'{name} must be finite and positive, got {value!r}.')
    return val


def _validate_radii_km(
    radii_km: Sequence[float] | NDArray[np.floating[Any]],
) -> tuple[float, ...]:
    """Validate and sort a non-empty sequence of distinct spherical disk radii."""
    if isinstance(radii_km, (str, bytes)):
        raise TypeError('radii_km must be a non-empty 1D sequence of positive floats.')
    if isinstance(radii_km, np.ndarray):
        if radii_km.ndim != 1 or radii_km.size == 0:
            raise ValueError(
                'radii_km must be a non-empty 1D sequence of positive floats.'
            )
        items: Sequence[Any] = radii_km.tolist()
    elif isinstance(radii_km, Sequence):
        if len(radii_km) == 0:
            raise ValueError(
                'radii_km must be a non-empty 1D sequence of positive floats.'
            )
        items = radii_km
    else:
        raise TypeError('radii_km must be a non-empty 1D sequence of positive floats.')

    validated: list[float] = []
    seen: set[float] = set()
    for raw in items:
        rad = _validate_positive_float(raw, name='radii_km element')
        if rad >= _MAX_RADIUS_KM:
            raise ValueError(
                f'radii_km elements must be < pi * R ({_MAX_RADIUS_KM:.1f} km), '
                f'got {rad!r}.'
            )
        if rad in seen:
            raise ValueError(
                f'radii_km must not contain duplicate values, got {rad!r}.'
            )
        seen.add(rad)
        validated.append(rad)
    return tuple(sorted(validated))


def _safe_ratio(num: float, den: float) -> float:
    """Divide finite non-negative floats, returning ``nan`` on invalid or zero den."""
    if not (math.isfinite(num) and math.isfinite(den)) or den <= 0.0:
        return float('nan')
    return num / den


def _nan_median_and_spread(values: NDArray[np.float64]) -> tuple[float, float, float]:
    """Return ``(median, p10, p90)`` ignoring non-finite entries without warnings."""
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        nan = float('nan')
        return nan, nan, nan
    p10, med, p90 = np.percentile(valid, [10.0, 50.0, 90.0])
    return float(med), float(p10), float(p90)


def _sample_spherical_disks(
    lon_centers: NDArray[np.float64],
    lat_centers: NDArray[np.float64],
    radius_km: float,
    n_samples_per_disk: int,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample exact area-uniform points inside geodesic disks on the unit sphere."""
    # Seed deterministically from (seed, radius_km bit pattern) so output is
    # invariant to the order of radii_km.
    rad_bits = struct.unpack('>Q', struct.pack('>d', float(radius_km)))[0]
    rng = np.random.default_rng(np.random.SeedSequence([seed, rad_bits]))
    n_centers = lon_centers.shape[0]
    cos_r = math.cos(radius_km / EARTH_RADIUS_KM)
    u = rng.uniform(0.0, 1.0, size=(n_centers, n_samples_per_disk))
    ang = np.arccos(np.clip(1.0 - u * (1.0 - cos_r), -1.0, 1.0))
    bearings = rng.uniform(0.0, 2.0 * math.pi, size=(n_centers, n_samples_per_disk))
    return _displace_geodesic(lon_centers[:, None], lat_centers[:, None], ang, bearings)


def _sample_land_disks(
    lon_centers: NDArray[np.float64],
    lat_centers: NDArray[np.float64],
    radius_km: float,
    n_samples_per_disk: int,
    *,
    include_antarctica: bool,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample area-uniform geodesic disk points strictly filtered to terrestrial land."""
    rad_bits = struct.unpack('>Q', struct.pack('>d', float(radius_km)))[0]
    rng = np.random.default_rng(np.random.SeedSequence([seed, rad_bits]))
    n_centers = lon_centers.shape[0]
    cos_r = math.cos(radius_km / EARTH_RADIUS_KM)

    out_lon = np.empty((n_centers, n_samples_per_disk), dtype=np.float64)
    out_lat = np.empty((n_centers, n_samples_per_disk), dtype=np.float64)
    filled = np.zeros(n_centers, dtype=np.int64)

    batch_k = max(n_samples_per_disk * 4, 32)
    max_batch_k = max(n_samples_per_disk * 16, 256)
    for _ in range(_MAX_LAND_DISK_ATTEMPTS):
        active = np.flatnonzero(filled < n_samples_per_disk)
        if active.size == 0:
            break
        u = rng.uniform(0.0, 1.0, size=(active.size, batch_k))
        ang = np.arccos(np.clip(1.0 - u * (1.0 - cos_r), -1.0, 1.0))
        bearings = rng.uniform(0.0, 2.0 * math.pi, size=(active.size, batch_k))
        dlon, dlat = _displace_geodesic(
            lon_centers[active, None], lat_centers[active, None], ang, bearings
        )
        mask = make_land_mask(dlon, dlat, include_antarctica=include_antarctica)
        for row_i, center_idx in enumerate(active):
            valid_lon = dlon[row_i, mask[row_i]]
            valid_lat = dlat[row_i, mask[row_i]]
            if valid_lon.size == 0:
                continue
            start = int(filled[center_idx])
            take = min(n_samples_per_disk - start, int(valid_lon.size))
            out_lon[center_idx, start : start + take] = valid_lon[:take]
            out_lat[center_idx, start : start + take] = valid_lat[:take]
            filled[center_idx] = start + take
        batch_k = min(batch_k * 2, max_batch_k)

    # Tiny isolated islands at large radius may not accumulate q distinct land hits;
    # resample from already-collected land points (or center) so zero water enters.
    incomplete = np.flatnonzero(filled < n_samples_per_disk)
    for center_idx in incomplete:
        have = int(filled[center_idx])
        need = n_samples_per_disk - have
        if have > 0:
            pick = rng.integers(0, have, size=need)
            out_lon[center_idx, have:] = out_lon[center_idx, pick]
            out_lat[center_idx, have:] = out_lat[center_idx, pick]
        else:
            out_lon[center_idx, :] = lon_centers[center_idx]
            out_lat[center_idx, :] = lat_centers[center_idx]
    return out_lon, out_lat


def _batched_local_effective_ranks(
    within_raw: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Compute per-disk entropy effective ranks and exact constant-disk fraction.

    Operates directly on per-disk shifted residuals (before any global scaling)
    so small-amplitude disks do not suffer cancellation or underflow.
    """
    n_centers, n_per_disk, dim = within_raw.shape
    disk_max = np.max(np.abs(within_raw), axis=(1, 2))
    nonzero = disk_max > 0.0
    const_frac = float(np.mean(~nonzero))
    local_ers = np.zeros(n_centers, dtype=np.float64)
    if not np.any(nonzero):
        return local_ers, const_frac

    nz = within_raw[nonzero] / disk_max[nonzero, None, None]
    if n_per_disk <= dim:
        grams = np.einsum('nqd,nrd->nqr', nz, nz)
    else:
        grams = np.einsum('nqd,nqe->nde', nz, nz)
    eigvals = np.maximum(np.linalg.eigvalsh(grams), 0.0)
    max_eig = eigvals[:, -1:]
    masked = np.where(eigvals > (_REL_EIG_TOL * max_eig), eigvals, 0.0)
    probs = masked / np.sum(masked, axis=1, keepdims=True)
    log_probs = np.where(probs > 0.0, np.log(np.where(probs > 0.0, probs, 1.0)), 0.0)
    local_ers[nonzero] = np.exp(-np.sum(probs * log_probs, axis=1))
    return local_ers, const_frac


def pointwise_local_intrinsic_dim(
    embeddings: NDArray[np.floating[Any]] | Tensor,
    *,
    k: int = 20,
    metric: DistanceMetric = 'euclidean',
) -> dict[str, Any]:
    """Compute pointwise Levina-Bickel *k*-NN MLE Local Intrinsic Dimension (LID).

    For each sample ``i`` with strictly positive sorted *k*-nearest neighbor
    distances ``0 < d_1 <= ... <= d_k``, computes:

    ``LID_k(i) = ((1 / (k - 1)) * sum_{j=1}^{k-1} log(d_k(i) / d_j(i)))^(-1)``

    Points with duplicate neighbors (``d_j == 0``) or equidistant neighbors
    (``d_1 == d_k``) receive ``nan`` and are counted in ``zero_distance_fraction``.

    Args:
        embeddings: Finite real 2D array or tensor of shape ``(N, D)`` with
            ``N >= 3``.
        k: Number of nearest neighbors (``2 <= k < N``).
        metric: Pairwise distance metric (``'euclidean'`` or ``'cosine'``).

    Returns:
        Dictionary with keys ``lid_values`` (float64 array of shape ``(N,)``),
        ``lid_median``, ``lid_p90_p10_ratio``, and ``zero_distance_fraction``.

    Raises:
        ValueError: If *embeddings* has fewer than 3 samples, non-finite values,
            or invalid *k* / *metric*.
    """
    arr = _to_float64_2d(embeddings, name='embeddings')
    n = arr.shape[0]
    if n < 3:
        raise ValueError(f'embeddings must have at least 3 samples, got {n}.')
    k_val = _validate_int_range(k, name='k', minimum=2, maximum=n - 1)
    metric_val = _validate_metric(metric)

    dists = _pairwise_distances(arr, metric_val)
    np.fill_diagonal(dists, np.inf)
    topk = np.partition(dists, k_val - 1, axis=1)[:, :k_val]
    topk.sort(axis=1)

    dk = topk[:, -1]
    d_inner = topk[:, :-1]
    pos_mask = (dk > 0.0) & np.all(d_inner > 0.0, axis=1)
    inv_lid = np.full(n, np.nan, dtype=np.float64)
    if np.any(pos_mask):
        logs = np.log(dk[pos_mask, None] / d_inner[pos_mask])
        inv_lid[pos_mask] = np.mean(logs, axis=1)

    valid_lid = np.isfinite(inv_lid) & (inv_lid > 0.0)
    lid_values = np.full(n, np.nan, dtype=np.float64)
    lid_values[valid_lid] = 1.0 / inv_lid[valid_lid]

    med, p10, p90 = _nan_median_and_spread(lid_values)
    zero_frac = float(np.mean(~valid_lid))

    return {
        'lid_values': lid_values,
        'lid_median': med,
        'lid_p90_p10_ratio': _safe_ratio(p90, p10),
        'zero_distance_fraction': zero_frac,
    }


def _spatial_lid_from_embeddings(
    emb: NDArray[np.float64],
    lon: NDArray[np.float64],
    lat: NDArray[np.float64],
    *,
    k: int,
    metric: DistanceMetric,
    land_only: bool,
    include_antarctica: bool,
) -> dict[str, Any]:
    """Compute spatial LID heterogeneity summary from precomputed embeddings."""
    lid_res = pointwise_local_intrinsic_dim(emb, k=k, metric=metric)
    n_pts = int(emb.shape[0])
    if land_only:
        nan = float('nan')
        return {
            'lid_median': lid_res['lid_median'],
            'lid_land_median': lid_res['lid_median'],
            'lid_ocean_median': nan,
            'lid_land_ocean_ratio': nan,
            'lid_p90_p10_ratio': lid_res['lid_p90_p10_ratio'],
            'zero_distance_fraction': lid_res['zero_distance_fraction'],
            'n_land': n_pts,
            'n_ocean': 0,
            'n_points': n_pts,
            'land_only': True,
        }

    land_mask = make_land_mask(lon, lat, include_antarctica=include_antarctica)
    lid_vals = lid_res['lid_values']
    land_med, _, _ = _nan_median_and_spread(lid_vals[land_mask])
    ocean_med, _, _ = _nan_median_and_spread(lid_vals[~land_mask])

    return {
        'lid_median': lid_res['lid_median'],
        'lid_land_median': land_med,
        'lid_ocean_median': ocean_med,
        'lid_land_ocean_ratio': _safe_ratio(land_med, ocean_med),
        'lid_p90_p10_ratio': lid_res['lid_p90_p10_ratio'],
        'zero_distance_fraction': lid_res['zero_distance_fraction'],
        'n_land': int(np.sum(land_mask)),
        'n_ocean': int(np.sum(~land_mask)),
        'n_points': n_pts,
        'land_only': False,
    }


def spatial_lid_heterogeneity(
    encoder: 'LocationEncoder',
    *,
    n_points: int = 1024,
    k: int = 20,
    metric: DistanceMetric = 'euclidean',
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure geographic heterogeneity of pointwise Local Intrinsic Dimension.

    Samples an equal-area jittered Fibonacci sphere grid (or strictly
    terrestrial land points when ``land_only=True`` so unsupervised ocean
    extrapolations do not enter the *k*-NN graph), computes Levina-Bickel
    pointwise LID in embedding space, and summarizes median dimensionality and
    spatial heterogeneity.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        n_points: Number of equal-area probe points (``>= 3``).
        k: Number of nearest neighbors for Levina-Bickel MLE (``2 <= k < n_points``).
        metric: Pairwise distance metric (``'euclidean'`` or ``'cosine'``).
        land_only: If ``True``, restrict all probe coordinates to terrestrial land
            and omit ocean statistics (``lid_ocean_median`` / ``lid_land_ocean_ratio``
            are ``nan``). Recommended for land-trained encoders.
        include_antarctica: Whether Antarctica counts as land.
        year: Optional scalar observation year broadcast to all probe points.
        month: Optional scalar observation month broadcast to all probe points.
        seed: Random seed for equal-area jitter.

    Returns:
        Dictionary of LID summary statistics.

    Raises:
        ValueError: If parameters or encoder outputs are invalid.
    """
    n_val = _validate_int_range(n_points, name='n_points', minimum=3)
    k_val = _validate_int_range(k, name='k', minimum=2, maximum=n_val - 1)
    metric_val = _validate_metric(metric)
    land_val = _validate_bool(land_only, name='land_only')
    antarctica_val = _validate_bool(include_antarctica, name='include_antarctica')
    seed_val = _validate_int_range(seed, name='seed', minimum=0)
    year_val = _validate_temporal_scalar(year, name='year')
    month_val = _validate_temporal_scalar(month, name='month')

    if land_val:
        lon, lat = _sample_land_points(
            n_val, include_antarctica=antarctica_val, seed=seed_val
        )
    else:
        lon, lat = _sample_equal_area_points(n_val, jitter_fraction=0.5, seed=seed_val)
    emb = _encode_with_temporal(encoder, lon, lat, year=year_val, month=month_val)
    return _spatial_lid_from_embeddings(
        emb,
        lon,
        lat,
        k=k_val,
        metric=metric_val,
        land_only=land_val,
        include_antarctica=antarctica_val,
    )


def _multiscale_from_global(
    encoder: 'LocationEncoder',
    z_g: NDArray[np.float64],
    *,
    radii: tuple[float, ...],
    n_centers: int,
    n_samples_per_disk: int,
    land_only: bool,
    include_antarctica: bool,
    year: float | None,
    month: float | None,
    seed: int,
) -> dict[str, Any]:
    """Compute multi-scale within-variance and local effective rank from ``z_g``."""
    n_g = z_g.shape[0]
    prescale = 0.25 if float(np.max(np.abs(z_g))) > 1e300 else 1.0
    z_g_s = z_g * prescale if prescale != 1.0 else z_g
    g_lo = np.min(z_g_s, axis=0, keepdims=True)
    g_span = np.max(z_g_s, axis=0, keepdims=True) - g_lo
    g_max = float(np.max(g_span))

    if g_max <= 0.0:
        nan = float('nan')
        per_scale_empty = {
            rad: {
                'within_variance_fraction': nan,
                'local_effective_rank_median': 0.0,
                'local_effective_rank_p90_p10_ratio': nan,
                'local_effective_rank_land': 0.0,
                'local_effective_rank_ocean': nan if land_only else 0.0,
                'local_effective_rank_land_ocean_ratio': nan,
                'constant_disk_fraction': 1.0,
            }
            for rad in radii
        }
        return {
            'radii_km': list(radii),
            'land_only': land_only,
            'per_scale': per_scale_empty,
        }

    z_g_norm = (z_g_s - (g_lo + 0.5 * g_span)) / g_max
    z_g_c = z_g_norm - z_g_norm.mean(axis=0, keepdims=True)
    global_var_scaled = float(np.sum(z_g_c * z_g_c)) / float(n_g - 1)

    if land_only:
        lon_c, lat_c = _sample_land_points(
            n_centers, include_antarctica=include_antarctica, seed=seed + 17
        )
        land_c: NDArray[np.bool_] | None = None
    else:
        lon_c, lat_c = _sample_equal_area_points(
            n_centers, jitter_fraction=0.5, seed=seed + 17
        )
        land_c = make_land_mask(lon_c, lat_c, include_antarctica=include_antarctica)

    per_scale: dict[float, dict[str, float]] = {}
    for rad in radii:
        if land_only:
            dlon, dlat = _sample_land_disks(
                lon_c,
                lat_c,
                rad,
                n_samples_per_disk,
                include_antarctica=include_antarctica,
                seed=seed,
            )
        else:
            dlon, dlat = _sample_spherical_disks(
                lon_c, lat_c, rad, n_samples_per_disk, seed=seed
            )
        z_d = _encode_with_temporal(
            encoder, dlon.ravel(), dlat.ravel(), year=year, month=month
        ).reshape(n_centers, n_samples_per_disk, -1)
        z_d_s = z_d * prescale if prescale != 1.0 else z_d

        # Shift and center per disk BEFORE global scaling so constant or
        # small-amplitude disks suffer zero cancellation or underflow.
        within_shifted = z_d_s - z_d_s[:, :1, :]
        within_raw = within_shifted - within_shifted.mean(axis=1, keepdims=True)

        local_ers, const_frac = _batched_local_effective_ranks(within_raw)
        within_scaled = within_raw / g_max
        within_var_scaled = float(np.sum(within_scaled * within_scaled)) / float(
            n_centers * (n_samples_per_disk - 1)
        )
        within_var_frac = within_var_scaled / global_var_scaled

        ler_all, ler_p10, ler_p90 = _nan_median_and_spread(local_ers)
        if land_c is None:
            ler_land = ler_all
            ler_ocean = float('nan')
            ler_ratio = float('nan')
        else:
            ler_land, _, _ = _nan_median_and_spread(local_ers[land_c])
            ler_ocean, _, _ = _nan_median_and_spread(local_ers[~land_c])
            ler_ratio = _safe_ratio(ler_land, ler_ocean)

        per_scale[rad] = {
            'within_variance_fraction': within_var_frac,
            'local_effective_rank_median': ler_all,
            'local_effective_rank_p90_p10_ratio': _safe_ratio(ler_p90, ler_p10),
            'local_effective_rank_land': ler_land,
            'local_effective_rank_ocean': ler_ocean,
            'local_effective_rank_land_ocean_ratio': ler_ratio,
            'constant_disk_fraction': const_frac,
        }

    return {'radii_km': list(radii), 'land_only': land_only, 'per_scale': per_scale}


def multiscale_dimensionality(
    encoder: 'LocationEncoder',
    *,
    radii_km: Sequence[float] | NDArray[np.floating[Any]] = (10.0, 100.0, 1000.0),
    n_centers: int = 256,
    n_samples_per_disk: int = 16,
    n_global: int = 1024,
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute parameter-free multi-scale within-disk variance and local rank.

    Evaluates *encoder* on an equal-area reference grid and across area-uniform
    geodesic disks at each radius in *radii_km* (sorted ascending, with
    order-independent deterministic seeding). When ``land_only=True``, all
    reference points, disk centers, and interior disk samples are restricted
    strictly to terrestrial land so untrained ocean coordinates never dilute
    variance or local rank.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        radii_km: Non-empty 1D sequence of distinct positive geodesic disk radii
            in kilometres (each strictly below ``pi * EARTH_RADIUS_KM``).
        n_centers: Number of equal-area disk centers (``>= 2``).
        n_samples_per_disk: Points sampled uniformly inside each disk (``>= 2``).
        n_global: Points on the reference variance grid (``>= 3``).
        land_only: If ``True``, sample all reference points, disk centers, and
            within-disk points strictly on terrestrial land. Recommended for
            land-trained encoders.
        include_antarctica: Whether Antarctica counts as land.
        year: Optional scalar observation year broadcast to all query points.
        month: Optional scalar observation month broadcast to all query points.
        seed: Random seed for equal-area sampling and disk perturbations.

    Returns:
        Dictionary with ``radii_km`` (sorted ascending), ``land_only``, and
        ``per_scale`` mapping each radius to its metric dictionary.

    Raises:
        ValueError: If any argument or encoder output is invalid.
    """
    radii = _validate_radii_km(radii_km)
    n_c = _validate_int_range(n_centers, name='n_centers', minimum=2)
    q = _validate_int_range(n_samples_per_disk, name='n_samples_per_disk', minimum=2)
    n_g = _validate_int_range(n_global, name='n_global', minimum=3)
    land_val = _validate_bool(land_only, name='land_only')
    antarctica_val = _validate_bool(include_antarctica, name='include_antarctica')
    seed_val = _validate_int_range(seed, name='seed', minimum=0)
    year_val = _validate_temporal_scalar(year, name='year')
    month_val = _validate_temporal_scalar(month, name='month')

    if land_val:
        lon_g, lat_g = _sample_land_points(
            n_g, include_antarctica=antarctica_val, seed=seed_val
        )
    else:
        lon_g, lat_g = _sample_equal_area_points(
            n_g, jitter_fraction=0.5, seed=seed_val
        )
    z_g = _encode_with_temporal(encoder, lon_g, lat_g, year=year_val, month=month_val)
    return _multiscale_from_global(
        encoder,
        z_g,
        radii=radii,
        n_centers=n_c,
        n_samples_per_disk=q,
        land_only=land_val,
        include_antarctica=antarctica_val,
        year=year_val,
        month=month_val,
        seed=seed_val,
    )


def analyze_multiscale(
    encoder: 'LocationEncoder',
    *,
    radii_km: Sequence[float] | NDArray[np.floating[Any]] = (10.0, 100.0, 1000.0),
    n_centers: int = 256,
    n_samples_per_disk: int = 16,
    n_points: int = 1024,
    lid_k: int = 20,
    lid_metric: DistanceMetric = 'euclidean',
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run multi-scale local dimensionality and spatial LID heterogeneity together.

    Shares a single *n_points* equal-area forward pass across both the reference
    variance denominator and pointwise LID computation. Pass ``land_only=True``
    (with ``include_antarctica=False``) for land-trained encoders so open-ocean
    coordinates are never evaluated.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        radii_km: Distinct positive geodesic disk radii in kilometres.
        n_centers: Number of equal-area disk centers (``>= 2``).
        n_samples_per_disk: Samples per geodesic disk (``>= 2``).
        n_points: Equal-area points shared by reference variance and LID
            (``>= 3``).
        lid_k: Neighborhood order for pointwise LID (``2 <= lid_k < n_points``).
        lid_metric: Distance metric for pointwise LID (``'euclidean'`` or ``'cosine'``).
        land_only: If ``True``, restrict all coordinates (reference grid, LID,
            disk centers, and disk samples) strictly to terrestrial land.
        include_antarctica: Whether Antarctica counts as land.
        year: Optional scalar observation year broadcast to all query points.
        month: Optional scalar observation month broadcast to all query points.
        seed: Random seed for sampling.

    Returns:
        Dictionary combining ``multiscale_dimensionality`` outputs with ``lid``
        summary metrics from :func:`spatial_lid_heterogeneity`.
    """
    radii = _validate_radii_km(radii_km)
    n_c = _validate_int_range(n_centers, name='n_centers', minimum=2)
    q = _validate_int_range(n_samples_per_disk, name='n_samples_per_disk', minimum=2)
    n_val = _validate_int_range(n_points, name='n_points', minimum=3)
    k_val = _validate_int_range(lid_k, name='lid_k', minimum=2, maximum=n_val - 1)
    metric_val = _validate_metric(lid_metric)
    land_val = _validate_bool(land_only, name='land_only')
    antarctica_val = _validate_bool(include_antarctica, name='include_antarctica')
    seed_val = _validate_int_range(seed, name='seed', minimum=0)
    year_val = _validate_temporal_scalar(year, name='year')
    month_val = _validate_temporal_scalar(month, name='month')

    if land_val:
        lon_g, lat_g = _sample_land_points(
            n_val, include_antarctica=antarctica_val, seed=seed_val
        )
    else:
        lon_g, lat_g = _sample_equal_area_points(
            n_val, jitter_fraction=0.5, seed=seed_val
        )
    z_g = _encode_with_temporal(encoder, lon_g, lat_g, year=year_val, month=month_val)

    lid = _spatial_lid_from_embeddings(
        z_g,
        lon_g,
        lat_g,
        k=k_val,
        metric=metric_val,
        land_only=land_val,
        include_antarctica=antarctica_val,
    )
    ms = _multiscale_from_global(
        encoder,
        z_g,
        radii=radii,
        n_centers=n_c,
        n_samples_per_disk=q,
        land_only=land_val,
        include_antarctica=antarctica_val,
        year=year_val,
        month=month_val,
        seed=seed_val,
    )
    return {**ms, 'lid': lid}
