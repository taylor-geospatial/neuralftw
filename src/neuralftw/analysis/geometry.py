# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Differential geometry, spherical topology, and smoothness metrics for INRs."""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..viz import make_land_mask
from .variogram import EARTH_RADIUS_KM, sample_sphere_points

if TYPE_CHECKING:
    from ..models._base import LocationEncoder

_REL_RANK_TOL: float = 1e-12
_COS_LAT_MIN: float = 1e-6
_MAX_LAND_BAND_ATTEMPTS: int = 24


def _validate_bool_flag(value: Any, *, name: str) -> bool:
    """Validate that *value* is strictly a boolean."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be a bool, got {type(value).__name__}.')
    return bool(value)


def _validate_coords(
    lon: NDArray[np.floating[Any]], lat: NDArray[np.floating[Any]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and coerce 1D WGS84 longitude and latitude arrays to float64."""
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    if lon_arr.ndim != 1 or lat_arr.ndim != 1 or lon_arr.shape != lat_arr.shape:
        raise ValueError('lon and lat must be 1D arrays of equal length.')
    if lon_arr.shape[0] == 0:
        raise ValueError('lon and lat must be non-empty.')
    if not (np.all(np.isfinite(lon_arr)) and np.all(np.isfinite(lat_arr))):
        raise ValueError('lon and lat must contain only finite values.')
    if np.any(np.abs(lat_arr) > 90.0):
        raise ValueError('lat must lie within [-90, 90] degrees.')
    return lon_arr, lat_arr


def _resolve_temporal(
    values: float | NDArray[np.floating[Any]] | None, n: int, name: str
) -> NDArray[np.float64] | None:
    """Validate and broadcast an optional scalar or 1D temporal input."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(
            f'{name} must be a scalar or 1D array of length {n}, got shape {arr.shape}.'
        )
    return arr


def _validate_positive_float(value: float, name: str) -> float:
    """Validate that *value* is a finite non-boolean positive float."""
    if isinstance(value, bool) or not np.isfinite(val := float(value)) or val <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}.')
    return val


def _validate_positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    """Validate that *value* is an integer at least *minimum*."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}, got {value!r}.')
    return value


def _validate_jacobian(jacobian: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """Validate and coerce a finite tangent Jacobian array of shape ``(N, D, 2)``."""
    jac = np.asarray(jacobian, dtype=np.float64)
    if jac.ndim != 3 or jac.shape[0] == 0 or jac.shape[1] == 0 or jac.shape[2] != 2:
        raise ValueError(
            f'jacobian must have shape (N, D, 2) with N >= 1 and D >= 1, '
            f'got {jac.shape}.'
        )
    if not np.all(np.isfinite(jac)):
        raise ValueError('jacobian must contain only finite values.')
    return jac


def _safe_ratio(num: float, den: float) -> float:
    """Divide non-negative scalars with exact ``0/0 -> nan`` and ``pos/0 -> inf``."""
    if den <= 0.0:
        return float('nan') if num <= 0.0 else float('inf')
    return num / den


def _elementwise_ratio(
    num: NDArray[np.float64], den: NDArray[np.float64], *, zero_over_zero: float
) -> NDArray[np.float64]:
    """Compute non-negative elementwise ratios without division-by-zero warnings."""
    pos_den = den > 0.0
    safe_den = np.where(pos_den, den, 1.0)
    zero_fallback = np.where(num <= 0.0, zero_over_zero, np.inf)
    return np.where(pos_den, num / safe_den, zero_fallback)


def _quantile_with_inf(values: NDArray[np.float64], q: float) -> float:
    """Compute percentile *q* ignoring NaNs and preserving ``inf`` without warnings."""
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return float('nan')
    ordered = np.sort(valid)
    pos = (q / 100.0) * float(ordered.size - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    v_lo = float(ordered[lo])
    v_hi = float(ordered[hi])
    if lo == hi or not math.isfinite(v_hi):
        return v_hi if pos > float(lo) else v_lo
    return v_lo + (pos - float(lo)) * (v_hi - v_lo)


def _geodesic_move(
    lon: NDArray[np.float64],
    lat: NDArray[np.float64],
    dist_km: float,
    bearing_rad: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Advance coordinates along a fixed spherical bearing in a 3D tangent frame."""
    ang = dist_km / EARTH_RADIUS_KM
    p1 = np.radians(lat)
    l1 = np.radians(lon)
    sin_p1 = np.sin(p1)
    cos_p1 = np.cos(p1)
    sin_l1 = np.sin(l1)
    cos_l1 = np.cos(l1)
    cos_ang = math.cos(ang)
    sin_ang = math.sin(ang)
    cos_b = math.cos(bearing_rad)
    sin_b = math.sin(bearing_rad)

    qx = cos_ang * (cos_p1 * cos_l1) + sin_ang * (
        -cos_b * sin_p1 * cos_l1 - sin_b * sin_l1
    )
    qy = cos_ang * (cos_p1 * sin_l1) + sin_ang * (
        -cos_b * sin_p1 * sin_l1 + sin_b * cos_l1
    )
    qz = cos_ang * sin_p1 + sin_ang * (cos_b * cos_p1)

    lat2 = np.degrees(np.arctan2(qz, np.hypot(qx, qy)))
    lon2 = (np.degrees(np.arctan2(qy, qx)) + 180.0) % 360.0 - 180.0
    return lon2.astype(np.float64), lat2.astype(np.float64)


def tangent_jacobian_fd(
    encoder: 'LocationEncoder',
    lon: NDArray[np.floating[Any]],
    lat: NDArray[np.floating[Any]],
    *,
    eps_km: float = 1.0,
    year: float | NDArray[np.floating[Any]] | None = None,
    month: float | NDArray[np.floating[Any]] | None = None,
) -> NDArray[np.float64]:
    """Estimate the spherical tangent Jacobian via central geodesic finite differences.

    Evaluates ``[d_E f, d_N f]`` in embedding units per kilometre by stepping
    ``±eps_km`` along exact spherical geodesic bearings (90° East / -90° West and
    0° North / 180° South) in a 3D unit-sphere tangent frame that stays exact
    even at the poles. Works black-box for any
    :class:`~neuralftw.models.LocationEncoder` (PyTorch, ONNX, or products).

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        lon: 1D array of longitudes in WGS84 degrees.
        lat: 1D array of latitudes in WGS84 degrees (``[-90, 90]``).
        eps_km: Geodesic finite-difference half-step in kilometres (must be
            positive).
        year: Optional scalar or 1D array of observation years matching *lon*.
        month: Optional scalar or 1D array of observation months matching *lon*.

    Returns:
        Float64 Jacobian array of shape ``(N, D, 2)`` with columns
        ``(d_east, d_north)`` in embedding units per kilometre.

    Raises:
        ValueError: If coordinate shapes, temporal inputs, or *eps_km* are invalid.
    """
    lon_arr, lat_arr = _validate_coords(lon, lat)
    eps = _validate_positive_float(eps_km, 'eps_km')
    n = lon_arr.shape[0]
    year_arr = _resolve_temporal(year, n, 'year')
    month_arr = _resolve_temporal(month, n, 'month')

    lon_e, lat_e = _geodesic_move(lon_arr, lat_arr, eps, 0.5 * math.pi)
    lon_w, lat_w = _geodesic_move(lon_arr, lat_arr, eps, -0.5 * math.pi)
    lon_n, lat_n = _geodesic_move(lon_arr, lat_arr, eps, 0.0)
    lon_s, lat_s = _geodesic_move(lon_arr, lat_arr, eps, math.pi)

    all_lon = np.concatenate((lon_e, lon_w, lon_n, lon_s))
    all_lat = np.concatenate((lat_e, lat_w, lat_n, lat_s))
    all_year = None if year_arr is None else np.tile(year_arr, 4)
    all_month = None if month_arr is None else np.tile(month_arr, 4)

    emb = np.asarray(
        encoder.encode(all_lon, all_lat, year=all_year, month=all_month),
        dtype=np.float64,
    )
    inv_2eps = 0.5 / eps
    d_east = (emb[:n] - emb[n : 2 * n]) * inv_2eps
    d_north = (emb[2 * n : 3 * n] - emb[3 * n :]) * inv_2eps
    return np.stack((d_east, d_north), axis=-1)


def tangent_jacobian_autograd(
    encoder: 'LocationEncoder',
    lon: NDArray[np.floating[Any]],
    lat: NDArray[np.floating[Any]],
    *,
    year: float | NDArray[np.floating[Any]] | None = None,
    month: float | NDArray[np.floating[Any]] | None = None,
) -> NDArray[np.float64]:
    """Compute the exact PyTorch autograd spherical tangent Jacobian per kilometre.

    Uses double-backward Jacobian-vector products in ``float32`` (compatible with
    CPU, MPS, and CUDA) to extract ``(df/dlon, df/dlat)`` in two reverse-mode
    passes regardless of embedding dimension, then scales into the local
    orthonormal East-North tangent frame via ``R * max(cos(lat), 1e-6)`` and ``R``.
    Temporarily switches *encoder* to ``eval()`` mode and disables
    ``torch.inference_mode()`` so BatchNorm/Dropout layers remain deterministic
    and differentiable. Note that WGS84 ``(lon, lat)`` charts are singular right
    at ``|lat| == 90°``; use :func:`tangent_jacobian_fd` directly on the poles.

    Args:
        encoder: Differentiable PyTorch :class:`~neuralftw.models.LocationEncoder`.
        lon: 1D array of longitudes in WGS84 degrees.
        lat: 1D array of latitudes in WGS84 degrees (``[-90, 90]``).
        year: Optional scalar or 1D array of observation years matching *lon*.
        month: Optional scalar or 1D array of observation months matching *lon*.

    Returns:
        Float64 Jacobian array of shape ``(N, D, 2)`` with columns
        ``(d_east, d_north)`` in embedding units per kilometre.

    Raises:
        ValueError: If coordinate shapes or temporal inputs are invalid.
        RuntimeError: If *encoder*'s forward pass does not track autograd gradients.
    """
    lon_arr, lat_arr = _validate_coords(lon, lat)
    n = lon_arr.shape[0]
    year_arr = _resolve_temporal(year, n, 'year')
    month_arr = _resolve_temporal(month, n, 'month')

    deg_per_rad = 180.0 / math.pi
    cos_lat = np.maximum(np.cos(np.radians(lat_arr)), _COS_LAT_MIN)
    east_scale = deg_per_rad / (EARTH_RADIUS_KM * cos_lat)
    north_scale = deg_per_rad / EARTH_RADIUS_KM

    device = encoder.device
    batch_size = encoder.batch_size
    chunks: list[NDArray[np.float64]] = []

    prev_training = [(mod, mod.training) for mod in encoder.modules()]
    encoder.eval()
    try:
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            sdpa_kernel(SDPBackend.MATH),
        ):
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                coords_np = np.empty((stop - start, 2), dtype=np.float32)
                coords_np[:, 0] = lon_arr[start:stop]
                coords_np[:, 1] = lat_arr[start:stop]
                coords_t = torch.as_tensor(
                    coords_np, dtype=torch.float32, device=device
                )
                coords_t.requires_grad_(True)

                year_t = (
                    None
                    if year_arr is None
                    else torch.as_tensor(
                        year_arr[start:stop].astype(np.float32),
                        dtype=torch.float32,
                        device=device,
                    )
                )
                month_t = (
                    None
                    if month_arr is None
                    else torch.as_tensor(
                        month_arr[start:stop].astype(np.float32),
                        dtype=torch.float32,
                        device=device,
                    )
                )

                out = encoder(coords_t, year=year_t, month=month_t)
                if not out.requires_grad:
                    raise RuntimeError(
                        'Encoder forward pass is not differentiable with respect to '
                        'coordinates; use tangent_jacobian_fd for black-box or '
                        'non-differentiable encoders.'
                    )
                dummy = torch.zeros_like(out, requires_grad=True)
                (vjp,) = torch.autograd.grad(
                    out,
                    (coords_t,),
                    grad_outputs=(dummy,),
                    create_graph=True,
                    allow_unused=True,
                )
                if vjp is None or not vjp.requires_grad:
                    raise RuntimeError(
                        'Encoder forward pass is not differentiable with respect to '
                        'coordinates; use tangent_jacobian_fd for discrete, black-box, '
                        'or non-differentiable encoders.'
                    )
                (j_lon,) = torch.autograd.grad(
                    vjp[:, 0].sum(), (dummy,), retain_graph=True
                )
                (j_lat,) = torch.autograd.grad(
                    vjp[:, 1].sum(), (dummy,), retain_graph=False
                )
                j_lon_np = j_lon.detach().cpu().numpy().astype(np.float64, copy=False)
                j_lat_np = j_lat.detach().cpu().numpy().astype(np.float64, copy=False)

                d_east = j_lon_np * east_scale[start:stop, None]
                d_north = j_lat_np * north_scale
                chunks.append(np.stack((d_east, d_north), axis=-1))
    finally:
        for mod, was_training in prev_training:
            mod.train(was_training)

    return np.concatenate(chunks, axis=0)


def pullback_metric_stats(
    jacobian: NDArray[np.floating[Any]], *, land_mask: NDArray[np.bool_] | None = None
) -> dict[str, float]:
    """Summarize the pullback Riemannian metric ``G = J^T J`` and spatial adaptivity.

    Computes local singular values ``sigma_1 >= sigma_2 >= 0`` of each ``(D, 2)``
    tangent Jacobian to measure local Lipschitz sensitivity (``sigma_1``),
    scale-invariant directional anisotropy (``sigma_1 / sigma_2``, returning
    ``inf`` on rank-1 points and ignoring flat ``sigma_1 == 0`` points), area
    distortion (``sigma_1 * sigma_2``), and Dirichlet energy
    (``mean(||J||_F^2)``). When *land_mask* contains both ``True`` and ``False``
    entries, also computes the land-vs-ocean spatial adaptivity index.

    Args:
        jacobian: Finite tangent Jacobian array of shape ``(N, D, 2)``.
        land_mask: Optional 1D boolean mask of length ``N`` (``True`` on land).

    Returns:
        Dictionary of scalar pullback Riemannian metric statistics.

    Raises:
        ValueError: If *jacobian* does not have finite shape ``(N, D, 2)`` or
            *land_mask* does not match ``N``.
    """
    jac = _validate_jacobian(jacobian)
    sv = np.linalg.svd(jac, compute_uv=False)
    sigma_1 = sv[:, 0]
    sigma_2 = sv[:, 1] if sv.shape[1] >= 2 else np.zeros_like(sigma_1)

    full_rank = sigma_2 > _REL_RANK_TOL * sigma_1
    safe_s2 = np.where(full_rank, sigma_2, 1.0)
    anisotropy = np.where(
        sigma_1 <= 0.0, np.nan, np.where(full_rank, sigma_1 / safe_s2, np.inf)
    )
    area_distortion = sigma_1 * sigma_2
    dirichlet_energy = float(np.mean(np.sum(jac * jac, axis=(1, 2))))

    stats: dict[str, float] = {
        'local_lipschitz_median': float(np.median(sigma_1)),
        'local_lipschitz_p95': float(np.percentile(sigma_1, 95.0)),
        'local_lipschitz_max': float(np.max(sigma_1)),
        'anisotropy_median': _quantile_with_inf(anisotropy, 50.0),
        'anisotropy_p95': _quantile_with_inf(anisotropy, 95.0),
        'area_distortion_median': float(np.median(area_distortion)),
        'dirichlet_energy': dirichlet_energy,
    }

    if land_mask is not None:
        mask = np.asarray(land_mask, dtype=np.bool_)
        if mask.ndim != 1 or mask.shape[0] != jac.shape[0]:
            raise ValueError(
                f'land_mask must be a 1D boolean array of length {jac.shape[0]}, '
                f'got shape {mask.shape}.'
            )
        if np.any(mask) and np.any(~mask):
            land_med = float(np.median(sigma_1[mask]))
            ocean_med = float(np.median(sigma_1[~mask]))
            stats['land_lipschitz_median'] = land_med
            stats['ocean_lipschitz_median'] = ocean_med
            stats['spatial_adaptivity_index'] = _safe_ratio(land_med, ocean_med)

    return stats


def _sample_band_land_points(
    n: int,
    *,
    lat_min: float,
    lat_max: float,
    symmetric_poles: bool,
    include_antarctica: bool,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample *n* area-uniform land coordinates within a latitude band."""
    rng = np.random.default_rng(seed)
    got_lon: list[NDArray[np.float64]] = []
    got_lat: list[NDArray[np.float64]] = []
    total = 0
    batch = max(n * 8, 256)
    max_batch = max(n * 64, 4096)
    for _ in range(_MAX_LAND_BAND_ATTEMPTS):
        sub_seed = int(rng.integers(0, 2**31))
        lo, la = sample_sphere_points(
            batch, lat_min=lat_min, lat_max=lat_max, seed=sub_seed
        )
        if symmetric_poles:
            la = la * rng.choice(np.array((-1.0, 1.0)), size=batch)
        mask = make_land_mask(lo, la, include_antarctica=include_antarctica)
        if np.any(mask):
            got_lon.append(lo[mask])
            got_lat.append(la[mask])
            total += int(np.sum(mask))
            if total >= n:
                return np.concatenate(got_lon)[:n], np.concatenate(got_lat)[:n]
        batch = min(batch * 2, max_batch)
    raise ValueError(
        f'Unable to sample {n} land coordinates in latitude band '
        f'[{lat_min}, {lat_max}] (symmetric_poles={symmetric_poles}).'
    )


def antimeridian_seam_discontinuity(
    encoder: 'LocationEncoder',
    *,
    eps_deg: float = 0.05,
    n_lats: int = 64,
    lat_max: float = 75.0,
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Measure embedding jump across the ``±180°`` antimeridian seam.

    Compares ``||f(+180 - eps_deg, lat) - f(-180 + eps_deg, lat)||_2`` across
    *n_lats* latitudes in ``[-lat_max, lat_max]`` against immediately adjacent
    interior pairs on both sides of the antimeridian (``+180 - 3*eps_deg`` to
    ``+180 - eps_deg`` and ``-180 + eps_deg`` to ``-180 + 3*eps_deg``) at the
    exact same latitudes and identical longitudinal separation ``2 * eps_deg``.
    Using locally adjacent baselines avoids confounding seam jumps with
    land-vs-ocean gradient contrast or Cartesian axis symmetry.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        eps_deg: Half-gap in degrees on each side of ``±180°`` (in ``(0, 60)``).
        n_lats: Maximum number of latitudes sampled across ``[-lat_max, lat_max]``
            (evaluates at ``0°`` when ``n_lats == 1`` and ``land_only=False``).
        lat_max: Maximum absolute latitude in degrees (in ``(0, 90)``).
        land_only: If ``True``, evaluate only latitudes where all four seam and
            adjacent baseline coordinates lie on terrestrial land (e.g. Chukotka).
        include_antarctica: Whether Antarctica counts as land when ``land_only=True``.
        year: Optional scalar observation year forwarded to *encoder*.
        month: Optional scalar observation month forwarded to *encoder*.
        seed: Retained for API compatibility (baseline sampling is deterministic).

    Returns:
        Dictionary with ``'seam_l2_median'``, ``'baseline_l2_median'``, and
        ``'seam_jump_ratio'``.

    Raises:
        ValueError: If *eps_deg*, *n_lats*, or *lat_max* are out of range, or no
            land latitudes cross ``±180°`` when ``land_only=True``.
    """
    _ = seed
    eps = _validate_positive_float(eps_deg, 'eps_deg')
    if eps >= 60.0:
        raise ValueError(f'eps_deg must be finite and in (0, 60), got {eps_deg}.')
    n = _validate_positive_int(n_lats, 'n_lats', minimum=1)
    lmax = _validate_positive_float(lat_max, 'lat_max')
    if lmax >= 90.0:
        raise ValueError(f'lat_max must be finite and in (0, 90), got {lat_max}.')
    land_val = _validate_bool_flag(land_only, name='land_only')
    antarctica_val = _validate_bool_flag(include_antarctica, name='include_antarctica')

    if land_val:
        cand = np.linspace(-lmax, lmax, 1801, dtype=np.float64)
        valid_mask = (
            make_land_mask(
                np.full_like(cand, 180.0 - eps), cand, include_antarctica=antarctica_val
            )
            & make_land_mask(
                np.full_like(cand, -180.0 + eps),
                cand,
                include_antarctica=antarctica_val,
            )
            & make_land_mask(
                np.full_like(cand, 180.0 - 3.0 * eps),
                cand,
                include_antarctica=antarctica_val,
            )
            & make_land_mask(
                np.full_like(cand, -180.0 + 3.0 * eps),
                cand,
                include_antarctica=antarctica_val,
            )
        )
        valid_lats = cand[valid_mask]
        if valid_lats.size == 0:
            raise ValueError(
                f'No land latitudes cross the antimeridian within '
                f'[-{lmax}, {lmax}] (include_antarctica={antarctica_val}).'
            )
        if valid_lats.size > n:
            idx = np.linspace(0, valid_lats.size - 1, n).round().astype(np.int64)
            lats = valid_lats[idx]
        else:
            lats = valid_lats
    else:
        lats = (
            np.array([0.0], dtype=np.float64)
            if n == 1
            else np.linspace(-lmax, lmax, n, dtype=np.float64)
        )

    actual_n = lats.shape[0]
    lon_pos = np.full(actual_n, 180.0 - eps, dtype=np.float64)
    lon_neg = np.full(actual_n, -180.0 + eps, dtype=np.float64)
    lon_west = np.full(actual_n, 180.0 - 3.0 * eps, dtype=np.float64)
    lon_east = np.full(actual_n, -180.0 + 3.0 * eps, dtype=np.float64)

    all_lon = np.concatenate((lon_pos, lon_neg, lon_west, lon_east))
    all_lat = np.tile(lats, 4)
    all_year = _resolve_temporal(year, 4 * actual_n, 'year')
    all_month = _resolve_temporal(month, 4 * actual_n, 'month')

    emb = np.asarray(
        encoder.encode(all_lon, all_lat, year=all_year, month=all_month),
        dtype=np.float64,
    )
    f_pos = emb[:actual_n]
    f_neg = emb[actual_n : 2 * actual_n]
    f_west = emb[2 * actual_n : 3 * actual_n]
    f_east = emb[3 * actual_n :]

    seam_l2 = np.linalg.norm(f_pos - f_neg, axis=1)
    base_l2 = np.concatenate(
        (np.linalg.norm(f_pos - f_west, axis=1), np.linalg.norm(f_neg - f_east, axis=1))
    )

    seam_med = float(np.median(seam_l2))
    base_med = float(np.median(base_l2))
    return {
        'seam_l2_median': seam_med,
        'baseline_l2_median': base_med,
        'seam_jump_ratio': _safe_ratio(seam_med, base_med),
    }


def polar_pinching_ratio(
    encoder: 'LocationEncoder',
    *,
    eps_km: float = 10.0,
    n_points: int = 128,
    polar_min_lat: float = 75.0,
    equator_max_lat: float = 30.0,
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Compare local Lipschitz magnification and anisotropy at poles vs. equator.

    Samples equal-area points in the polar caps (``|lat| >= polar_min_lat``) and
    equatorial band (``|lat| <= equator_max_lat``) to detect meridian-convergence
    distortion common in planar ``(lon, lat)`` encodings.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        eps_km: Geodesic finite-difference half-step in kilometres.
        n_points: Number of sampled points in each region (polar and equatorial).
        polar_min_lat: Minimum absolute latitude for the polar caps in degrees.
        equator_max_lat: Maximum absolute latitude for the equatorial band in
            degrees.
        land_only: If ``True``, restrict both polar and equatorial samples to
            terrestrial land (e.g. Greenland/Arctic vs. tropical land).
        include_antarctica: Whether Antarctica counts as land when ``land_only=True``.
        year: Optional scalar observation year forwarded to *encoder*.
        month: Optional scalar observation month forwarded to *encoder*.
        seed: Random seed for reproducible coordinate sampling.

    Returns:
        Dictionary with ``'polar_lipschitz_median'``,
        ``'equator_lipschitz_median'``, ``'polar_magnification_ratio'``,
        ``'polar_anisotropy_median'``, ``'equator_anisotropy_median'``, and
        ``'polar_anisotropy_ratio'``.

    Raises:
        ValueError: If *eps_km*, *n_points*, or latitude bounds are invalid.
    """
    eps = _validate_positive_float(eps_km, 'eps_km')
    n = _validate_positive_int(n_points, 'n_points', minimum=1)
    pmin = _validate_positive_float(polar_min_lat, 'polar_min_lat')
    emax = _validate_positive_float(equator_max_lat, 'equator_max_lat')
    if not (emax < pmin < 90.0):
        raise ValueError(
            f'Expected 0 < equator_max_lat < polar_min_lat < 90, '
            f'got equator_max_lat={equator_max_lat}, polar_min_lat={polar_min_lat}.'
        )
    land_val = _validate_bool_flag(land_only, name='land_only')
    antarctica_val = _validate_bool_flag(include_antarctica, name='include_antarctica')

    rng = np.random.default_rng(seed)
    seed_polar = int(rng.integers(0, 2**31))
    seed_eq = int(rng.integers(0, 2**31))

    if land_val:
        lon_polar, lat_polar = _sample_band_land_points(
            n,
            lat_min=pmin,
            lat_max=90.0,
            symmetric_poles=True,
            include_antarctica=antarctica_val,
            seed=seed_polar,
        )
        lon_eq, lat_eq = _sample_band_land_points(
            n,
            lat_min=-emax,
            lat_max=emax,
            symmetric_poles=False,
            include_antarctica=antarctica_val,
            seed=seed_eq,
        )
    else:
        lon_polar, lat_polar_abs = sample_sphere_points(
            n, lat_min=pmin, lat_max=90.0, seed=seed_polar
        )
        lat_polar = lat_polar_abs * rng.choice(np.array((-1.0, 1.0)), size=n)
        lon_eq, lat_eq = sample_sphere_points(
            n, lat_min=-emax, lat_max=emax, seed=seed_eq
        )

    jac = tangent_jacobian_fd(
        encoder,
        np.concatenate((lon_polar, lon_eq)),
        np.concatenate((lat_polar, lat_eq)),
        eps_km=eps,
        year=year,
        month=month,
    )
    polar_stats = pullback_metric_stats(jac[:n])
    eq_stats = pullback_metric_stats(jac[n:])

    polar_lip = polar_stats['local_lipschitz_median']
    eq_lip = eq_stats['local_lipschitz_median']
    polar_aniso = polar_stats['anisotropy_median']
    eq_aniso = eq_stats['anisotropy_median']
    return {
        'polar_lipschitz_median': polar_lip,
        'equator_lipschitz_median': eq_lip,
        'polar_magnification_ratio': _safe_ratio(polar_lip, eq_lip),
        'polar_anisotropy_median': polar_aniso,
        'equator_anisotropy_median': eq_aniso,
        'polar_anisotropy_ratio': _safe_ratio(polar_aniso, eq_aniso),
    }


def directional_isotropy_ratio(jacobian: NDArray[np.floating[Any]]) -> dict[str, float]:
    """Compare East-West vs. North-South gradient magnitudes from tangent Jacobians.

    Args:
        jacobian: Finite tangent Jacobian array of shape ``(N, D, 2)`` with
            columns ``(d_east, d_north)``.

    Returns:
        Dictionary with ``'east_norm_median'``, ``'north_norm_median'``, and
        ``'ew_ns_ratio'``.

    Raises:
        ValueError: If *jacobian* does not have finite shape ``(N, D, 2)``.
    """
    jac = _validate_jacobian(jacobian)
    east_med = float(np.median(np.linalg.norm(jac[:, :, 0], axis=1)))
    north_med = float(np.median(np.linalg.norm(jac[:, :, 1], axis=1)))
    return {
        'east_norm_median': east_med,
        'north_norm_median': north_med,
        'ew_ns_ratio': _safe_ratio(east_med, north_med),
    }


def ad_fd_jacobian_discrepancy(
    encoder: 'LocationEncoder',
    lon: NDArray[np.floating[Any]],
    lat: NDArray[np.floating[Any]],
    *,
    eps_km_list: Sequence[float] = (1.0, 10.0),
    year: float | NDArray[np.floating[Any]] | None = None,
    month: float | NDArray[np.floating[Any]] | None = None,
) -> dict[str, Any]:
    """Measure relative Frobenius discrepancy between autograd and finite-difference Jacobians.

    Evaluates ``||J_AD - J_FD(eps)||_F / ||J_AD||_F`` across each geodesic scale
    in *eps_km_list* to diagnose grid-boundary kinks, hash discontinuities, and
    micro-scale high-frequency aliasing. Defaults to ``(1.0, 10.0)`` km to avoid
    ``float32`` catastrophic cancellation that dominates sub-kilometre steps on
    smooth encoders.

    Args:
        encoder: Differentiable PyTorch :class:`~neuralftw.models.LocationEncoder`.
        lon: 1D array of longitudes in WGS84 degrees.
        lat: 1D array of latitudes in WGS84 degrees (``[-90, 90]``).
        eps_km_list: Non-empty sequence of positive finite-difference scales in
            kilometres.
        year: Optional scalar or 1D array of observation years matching *lon*.
        month: Optional scalar or 1D array of observation months matching *lon*.

    Returns:
        Dictionary with ``'discrepancy_by_eps_km'`` (mapping each float scale to
        its median relative discrepancy) and ``'mean_discrepancy'`` (mean across
        scales).

    Raises:
        ValueError: If coordinates, temporal inputs, or *eps_km_list* are invalid.
        RuntimeError: If *encoder* is not differentiable via PyTorch autograd.
    """
    lon_arr, lat_arr = _validate_coords(lon, lat)
    scales = tuple(_validate_positive_float(eps, 'eps_km') for eps in eps_km_list)
    if not scales:
        raise ValueError('eps_km_list must be non-empty.')
    n = lon_arr.shape[0]
    year_arr = _resolve_temporal(year, n, 'year')
    month_arr = _resolve_temporal(month, n, 'month')

    j_ad = tangent_jacobian_autograd(
        encoder, lon_arr, lat_arr, year=year_arr, month=month_arr
    )
    ad_norm = np.linalg.norm(j_ad, axis=(1, 2))

    by_scale: dict[float, float] = {}
    for eps in scales:
        j_fd = tangent_jacobian_fd(
            encoder, lon_arr, lat_arr, eps_km=eps, year=year_arr, month=month_arr
        )
        diff_norm = np.linalg.norm(j_ad - j_fd, axis=(1, 2))
        rel = _elementwise_ratio(diff_norm, ad_norm, zero_over_zero=0.0)
        by_scale[eps] = _quantile_with_inf(rel, 50.0)

    return {
        'discrepancy_by_eps_km': by_scale,
        'mean_discrepancy': float(np.mean(list(by_scale.values()))),
    }


def multiscale_roughness(
    encoder: 'LocationEncoder',
    lon: NDArray[np.floating[Any]],
    lat: NDArray[np.floating[Any]],
    *,
    radius_km: float = 10.0,
    n_ring: int = 6,
    year: float | NDArray[np.floating[Any]] | None = None,
    month: float | NDArray[np.floating[Any]] | None = None,
) -> dict[str, float]:
    """Measure local spherical roughness and discrete Laplace-Beltrami curvature.

    Samples an equally spaced geodesic ring of *n_ring* points at *radius_km*
    around each coordinate to compute:

    - ``local_roughness_ratio``: median ``||f(x) - mean_ring|| / ||f(x)||``
    - ``laplacian_norm_median``: median ``||(4 / r^2) * (mean_ring - f(x))||``
    - ``curvature_to_gradient_ratio``: median ``||Laplacian f|| / ||J||_F``

    Cardinal bearings already present in the ring (e.g. North/South for even
    *n_ring* and all four cardinals when *n_ring* is a multiple of 4) are reused
    without duplicate forward passes. Even ``n_ring >= 4`` is recommended to
    cancel odd-order Taylor terms; note that very small *radius_km* can approach
    ``float32`` cancellation on ultra-smooth encoders.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        lon: 1D array of longitudes in WGS84 degrees.
        lat: 1D array of latitudes in WGS84 degrees (``[-90, 90]``).
        radius_km: Geodesic ring radius in kilometres (must be positive).
        n_ring: Number of evenly spaced ring bearings around each point
            (integer >= 3).
        year: Optional scalar or 1D array of observation years matching *lon*.
        month: Optional scalar or 1D array of observation months matching *lon*.

    Returns:
        Dictionary with ``'local_roughness_ratio'``, ``'laplacian_norm_median'``,
        and ``'curvature_to_gradient_ratio'``.

    Raises:
        ValueError: If coordinates, temporal inputs, *radius_km*, or *n_ring* are
            invalid.
    """
    lon_arr, lat_arr = _validate_coords(lon, lat)
    radius = _validate_positive_float(radius_km, 'radius_km')
    k_ring = _validate_positive_int(n_ring, 'n_ring', minimum=3)
    n = lon_arr.shape[0]
    year_arr = _resolve_temporal(year, n, 'year')
    month_arr = _resolve_temporal(month, n, 'month')

    lons: list[NDArray[np.float64]] = [lon_arr]
    lats: list[NDArray[np.float64]] = [lat_arr]
    for k in range(k_ring):
        bearing = 2.0 * math.pi * k / k_ring
        r_lon, r_lat = _geodesic_move(lon_arr, lat_arr, radius, bearing)
        lons.append(r_lon)
        lats.append(r_lat)

    # Reuse exact cardinal bearings already evaluated in the geodesic ring.
    cardinal_block: dict[str, int] = {'N': 1}
    if k_ring % 2 == 0:
        cardinal_block['S'] = 1 + k_ring // 2
    if k_ring % 4 == 0:
        cardinal_block['E'] = 1 + k_ring // 4
        cardinal_block['W'] = 1 + (3 * k_ring) // 4

    for label, bearing in (('E', 0.5 * math.pi), ('W', -0.5 * math.pi), ('S', math.pi)):
        if label not in cardinal_block:
            cardinal_block[label] = len(lons)
            c_lon, c_lat = _geodesic_move(lon_arr, lat_arr, radius, bearing)
            lons.append(c_lon)
            lats.append(c_lat)

    n_blocks = len(lons)
    all_lon = np.concatenate(lons)
    all_lat = np.concatenate(lats)
    all_year = None if year_arr is None else np.tile(year_arr, n_blocks)
    all_month = None if month_arr is None else np.tile(month_arr, n_blocks)

    emb = np.asarray(
        encoder.encode(all_lon, all_lat, year=all_year, month=all_month),
        dtype=np.float64,
    )
    blocks = emb.reshape(n_blocks, n, -1)
    f_center = blocks[0]
    ring_mean = blocks[1 : 1 + k_ring].mean(axis=0)

    inv_2r = 0.5 / radius
    d_east = (blocks[cardinal_block['E']] - blocks[cardinal_block['W']]) * inv_2r
    d_north = (blocks[cardinal_block['N']] - blocks[cardinal_block['S']]) * inv_2r
    jac_frob = np.sqrt(np.sum(d_east * d_east + d_north * d_north, axis=1))

    diff_norm = np.linalg.norm(f_center - ring_mean, axis=1)
    center_norm = np.linalg.norm(f_center, axis=1)
    roughness = _elementwise_ratio(diff_norm, center_norm, zero_over_zero=np.nan)
    lap_norm = (4.0 / (radius * radius)) * diff_norm
    curv_to_grad = _elementwise_ratio(lap_norm, jac_frob, zero_over_zero=np.nan)

    return {
        'local_roughness_ratio': _quantile_with_inf(roughness, 50.0),
        'laplacian_norm_median': float(np.median(lap_norm)),
        'curvature_to_gradient_ratio': _quantile_with_inf(curv_to_grad, 50.0),
    }


def analyze_geometry(
    encoder: 'LocationEncoder',
    *,
    n_points: int = 256,
    eps_km: float = 10.0,
    roughness_radius_km: float = 10.0,
    include_autograd: bool = False,
    land_mask: bool = True,
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Run the full differential-geometry, spherical-topology, and roughness suite.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        n_points: Number of uniform-area anchor coordinates to sample.
        eps_km: Geodesic finite-difference half-step in kilometres for Jacobians
            and polar pinching.
        roughness_radius_km: Geodesic ring radius in kilometres for
            :func:`multiscale_roughness`.
        include_autograd: If ``True``, also evaluate
            :func:`ad_fd_jacobian_discrepancy` and include ``'ad_fd_discrepancy'``.
        land_mask: If ``True`` and ``land_only=False``, compute a land mask via
            :func:`~neuralftw.viz.make_land_mask` for land-vs-ocean spatial
            adaptivity stats. Ignored when ``land_only=True``.
        land_only: If ``True``, restrict all anchor, antimeridian, and polar
            coordinates strictly to terrestrial land and omit land-vs-ocean
            ``spatial_adaptivity_index``. Recommended for land-trained encoders.
        include_antarctica: Whether Antarctica counts as land.
        year: Optional scalar observation year forwarded to *encoder*.
        month: Optional scalar observation month forwarded to *encoder*.
        seed: Random seed for reproducible coordinate sampling.

    Returns:
        Flat dictionary combining pullback metric stats, directional isotropy,
        antimeridian seam discontinuity, polar pinching, multiscale roughness,
        and (when *include_autograd* is ``True``) ``'ad_fd_discrepancy'``.

    Raises:
        ValueError: If *n_points*, *eps_km*, or *roughness_radius_km* are invalid.
        RuntimeError: If *include_autograd* is ``True`` and *encoder* is not
            differentiable via PyTorch autograd.
    """
    n = _validate_positive_int(n_points, 'n_points', minimum=1)
    eps = _validate_positive_float(eps_km, 'eps_km')
    radius = _validate_positive_float(roughness_radius_km, 'roughness_radius_km')
    land_val = _validate_bool_flag(land_only, name='land_only')
    antarctica_val = _validate_bool_flag(include_antarctica, name='include_antarctica')

    if land_val:
        lon, lat = _sample_band_land_points(
            n,
            lat_min=-90.0,
            lat_max=90.0,
            symmetric_poles=False,
            include_antarctica=antarctica_val,
            seed=seed,
        )
        mask: NDArray[np.bool_] | None = None
    else:
        lon, lat = sample_sphere_points(n, seed=seed)
        mask = (
            make_land_mask(lon, lat, include_antarctica=antarctica_val)
            if land_mask
            else None
        )
    jac = tangent_jacobian_fd(encoder, lon, lat, eps_km=eps, year=year, month=month)

    results: dict[str, float] = {}
    results.update(pullback_metric_stats(jac, land_mask=mask))
    results.update(directional_isotropy_ratio(jac))
    results.update(
        antimeridian_seam_discontinuity(
            encoder,
            n_lats=min(64, n),
            land_only=land_val,
            include_antarctica=antarctica_val,
            year=year,
            month=month,
            seed=seed,
        )
    )
    results.update(
        polar_pinching_ratio(
            encoder,
            eps_km=eps,
            n_points=min(128, n),
            land_only=land_val,
            include_antarctica=antarctica_val,
            year=year,
            month=month,
            seed=seed,
        )
    )
    results.update(
        multiscale_roughness(
            encoder, lon, lat, radius_km=radius, year=year, month=month
        )
    )
    if include_autograd:
        ad_fd = ad_fd_jacobian_discrepancy(encoder, lon, lat, year=year, month=month)
        results['ad_fd_discrepancy'] = float(ad_fd['mean_discrepancy'])

    return results


__all__ = (
    'ad_fd_jacobian_discrepancy',
    'analyze_geometry',
    'antimeridian_seam_discontinuity',
    'directional_isotropy_ratio',
    'multiscale_roughness',
    'polar_pinching_ratio',
    'pullback_metric_stats',
    'tangent_jacobian_autograd',
    'tangent_jacobian_fd',
)
