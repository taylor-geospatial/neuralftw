# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Cross-model representation alignment and directional information imbalance."""

import math
import numbers
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from torch import Tensor, nn

from ..viz import make_land_mask
from .codec import _prep_centered_unit
from .geometry import _validate_coords

if TYPE_CHECKING:
    from ..models._base import LocationEncoder

DistanceMetric = Literal['cosine', 'euclidean']
_SQRT2: float = math.sqrt(2.0)
_DIST_ZERO_TOL: float = 1e-14
_TIE_REL_TOL: float = 1e-12
_COS_REFINE_DOT: float = 0.999999
_MAX_LAND_ATTEMPTS: int = 12
_TEMPORAL_KEYS: frozenset[str] = frozenset(('year', 'month'))


def _to_float64_2d(
    embeddings: NDArray[np.floating[Any]] | Tensor, *, name: str
) -> NDArray[np.float64]:
    """Validate and convert a finite real 2D embedding array or tensor to float64."""
    if isinstance(embeddings, Tensor):
        if embeddings.dtype == torch.bool or embeddings.is_complex():
            raise ValueError(f'{name} must be a real numeric 2D array or tensor.')
        arr = embeddings.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        raw = np.asarray(embeddings)
        if raw.dtype.kind not in ('i', 'u', 'f'):
            raise ValueError(f'{name} must be a real numeric 2D array or tensor.')
        arr = raw.astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(
            f'{name} must be a 2D array with at least 2 samples and 1 feature.'
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must contain only finite values.')
    return arr


def _validate_int_range(
    value: Any, *, name: str, minimum: int, maximum: int | None = None
) -> int:
    """Validate that *value* is a non-boolean integer within ``[minimum, maximum]``."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Integral)
        or (int_val := int(value)) < minimum
    ):
        raise ValueError(f'{name} must be an integer >= {minimum}, got {value!r}.')
    if maximum is not None and int_val > maximum:
        raise ValueError(f'{name} must be <= {maximum}, got {value!r}.')
    return int_val


def _validate_bool(value: Any, *, name: str) -> bool:
    """Validate that *value* is strictly a boolean."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be a bool, got {value!r}.')
    return bool(value)


def _validate_metric(metric: Any) -> DistanceMetric:
    """Validate pairwise distance metric name."""
    if metric not in ('cosine', 'euclidean'):
        raise ValueError(f"metric must be 'cosine' or 'euclidean', got {metric!r}.")
    return metric


def _validate_temporal_scalar(value: Any, *, name: str) -> float | None:
    """Validate an optional finite non-boolean real scalar temporal value."""
    if value is None:
        return None
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(val := float(value))
    ):
        raise ValueError(f'{name} must be a finite float or None, got {value!r}.')
    return val


def _validate_real_coords(
    lon: NDArray[np.floating[Any]], lat: NDArray[np.floating[Any]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate WGS84 coordinate arrays while rejecting boolean/non-numeric dtypes."""
    lon_raw = np.asarray(lon)
    lat_raw = np.asarray(lat)
    if lon_raw.dtype.kind not in ('i', 'u', 'f') or lat_raw.dtype.kind not in (
        'i',
        'u',
        'f',
    ):
        raise ValueError('lon and lat must be real numeric 1D arrays.')
    return _validate_coords(lon_raw, lat_raw)


def _lonlat_to_unit_xyz_exact(
    lon: NDArray[np.float64], lat: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Convert WGS84 degrees to unit-sphere 3D vectors with exact zero at poles."""
    rlon = np.radians(lon)
    rlat = np.radians(lat)
    cos_lat = np.where(np.abs(lat) == 90.0, 0.0, np.cos(rlat))
    return np.column_stack(
        (cos_lat * np.cos(rlon), cos_lat * np.sin(rlon), np.sin(rlat))
    )


def _displace_geodesic(
    lon_deg: NDArray[np.float64],
    lat_deg: NDArray[np.float64],
    ang_rad: NDArray[np.float64],
    bearing_rad: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Advance coordinates along spherical geodesics in a pole-safe 3D frame."""
    p1 = np.radians(lat_deg)
    l1 = np.radians(lon_deg)
    sin_p1 = np.sin(p1)
    cos_p1 = np.cos(p1)
    sin_l1 = np.sin(l1)
    cos_l1 = np.cos(l1)
    cos_a = np.cos(ang_rad)
    sin_a = np.sin(ang_rad)
    cos_b = np.cos(bearing_rad)
    sin_b = np.sin(bearing_rad)

    qx = cos_a * (cos_p1 * cos_l1) + sin_a * (-cos_b * sin_p1 * cos_l1 - sin_b * sin_l1)
    qy = cos_a * (cos_p1 * sin_l1) + sin_a * (-cos_b * sin_p1 * sin_l1 + sin_b * cos_l1)
    qz = cos_a * sin_p1 + sin_a * (cos_b * cos_p1)

    lats = np.degrees(np.arctan2(qz, np.hypot(qx, qy))).astype(np.float64)
    lons = ((np.degrees(np.arctan2(qy, qx)) + 180.0) % 360.0 - 180.0).astype(np.float64)
    return lons, lats


def _row_normalize_safe(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """L2-normalize rows without overflow/underflow; return ``(unit, zero_mask)``."""
    row_max = np.max(np.abs(arr), axis=1, keepdims=True)
    zero_mask = row_max[:, 0] <= 0.0
    safe_max = np.where(row_max > 0.0, row_max, 1.0)
    scaled = arr / safe_max
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    unit = scaled / np.where(norms > 0.0, norms, 1.0)
    return unit, zero_mask


def _pairwise_distances(
    arr: NDArray[np.float64], metric: DistanceMetric
) -> NDArray[np.float64]:
    """Compute scale-safe, permutation-invariant pairwise distances in float64.

    For ``metric='cosine'``, uses BLAS Gram dot products refined with exact
    Euclidean chord norms near zero separation, preserving full float64
    precision while running up to 20x faster on wide embeddings. Zero-norm rows
    sit at distance ``0`` from other zero-norm rows and ``sqrt(2)`` (orthogonal)
    from non-zero rows. For ``metric='euclidean'``, uses a permutation-invariant
    bounding-box midpoint shift with ``±1e308`` overflow protection.
    """
    n = arr.shape[0]
    if metric == 'cosine':
        unit, zero_mask = _row_normalize_safe(arr)
        dots = unit @ unit.T
        dists = np.sqrt(np.maximum(2.0 - 2.0 * dots, 0.0))
        ri, rj = np.nonzero(np.triu(dots > _COS_REFINE_DOT, k=1))
        if ri.size > n * 8:
            dists = np.asarray(cdist(unit, unit, metric='euclidean'), dtype=np.float64)
        elif ri.size > 0:
            refined = np.linalg.norm(unit[ri] - unit[rj], axis=1)
            dists[ri, rj] = refined
            dists[rj, ri] = refined
        if np.any(zero_mask):
            any_zero = zero_mask[:, None] | zero_mask[None, :]
            both_zero = zero_mask[:, None] & zero_mask[None, :]
            dists = np.where(both_zero, 0.0, np.where(any_zero, _SQRT2, dists))
        dists[dists <= _DIST_ZERO_TOL] = 0.0
        np.fill_diagonal(dists, 0.0)
        return dists

    if float(np.max(np.abs(arr))) > 1e300:
        arr = arr * 0.25
    lo = np.min(arr, axis=0, keepdims=True)
    span = np.max(arr, axis=0, keepdims=True) - lo
    max_span = float(np.max(span))
    if max_span <= 0.0:
        return np.zeros((n, n), dtype=np.float64)
    scaled = (arr - (lo + 0.5 * span)) / max_span
    dists = np.asarray(cdist(scaled, scaled, metric='euclidean'), dtype=np.float64)
    dists[dists <= _DIST_ZERO_TOL] = 0.0
    np.fill_diagonal(dists, 0.0)
    return dists


def _topk_weight_matrix(dists: NDArray[np.float64], k: int) -> csr_matrix:
    """Build sparse row-wise tie-averaged top-*k* membership matrix.

    For each row ``i`` (excluding self), neighbors strictly closer than the
    ``k``-th smallest distance (beyond float64 rounding tolerance) receive
    weight ``1.0`` and boundary-tied neighbors share the remaining ``(k - m) / t``
    weight uniformly. Deterministic, permutation-invariant, and immune to 1-ULP
    rounding noise on symmetric or discretized representations.
    """
    n = dists.shape[0]
    d_work = dists.copy()
    np.fill_diagonal(d_work, np.inf)
    thresh = np.partition(d_work, k - 1, axis=1)[:, k - 1]
    tol = _TIE_REL_TOL * np.maximum(thresh, 1.0)
    lt = d_work < (thresh - tol)[:, None]
    eq = (~lt) & (d_work <= (thresh + tol)[:, None])

    lt_rows, lt_cols = np.nonzero(lt)
    eq_rows, eq_cols = np.nonzero(eq)
    m = np.sum(lt, axis=1)
    t = np.sum(eq, axis=1)
    eq_weights = (float(k) - m[eq_rows]) / t[eq_rows]

    rows = np.concatenate((lt_rows, eq_rows))
    cols = np.concatenate((lt_cols, eq_cols))
    vals = np.concatenate((np.ones(lt_rows.size, dtype=np.float64), eq_weights))
    return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def _average_rank_matrix(dists: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute vectorized ULP-tolerant average neighbor ranks in ``[1, N - 1]``."""
    n = dists.shape[0]
    n_off = n - 1
    off_mask = ~np.eye(n, dtype=bool)
    vals = dists[off_mask].reshape(n, n_off)

    order = np.argsort(vals, axis=1, kind='mergesort')
    sorted_vals = np.take_along_axis(vals, order, axis=1)

    is_new = np.ones((n, n_off), dtype=bool)
    is_new[:, 1:] = (sorted_vals[:, 1:] - sorted_vals[:, :-1]) > (
        _TIE_REL_TOL * np.maximum(sorted_vals[:, 1:], 1.0)
    )
    flat_new = is_new.ravel()
    starts = np.flatnonzero(flat_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = flat_new.size
    group_avg = 0.5 * ((starts % n_off) + ((ends - 1) % n_off)) + 1.0
    sorted_ranks = np.repeat(group_avg, ends - starts).reshape(n, n_off)

    ranks_off = np.empty((n, n_off), dtype=np.float64)
    np.put_along_axis(ranks_off, order, sorted_ranks, axis=1)
    ranks = np.zeros((n, n), dtype=np.float64)
    ranks[off_mask] = ranks_off.ravel()
    return ranks


def _imbalance_from_weights_and_ranks(
    weights_a: csr_matrix, ranks_b: NDArray[np.float64], k: int
) -> float:
    """Evaluate directional information imbalance ``Delta(A -> B)``."""
    n = weights_a.shape[0]
    coo = weights_a.tocoo()
    weighted_rank_sum = float(np.dot(coo.data, ranks_b[coo.row, coo.col]))
    return (2.0 / float(n)) * (weighted_rank_sum / float(n * k))


def _sample_equal_area_points(
    n_points: int, *, jitter_fraction: float = 0.5, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample exact *n_points* jittered equal-area Fibonacci sphere coordinates."""
    idx = np.arange(n_points, dtype=np.float64)
    z = 1.0 - (2.0 * idx + 1.0) / float(n_points)
    lat0 = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    lon0 = ((np.degrees(idx * golden_angle) + 180.0) % 360.0) - 180.0

    if jitter_fraction <= 0.0:
        return lon0.astype(np.float64), lat0.astype(np.float64)

    spacing_rad = math.sqrt(4.0 * math.pi / float(n_points))
    max_rad = min(jitter_fraction * spacing_rad, math.pi)
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=n_points)
    ang = np.arccos(np.clip(1.0 - u * (1.0 - math.cos(max_rad)), -1.0, 1.0))
    bearings = rng.uniform(0.0, 2.0 * math.pi, size=n_points)
    return _displace_geodesic(lon0, lat0, ang, bearings)


def _sample_land_points(
    n_points: int, *, include_antarctica: bool, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample exact *n_points* terrestrial equal-area coordinates."""
    factor = 5.0
    for attempt in range(_MAX_LAND_ATTEMPTS):
        n_cand = max(128, math.ceil(float(n_points) * factor))
        lon_c, lat_c = _sample_equal_area_points(
            n_cand, jitter_fraction=0.5, seed=seed + attempt
        )
        mask = make_land_mask(lon_c, lat_c, include_antarctica=include_antarctica)
        land_idx = np.flatnonzero(mask)
        if land_idx.size >= n_points:
            rng = np.random.default_rng(seed)
            chosen = np.sort(rng.choice(land_idx, size=n_points, replace=False))
            return lon_c[chosen], lat_c[chosen]
        factor *= 2.0
    raise RuntimeError(
        f'Unable to sample {n_points} land points after {_MAX_LAND_ATTEMPTS} attempts.'
    )


def _encode_with_temporal(
    encoder: 'LocationEncoder',
    lon: NDArray[np.float64],
    lat: NDArray[np.float64],
    *,
    year: float | None = None,
    month: float | None = None,
) -> NDArray[np.float64]:
    """Encode coordinates in eval/inference mode with optional scalar temporal args."""
    n = lon.shape[0]
    kwargs: dict[str, Any] = {}
    if year is not None:
        kwargs['year'] = np.full(n, year, dtype=np.float64)
    if month is not None:
        kwargs['month'] = np.full(n, month, dtype=np.float64)

    module_states: dict[nn.Module, bool] | None = None
    if isinstance(encoder, nn.Module):
        module_states = {m: m.training for m in encoder.modules()}
        encoder.eval()
    try:
        with torch.inference_mode():
            raw = encoder.encode(lon, lat, **kwargs)
    finally:
        if module_states is not None:
            for mod, was_training in module_states.items():
                mod.train(was_training)

    arr = _to_float64_2d(raw, name='embeddings')
    if arr.shape[0] != n:
        raise ValueError(
            f'encoder returned {arr.shape[0]} embeddings for {n} input coordinates.'
        )
    return arr


def _validate_temporal_kwargs(
    temporal_kwargs: Mapping[str, Mapping[str, float]] | None, valid_names: set[str]
) -> dict[str, tuple[float | None, float | None]]:
    """Validate optional per-model temporal kwargs upfront."""
    parsed: dict[str, tuple[float | None, float | None]] = {}
    if temporal_kwargs is None:
        return parsed
    if not isinstance(temporal_kwargs, Mapping):
        raise TypeError('temporal_kwargs must be a mapping or None.')
    for name, kw in temporal_kwargs.items():
        if name not in valid_names:
            raise ValueError(f'temporal_kwargs contains unknown encoder name {name!r}.')
        if not isinstance(kw, Mapping):
            raise TypeError(f'temporal_kwargs[{name!r}] must be a mapping.')
        unknown_keys = set(kw.keys()) - _TEMPORAL_KEYS
        if unknown_keys:
            raise ValueError(
                f'temporal_kwargs[{name!r}] contains unsupported keys: '
                f'{sorted(unknown_keys)!r}.'
            )
        year = _validate_temporal_scalar(kw.get('year'), name=f'{name}.year')
        month = _validate_temporal_scalar(kw.get('month'), name=f'{name}.month')
        parsed[name] = (year, month)
    return parsed


def mutual_knn_alignment(
    x: NDArray[np.floating[Any]] | Tensor,
    y: NDArray[np.floating[Any]] | Tensor,
    *,
    k: int = 10,
    metric: DistanceMetric = 'cosine',
) -> float:
    """Compute Mutual *k*-NN representation alignment (Huh et al., ICML 2024).

    Measures the mean fraction of shared top-*k* nearest neighbors between two
    representations *x* and *y* evaluated on the same ``N`` locations. Boundary
    distance ties (within float64 rounding tolerance) are resolved via exact
    expectation over independent uniform tie-breaking, so constant or
    collinear-ray representations yield the exact random-chance baseline
    ``k / (N - 1)`` rather than spurious ``1.0``.

    Args:
        x: Finite real 2D array or tensor of shape ``(N, D_x)`` with ``N >= 2``.
        y: Finite real 2D array or tensor of shape ``(N, D_y)`` with ``N >= 2``.
        k: Number of nearest neighbors (``1 <= k < N``).
        metric: Pairwise distance metric (``'cosine'`` or ``'euclidean'``).

    Returns:
        Mutual *k*-NN alignment score in ``[0, 1]`` as a Python float.

    Raises:
        ValueError: If inputs have invalid shapes, mismatched sample counts,
            non-finite values, invalid *k*, or invalid *metric*.
    """
    x_arr = _to_float64_2d(x, name='x')
    y_arr = _to_float64_2d(y, name='y')
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f'x and y must have the same number of samples, '
            f'got {x_arr.shape[0]} and {y_arr.shape[0]}.'
        )
    n = x_arr.shape[0]
    k_val = _validate_int_range(k, name='k', minimum=1, maximum=n - 1)
    metric_val = _validate_metric(metric)

    w_x = _topk_weight_matrix(_pairwise_distances(x_arr, metric_val), k_val)
    w_y = _topk_weight_matrix(_pairwise_distances(y_arr, metric_val), k_val)
    overlap = float(w_x.multiply(w_y).sum()) / float(n * k_val)
    return float(np.clip(overlap, 0.0, 1.0))


def information_imbalance(
    x: NDArray[np.floating[Any]] | Tensor,
    y: NDArray[np.floating[Any]] | Tensor,
    *,
    k: int = 1,
    metric: DistanceMetric = 'cosine',
) -> float:
    """Compute directional Information Imbalance ``Delta(X -> Y)`` (Glielmo et al., 2022).

    Evaluates ``(2 / N) * mean(r_Y(i, j) for j in N_k^X(i))`` where ``r_Y`` are
    ULP-tolerant average neighbor ranks in ``[1, N - 1]`` under *y* and
    ``N_k^X(i)`` are the tie-averaged top-*k* nearest neighbors of point ``i``
    under *x*.

    Values near ``0`` (minimum ``(k + 1) / N``) indicate that *x* strongly
    determines local neighborhoods in *y*; values near ``1`` indicate that *x*
    carries no information about *y* (including when either space is constant).

    Args:
        x: Source representation of shape ``(N, D_x)`` with ``N >= 2``.
        y: Target representation of shape ``(N, D_y)`` with ``N >= 2``.
        k: Number of source nearest neighbors (``1 <= k < N``; default ``1``).
        metric: Pairwise distance metric (``'cosine'`` or ``'euclidean'``).

    Returns:
        Directional Information Imbalance ``Delta(X -> Y)`` as a Python float.

    Raises:
        ValueError: If inputs have invalid shapes, mismatched sample counts,
            non-finite values, invalid *k*, or invalid *metric*.
    """
    x_arr = _to_float64_2d(x, name='x')
    y_arr = _to_float64_2d(y, name='y')
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f'x and y must have the same number of samples, '
            f'got {x_arr.shape[0]} and {y_arr.shape[0]}.'
        )
    n = x_arr.shape[0]
    k_val = _validate_int_range(k, name='k', minimum=1, maximum=n - 1)
    metric_val = _validate_metric(metric)

    w_x = _topk_weight_matrix(_pairwise_distances(x_arr, metric_val), k_val)
    ranks_y = _average_rank_matrix(_pairwise_distances(y_arr, metric_val))
    return _imbalance_from_weights_and_ranks(w_x, ranks_y, k_val)


def geo_information_imbalance(
    embeddings: NDArray[np.floating[Any]] | Tensor,
    lon: NDArray[np.floating[Any]],
    lat: NDArray[np.floating[Any]],
    *,
    k: int = 1,
    metric: DistanceMetric = 'cosine',
) -> dict[str, float]:
    """Compare embeddings asymmetrically against exact spherical geodesic geography.

    Evaluates both directions of Information Imbalance between *embeddings* and
    exact unit-sphere geodesic distances:

    - ``imbalance_emb_to_geo``: ``Delta(emb -> geo)`` — low if embeddings
      uniquely pin down location; high if distant regions alias semantically.
    - ``imbalance_geo_to_emb``: ``Delta(geo -> emb)`` — low if nearby places
      stay close in embedding space; high if the encoder is rough or jittery.
    - ``imbalance_asymmetry``: ``Delta(emb -> geo) - Delta(geo -> emb)`` —
      positive for smooth semantic/climate compressors, negative for rough yet
      location-injective encoders.

    Args:
        embeddings: Finite real 2D array or tensor of shape ``(N, D)``.
        lon: 1D array of longitudes in WGS84 degrees of length ``N``.
        lat: 1D array of latitudes in WGS84 degrees (``[-90, 90]``) of length ``N``.
        k: Neighborhood order for Information Imbalance (``1 <= k < N``).
        metric: Pairwise distance metric in embedding space (``'cosine'`` or
            ``'euclidean'``); geographic distance is always exact spherical
            geodesic order.

    Returns:
        Dictionary with keys ``imbalance_emb_to_geo``, ``imbalance_geo_to_emb``,
        and ``imbalance_asymmetry``.

    Raises:
        ValueError: If inputs are invalid or lengths do not match.
    """
    emb_arr = _to_float64_2d(embeddings, name='embeddings')
    lon_arr, lat_arr = _validate_real_coords(lon, lat)
    n = emb_arr.shape[0]
    if lon_arr.shape[0] != n:
        raise ValueError(
            f'embeddings and coordinates must have the same length, '
            f'got {n} and {lon_arr.shape[0]}.'
        )
    k_val = _validate_int_range(k, name='k', minimum=1, maximum=n - 1)
    metric_val = _validate_metric(metric)

    geo_xyz = _lonlat_to_unit_xyz_exact(lon_arr, lat_arr)
    d_emb = _pairwise_distances(emb_arr, metric_val)
    d_geo = _pairwise_distances(geo_xyz, 'cosine')

    w_emb = _topk_weight_matrix(d_emb, k_val)
    w_geo = _topk_weight_matrix(d_geo, k_val)
    ranks_emb = _average_rank_matrix(d_emb)
    ranks_geo = _average_rank_matrix(d_geo)

    emb_to_geo = _imbalance_from_weights_and_ranks(w_emb, ranks_geo, k_val)
    geo_to_emb = _imbalance_from_weights_and_ranks(w_geo, ranks_emb, k_val)

    return {
        'imbalance_emb_to_geo': emb_to_geo,
        'imbalance_geo_to_emb': geo_to_emb,
        'imbalance_asymmetry': emb_to_geo - geo_to_emb,
    }


def _compute_cka_matrix(arrays: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Compute exact symmetric pairwise linear CKA matrix with bounded memory."""
    m = len(arrays)
    n_samples = arrays[0].shape[0]
    cka_mat = np.full((m, m), np.nan, dtype=np.float64)

    prepped: list[tuple[NDArray[np.float64] | None, float, bool]] = []
    for arr in arrays:
        unit = _prep_centered_unit(arr)
        if unit is None:
            prepped.append((None, 0.0, False))
        elif n_samples < unit.shape[1]:
            gram = unit @ unit.T
            prepped.append((gram, float(np.linalg.norm(gram)), True))
        else:
            prepped.append((unit, float(np.linalg.norm(unit.T @ unit)), False))

    for i in range(m):
        xi, norm_i, is_gram_i = prepped[i]
        if xi is None:
            continue
        cka_mat[i, i] = 1.0
        for j in range(i + 1, m):
            xj, norm_j, is_gram_j = prepped[j]
            if xj is None:
                continue
            if is_gram_i and is_gram_j:
                hsic = float(np.sum(xi * xj))
            elif is_gram_i:
                proj = xi @ xj
                hsic = float(np.sum(xj * proj))
            elif is_gram_j:
                proj = xj @ xi
                hsic = float(np.sum(xi * proj))
            else:
                cross = xj.T @ xi
                hsic = float(np.sum(cross * cross))
            val = float(np.clip(hsic / (norm_i * norm_j), 0.0, 1.0))
            cka_mat[i, j] = val
            cka_mat[j, i] = val
    return cka_mat


def _cross_model_alignment_core(
    names: list[str],
    arrays: list[NDArray[np.float64]],
    *,
    k_knn: int,
    k_imbalance: int,
    metric: DistanceMetric,
    geo_xyz: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Run pairwise CKA, Mutual *k*-NN, Information Imbalance, and optional geo pass."""
    m = len(names)
    n_samples = arrays[0].shape[0]

    cka_mat = _compute_cka_matrix(arrays)
    mknn_mat = np.zeros((m, m), dtype=np.float64)
    imb_mat = np.zeros((m, m), dtype=np.float64)

    w_knn_list: list[csr_matrix] = []
    w_imb_list: list[csr_matrix] = []
    for arr in arrays:
        dists = _pairwise_distances(arr, metric)
        w_knn = _topk_weight_matrix(dists, k_knn)
        w_imb = (
            w_knn if k_imbalance == k_knn else _topk_weight_matrix(dists, k_imbalance)
        )
        w_knn_list.append(w_knn)
        w_imb_list.append(w_imb)

    denom_knn = float(n_samples * k_knn)
    for i in range(m):
        mknn_mat[i, i] = float(
            np.clip(
                float(w_knn_list[i].multiply(w_knn_list[i]).sum()) / denom_knn, 0.0, 1.0
            )
        )
        for j in range(i + 1, m):
            ov = float(
                np.clip(
                    float(w_knn_list[i].multiply(w_knn_list[j]).sum()) / denom_knn,
                    0.0,
                    1.0,
                )
            )
            mknn_mat[i, j] = ov
            mknn_mat[j, i] = ov

    geo_state: (
        tuple[csr_matrix, NDArray[np.float64], dict[str, dict[str, float]]] | None
    ) = None
    if geo_xyz is not None:
        d_geo = _pairwise_distances(geo_xyz, 'cosine')
        geo_state = (
            _topk_weight_matrix(d_geo, k_imbalance),
            _average_rank_matrix(d_geo),
            {},
        )

    for j in range(m):
        ranks_j = _average_rank_matrix(_pairwise_distances(arrays[j], metric))
        for i in range(m):
            imb_mat[i, j] = _imbalance_from_weights_and_ranks(
                w_imb_list[i], ranks_j, k_imbalance
            )
        if geo_state is not None:
            w_geo, ranks_geo, geo_imbalance = geo_state
            emb_to_geo = _imbalance_from_weights_and_ranks(
                w_imb_list[j], ranks_geo, k_imbalance
            )
            geo_to_emb = _imbalance_from_weights_and_ranks(w_geo, ranks_j, k_imbalance)
            geo_imbalance[names[j]] = {
                'imbalance_emb_to_geo': emb_to_geo,
                'imbalance_geo_to_emb': geo_to_emb,
                'imbalance_asymmetry': emb_to_geo - geo_to_emb,
            }

    out: dict[str, Any] = {
        'model_names': names,
        'linear_cka': cka_mat,
        'mutual_knn': mknn_mat,
        'information_imbalance': imb_mat,
    }
    if geo_state is not None:
        out['geo_imbalance'] = geo_state[2]
    return out


def cross_model_alignment(
    embeddings_by_model: Mapping[str, NDArray[np.floating[Any]] | Tensor],
    *,
    k_knn: int = 10,
    k_imbalance: int = 1,
    metric: DistanceMetric = 'cosine',
) -> dict[str, Any]:
    """Compute pairwise CKA, Mutual *k*-NN, and Information Imbalance matrices.

    Evaluates all ``M x M`` pairs of representations over a shared set of ``N``
    locations while streaming one ``(N, N)`` distance/rank matrix at a time.

    Args:
        embeddings_by_model: Non-empty mapping of model name to finite 2D
            embeddings of shape ``(N, D_m)`` sharing the same sample count ``N``.
        k_knn: Neighborhood size for Mutual *k*-NN alignment (``1 <= k_knn < N``).
        k_imbalance: Neighborhood size for directional Information Imbalance
            (``1 <= k_imbalance < N``).
        metric: Pairwise distance metric (``'cosine'`` or ``'euclidean'``).

    Returns:
        Dictionary with keys ``model_names``, ``linear_cka`` ``(M, M)``,
        ``mutual_knn`` ``(M, M)``, and ``information_imbalance`` ``(M, M)``
        where entry ``[i, j]`` is ``Delta(model_i -> model_j)``.

    Raises:
        ValueError: If *embeddings_by_model* is not a non-empty mapping,
            embeddings have invalid or mismatched sample counts, or parameters
            are invalid.
    """
    if not isinstance(embeddings_by_model, Mapping) or len(embeddings_by_model) == 0:
        raise ValueError('embeddings_by_model must be a non-empty mapping.')
    metric_val = _validate_metric(metric)

    names = list(embeddings_by_model.keys())
    arrays: list[NDArray[np.float64]] = []
    n_samples: int | None = None
    for name in names:
        arr = _to_float64_2d(embeddings_by_model[name], name=name)
        if n_samples is None:
            n_samples = arr.shape[0]
        elif arr.shape[0] != n_samples:
            raise ValueError(
                f'All embeddings must have the same sample count, '
                f'got {n_samples} and {arr.shape[0]} for {name!r}.'
            )
        arrays.append(arr)

    n_total = arrays[0].shape[0]
    k_knn_val = _validate_int_range(k_knn, name='k_knn', minimum=1, maximum=n_total - 1)
    k_imb_val = _validate_int_range(
        k_imbalance, name='k_imbalance', minimum=1, maximum=n_total - 1
    )
    return _cross_model_alignment_core(
        names, arrays, k_knn=k_knn_val, k_imbalance=k_imb_val, metric=metric_val
    )


def analyze_alignment(
    encoders: Mapping[str, 'LocationEncoder'],
    *,
    n_points: int = 1024,
    k_knn: int = 10,
    k_imbalance: int = 1,
    metric: DistanceMetric = 'cosine',
    land_only: bool = False,
    include_antarctica: bool = True,
    temporal_kwargs: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run cross-model alignment and geographic information imbalance on encoders.

    Samples a shared equal-area spherical probe grid (either global or filtered
    to terrestrial land via ``land_only=True``), encodes all models on the exact
    same coordinates, and computes pairwise CKA, Mutual *k*-NN, directional
    Information Imbalance, and per-model geographic Information Imbalance in a
    single shared pass.

    Args:
        encoders: Non-empty mapping of model name to instantiated
            :class:`~neuralftw.models.LocationEncoder`.
        n_points: Number of shared spherical probe points (must be >= 3).
        k_knn: Neighborhood order for Mutual *k*-NN alignment (``1 <= k_knn < n_points``).
        k_imbalance: Neighborhood order for directional Information Imbalance
            (``1 <= k_imbalance < n_points``).
        metric: Embedding pairwise distance metric (``'cosine'`` or ``'euclidean'``).
        land_only: If ``True``, restrict probe coordinates to terrestrial land.
        include_antarctica: Whether Antarctica counts as land when ``land_only=True``.
        temporal_kwargs: Optional mapping of ``model_name -> {'year': ..., 'month': ...}``
            scalar temporal inputs forwarded to each matching encoder.
        seed: Random seed for equal-area jitter and land subsampling.

    Returns:
        Dictionary containing ``model_names``, ``linear_cka``, ``mutual_knn``,
        ``information_imbalance``, ``geo_imbalance`` (per-model dict), ``lon``,
        ``lat``, ``n_points``, and ``land_only``.

    Raises:
        ValueError: If *encoders* or parameters are invalid.
    """
    if not isinstance(encoders, Mapping) or len(encoders) == 0:
        raise ValueError('encoders must be a non-empty mapping.')
    n_val = _validate_int_range(n_points, name='n_points', minimum=3)
    k_knn_val = _validate_int_range(k_knn, name='k_knn', minimum=1, maximum=n_val - 1)
    k_imb_val = _validate_int_range(
        k_imbalance, name='k_imbalance', minimum=1, maximum=n_val - 1
    )
    metric_val = _validate_metric(metric)
    land_val = _validate_bool(land_only, name='land_only')
    antarctica_val = _validate_bool(include_antarctica, name='include_antarctica')
    seed_val = _validate_int_range(seed, name='seed', minimum=0)
    parsed_temporal = _validate_temporal_kwargs(temporal_kwargs, set(encoders.keys()))

    if land_val:
        lon, lat = _sample_land_points(
            n_val, include_antarctica=antarctica_val, seed=seed_val
        )
    else:
        lon, lat = _sample_equal_area_points(n_val, jitter_fraction=0.5, seed=seed_val)

    names = list(encoders.keys())
    arrays: list[NDArray[np.float64]] = []
    for name in names:
        year, month = parsed_temporal.get(name, (None, None))
        arrays.append(
            _encode_with_temporal(encoders[name], lon, lat, year=year, month=month)
        )

    geo_xyz = _lonlat_to_unit_xyz_exact(lon, lat)
    result = _cross_model_alignment_core(
        names,
        arrays,
        k_knn=k_knn_val,
        k_imbalance=k_imb_val,
        metric=metric_val,
        geo_xyz=geo_xyz,
    )
    result['lon'] = lon
    result['lat'] = lat
    result['n_points'] = n_val
    result['land_only'] = land_val
    return result
