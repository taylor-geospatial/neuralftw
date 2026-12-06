# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""INR codec efficiency, ONNX quantization drift, and geodesic spline density."""

import gc
import math
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from ..models.onnx import ONNX_PRESET_PRECISIONS
from ..models.registry import get_model
from ..viz import make_land_mask
from .variogram import EARTH_RADIUS_KM, sample_sphere_points

if TYPE_CHECKING:
    from ..models._base import LocationEncoder

_ACTIVE_SPAN_EPS: float = 1e-8
_TURNING_REL_TOL: float = 1e-6
_ULP_SPAN_MULT: float = 32.0
_ULP_STEP_MULT: float = 8.0
_CPWL_MODULES: tuple[type[nn.Module], ...] = (nn.ReLU, nn.LeakyReLU, nn.PReLU)
_MAX_LAND_ATTEMPTS: int = 12
_MAX_LAND_TRANSECT_ATTEMPTS: int = 24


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
        if raw.dtype == np.bool_ or np.iscomplexobj(raw):
            raise ValueError(f'{name} must be a real numeric 2D array or tensor.')
        arr = raw.astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(
            f'{name} must be a 2D array with at least 2 samples and 1 feature.'
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must contain only finite values.')
    return arr


def _validate_positive_int(value: Any, *, name: str, minimum: int = 1) -> int:
    """Validate that *value* is a non-boolean integer at least *minimum*."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an int >= {minimum}, got {value!r}.')
    return value


def _validate_positive_float(value: Any, *, name: str) -> float:
    """Validate that *value* is a finite non-boolean positive float."""
    if isinstance(value, bool) or not np.isfinite(val := float(value)) or val <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}.')
    return val


def _measure_onnx_disk_mib(encoder: Any) -> float | None:
    """Return on-disk size in MiB for an ONNX model plus optional ``.data`` sidecar."""
    raw_path = getattr(encoder, 'model_path', None)
    if not isinstance(raw_path, (str, os.PathLike)):
        return None
    model_path = os.fspath(raw_path)
    if not os.path.exists(model_path):
        return None
    total_bytes = os.path.getsize(model_path)
    sidecar = f'{model_path}.data'
    if os.path.exists(sidecar):
        total_bytes += os.path.getsize(sidecar)
    return float(total_bytes) / (1024.0 * 1024.0)


def _knn_indices(
    arr: NDArray[np.float64], k: int, chunk_size: int = 512
) -> NDArray[np.intp]:
    """Return top-*k* Euclidean neighbor indices (excluding self) for every row."""
    n = arr.shape[0]
    out = np.empty((n, k), dtype=np.intp)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        dists = cdist(arr[start:stop], arr, metric='euclidean')
        rows = np.arange(stop - start)
        dists[rows, rows + start] = np.inf
        out[start:stop] = np.argsort(dists, axis=1, kind='stable')[:, :k]
    return out


def _validate_bool_flag(value: Any, *, name: str) -> bool:
    """Validate that *value* is strictly a boolean."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be a bool, got {type(value).__name__}.')
    return bool(value)


def _sample_codec_land_points(
    n: int, *, include_antarctica: bool, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample *n* area-uniform terrestrial land points via bounded rejection."""
    rng = np.random.default_rng(seed)
    got_lon: list[NDArray[np.float64]] = []
    got_lat: list[NDArray[np.float64]] = []
    total = 0
    batch = max(n * 5, 256)
    max_batch = max(n * 32, 4096)
    for _ in range(_MAX_LAND_ATTEMPTS):
        sub_seed = int(rng.integers(0, 2**31))
        lo, la = sample_sphere_points(batch, seed=sub_seed)
        mask = make_land_mask(lo, la, include_antarctica=include_antarctica)
        if np.any(mask):
            got_lon.append(lo[mask])
            got_lat.append(la[mask])
            total += int(np.sum(mask))
            if total >= n:
                return np.concatenate(got_lon)[:n], np.concatenate(got_lat)[:n]
        batch = min(batch * 2, max_batch)
    raise ValueError(
        f'Unable to sample {n} land coordinates (include_antarctica={include_antarctica}).'
    )


def _build_great_circle_arcs(
    lon0: NDArray[np.float64],
    lat0: NDArray[np.float64],
    bearings: NDArray[np.float64],
    steps_per_transect: int,
    arc_km: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct great-circle arcs from starting coordinates and initial bearings."""
    p1 = np.radians(lat0)[:, None]
    l1 = np.radians(lon0)[:, None]
    sin_p1 = np.sin(p1)
    cos_p1 = np.cos(p1)
    sin_l1 = np.sin(l1)
    cos_l1 = np.cos(l1)
    cos_b = np.cos(bearings)[:, None]
    sin_b = np.sin(bearings)[:, None]

    ang = np.linspace(
        0.0, arc_km / EARTH_RADIUS_KM, steps_per_transect, dtype=np.float64
    )[None, :]
    cos_ang = np.cos(ang)
    sin_ang = np.sin(ang)

    qx = cos_ang * (cos_p1 * cos_l1) + sin_ang * (
        -cos_b * sin_p1 * cos_l1 - sin_b * sin_l1
    )
    qy = cos_ang * (cos_p1 * sin_l1) + sin_ang * (
        -cos_b * sin_p1 * sin_l1 + sin_b * cos_l1
    )
    qz = cos_ang * sin_p1 + sin_ang * (cos_b * cos_p1)

    lats = np.degrees(np.arctan2(qz, np.hypot(qx, qy))).astype(np.float64)
    lons = ((np.degrees(np.arctan2(qy, qx)) + 180.0) % 360.0 - 180.0).astype(np.float64)
    return lons, lats


def _sample_great_circle_transects(
    n_transects: int, steps_per_transect: int, arc_km: float, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample random great-circle transects in a pole-safe 3D tangent frame."""
    rng = np.random.default_rng(seed)
    sin_lat = rng.uniform(-1.0, 1.0, size=n_transects)
    lat0 = np.degrees(np.arcsin(sin_lat))
    lon0 = rng.uniform(-180.0, 180.0, size=n_transects)
    bearings = rng.uniform(0.0, 2.0 * np.pi, size=n_transects)
    return _build_great_circle_arcs(lon0, lat0, bearings, steps_per_transect, arc_km)


def _sample_land_transects(
    n_transects: int,
    steps_per_transect: int,
    arc_km: float,
    *,
    include_antarctica: bool,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample great-circle transects whose every sample lies strictly on land."""
    rng = np.random.default_rng(seed)
    got_lon: list[NDArray[np.float64]] = []
    got_lat: list[NDArray[np.float64]] = []
    total = 0
    batch = max(n_transects * 6, 32)
    for _ in range(_MAX_LAND_TRANSECT_ATTEMPTS):
        sub_seed = int(rng.integers(0, 2**31))
        lon0, lat0 = _sample_codec_land_points(
            batch, include_antarctica=include_antarctica, seed=sub_seed
        )
        bearings = rng.uniform(0.0, 2.0 * np.pi, size=batch)
        tlon, tlat = _build_great_circle_arcs(
            lon0, lat0, bearings, steps_per_transect, arc_km
        )
        valid = np.all(
            make_land_mask(tlon, tlat, include_antarctica=include_antarctica), axis=1
        )
        if np.any(valid):
            got_lon.append(tlon[valid])
            got_lat.append(tlat[valid])
            total += int(np.sum(valid))
            if total >= n_transects:
                return (
                    np.concatenate(got_lon, axis=0)[:n_transects],
                    np.concatenate(got_lat, axis=0)[:n_transects],
                )
        batch = min(batch * 2, 1024)
    raise ValueError(
        f'Unable to sample {n_transects} purely terrestrial transects of length '
        f'{arc_km} km (include_antarctica={include_antarctica}).'
    )


def _transect_turning_points(emb: NDArray[np.float64]) -> float:
    """Count mean discrete turning points across active channels of one transect.

    Gates both channel activity and step deadband against the ``float32`` ULP of
    each channel's peak magnitude so flat plateaus with DC offsets do not count
    rounding jitter as oscillations.
    """
    spans = np.ptp(emb, axis=0)
    max_abs = np.max(np.abs(emb), axis=0)
    ulp = np.spacing(max_abs.astype(np.float32)).astype(np.float64)
    active = np.flatnonzero(spans > np.maximum(_ACTIVE_SPAN_EPS, _ULP_SPAN_MULT * ulp))
    if active.size == 0:
        return 0.0
    diffs = np.diff(emb[:, active], axis=0)
    tols = np.maximum(_TURNING_REL_TOL * spans[active], _ULP_STEP_MULT * ulp[active])
    total = 0
    for col in range(active.size):
        col_diff = diffs[:, col]
        nz = np.sign(col_diff[np.abs(col_diff) > tols[col]])
        total += int(np.sum(nz[1:] != nz[:-1]))
    return float(total) / float(active.size)


def _prep_centered_unit(arr: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Center and Frobenius-normalize *arr* safely across extreme magnitudes."""
    if float(np.max(np.abs(arr))) > 1e300:
        arr = arr * 0.25
    lo = np.min(arr, axis=0, keepdims=True)
    span = np.max(arr, axis=0, keepdims=True) - lo
    max_span = float(np.max(span))
    if max_span <= 0.0:
        return None
    scaled = (arr - (lo + 0.5 * span)) / max_span
    centered = scaled - scaled.mean(axis=0, keepdims=True)
    return centered / float(np.linalg.norm(centered))


def linear_cka(
    x: NDArray[np.floating[Any]] | Tensor, y: NDArray[np.floating[Any]] | Tensor
) -> float:
    """Compute exact linear Centered Kernel Alignment (CKA) in float64.

    Evaluates ``||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)`` where
    ``X_c`` and ``Y_c`` are column-centered representations. Invariant to
    orthogonal transformations and isotropic scaling (including extreme scales),
    and supports differing embedding widths across *x* and *y*.

    Args:
        x: Finite real 2D array or PyTorch tensor of shape ``(N, D_x)`` with
            ``N >= 2``.
        y: Finite real 2D array or PyTorch tensor of shape ``(N, D_y)`` with
            ``N >= 2``.

    Returns:
        Linear CKA similarity in ``[0, 1]`` as a Python float, or ``nan`` if
        either representation is constant (zero variance).

    Raises:
        ValueError: If *x* or *y* is not a valid finite 2D matrix or their sample
            counts differ.
    """
    x_arr = _to_float64_2d(x, name='x')
    y_arr = _to_float64_2d(y, name='y')
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f'x and y must have the same number of samples, '
            f'got {x_arr.shape[0]} and {y_arr.shape[0]}.'
        )

    xn = _prep_centered_unit(x_arr)
    yn = _prep_centered_unit(y_arr)
    if xn is None or yn is None:
        return float('nan')

    n_samples = xn.shape[0]
    if n_samples < min(xn.shape[1], yn.shape[1]):
        kx = xn @ xn.T
        ky = yn @ yn.T
        hsic_xy = float(np.sum(kx * ky))
        norm_xx = float(np.linalg.norm(kx))
        norm_yy = float(np.linalg.norm(ky))
    else:
        cross = yn.T @ xn
        hsic_xy = float(np.sum(cross * cross))
        norm_xx = float(
            np.linalg.norm(xn.T @ xn if n_samples >= xn.shape[1] else xn @ xn.T)
        )
        norm_yy = float(
            np.linalg.norm(yn.T @ yn if n_samples >= yn.shape[1] else yn @ yn.T)
        )
    return float(np.clip(hsic_xy / (norm_xx * norm_yy), 0.0, 1.0))


def embedding_quantization_drift(
    ref_embeddings: NDArray[np.floating[Any]] | Tensor,
    quant_embeddings: NDArray[np.floating[Any]] | Tensor,
    *,
    k: int = 10,
) -> dict[str, float]:
    """Measure representational drift between reference and quantized embeddings.

    Computes per-sample cosine alignment (treating identical zero-norm rows as
    exact ``1.0`` matches), tail cosine degradation (5th percentile), scale-free
    mean relative L2 distortion, global linear CKA similarity, and local top-*k*
    Euclidean neighborhood preservation.

    Args:
        ref_embeddings: Finite reference embedding matrix of shape ``(N, D)``.
        quant_embeddings: Finite quantized or compressed embedding matrix of
            shape ``(N, D)`` matching *ref_embeddings*.
        k: Number of Euclidean nearest neighbors used for ``knn_overlap_at_k``
            (must satisfy ``1 <= k < N``).

    Returns:
        Dictionary containing ``'cosine_mean'``, ``'cosine_p05'``,
        ``'relative_l2_error'``, ``'linear_cka'``, and ``'knn_overlap_at_k'``.

    Raises:
        ValueError: If inputs are malformed/non-finite, shapes differ, or *k* is
            out of range.
    """
    ref = _to_float64_2d(ref_embeddings, name='ref_embeddings')
    quant = _to_float64_2d(quant_embeddings, name='quant_embeddings')
    if ref.shape != quant.shape:
        raise ValueError(
            f'ref_embeddings and quant_embeddings must have the same shape, '
            f'got {ref.shape} and {quant.shape}.'
        )
    n_samples = ref.shape[0]
    k_val = _validate_positive_int(k, name='k', minimum=1)
    if k_val >= n_samples:
        raise ValueError(
            f'k must be smaller than number of samples, '
            f'got k={k_val} for n_samples={n_samples}.'
        )

    r_norms = np.linalg.norm(ref, axis=1)
    q_norms = np.linalg.norm(quant, axis=1)
    dots = np.sum(ref * quant, axis=1)
    denom = r_norms * q_norms
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    both_zero = (r_norms == 0.0) & (q_norms == 0.0)
    cosines = np.where(
        denom > 0.0,
        np.clip(dots / safe_denom, -1.0, 1.0),
        np.where(both_zero, 1.0, 0.0),
    )

    mean_diff = float(np.mean(np.linalg.norm(quant - ref, axis=1)))
    mean_r = float(np.mean(r_norms))
    if mean_r == 0.0:
        rel_l2 = 0.0 if mean_diff == 0.0 else float('inf')
    else:
        rel_l2 = mean_diff / mean_r
    cka = linear_cka(ref, quant)

    ref_nn = _knn_indices(ref, k_val)
    quant_nn = _knn_indices(quant, k_val)
    overlap_sum = sum(
        int(np.isin(r, q).sum()) for r, q in zip(ref_nn, quant_nn, strict=True)
    )
    knn_overlap = float(overlap_sum) / float(n_samples * k_val)

    return {
        'cosine_mean': float(np.mean(cosines)),
        'cosine_p05': float(np.percentile(cosines, 5.0)),
        'relative_l2_error': rel_l2,
        'linear_cka': cka,
        'knn_overlap_at_k': knn_overlap,
    }


def analyze_quantization_drift(
    model_name: str,
    *,
    precisions: Sequence[str] | None = None,
    ref_precision: str | None = None,
    n_points: int = 512,
    k: int = 10,
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    device: str | torch.device = 'cpu',
    num_threads: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Evaluate ONNX quantization drift and compression ratio across precisions.

    Loads the reference ONNX precision via :func:`~neuralftw.models.get_model`,
    encodes *n_points* uniform-area coordinates (globally or strictly on
    terrestrial land when ``land_only=True``), and measures disk compression
    and embedding fidelity for each target precision.

    Args:
        model_name: Registered ONNX preset identifier in
            :data:`~neuralftw.models.onnx.ONNX_PRESET_PRECISIONS`.
        precisions: Optional sequence of target ONNX precisions to compare against
            *ref_precision*. Defaults to all available precisions for *model_name*
            other than *ref_precision*.
        ref_precision: Optional reference ONNX precision. Defaults to ``'fp32'``
            when available for *model_name*, otherwise the first available
            precision.
        n_points: Number of uniform-area coordinates sampled.
        k: Number of nearest neighbors used for ``knn_overlap_at_k``.
        land_only: If ``True``, restrict sampled coordinates strictly to
            terrestrial land. Recommended for land-trained encoders.
        include_antarctica: Whether Antarctica counts as land when ``land_only=True``.
        year: Optional constant observation year forwarded to the encoder.
        month: Optional constant calendar month (1--12) forwarded to the encoder.
        device: Execution device passed to :func:`~neuralftw.models.get_model`.
        num_threads: Optional ONNX Runtime intra-op CPU thread limit (int >= 1).
        seed: Random seed for reproducible coordinate sampling.

    Returns:
        List of dictionaries (one per target precision) containing ``'model_name'``,
        ``'ref_precision'``, ``'precision'``, ``'ref_disk_mib'``, ``'disk_mib'``,
        ``'compression_ratio'``, and all drift metrics from
        :func:`embedding_quantization_drift`.

    Raises:
        ValueError: If *model_name*, *precisions*, *ref_precision*, *n_points*,
            *k*, or *num_threads* is invalid.
    """
    if model_name not in ONNX_PRESET_PRECISIONS:
        supported = ', '.join(sorted(ONNX_PRESET_PRECISIONS))
        raise ValueError(
            f'Preset {model_name!r} does not have an ONNX export. '
            f'Supported ONNX presets: {supported}.'
        )
    available = ONNX_PRESET_PRECISIONS[model_name]

    n_pts = _validate_positive_int(n_points, name='n_points', minimum=2)
    k_val = _validate_positive_int(k, name='k', minimum=1)
    if k_val >= n_pts:
        raise ValueError(
            f'k must be smaller than n_points, got k={k_val} for n_points={n_pts}.'
        )
    land_val = _validate_bool_flag(land_only, name='land_only')
    antarctica_val = _validate_bool_flag(include_antarctica, name='include_antarctica')
    threads: int | None = None
    if num_threads is not None:
        threads = _validate_positive_int(num_threads, name='num_threads', minimum=1)

    if ref_precision is None:
        resolved_ref = 'fp32' if 'fp32' in available else available[0]
    else:
        if ref_precision not in available:
            raise ValueError(
                f'ref_precision {ref_precision!r} is not available for ONNX preset '
                f'{model_name!r}. Available precisions: {", ".join(available)}.'
            )
        resolved_ref = ref_precision

    if precisions is None:
        targets = [p for p in available if p != resolved_ref]
    else:
        if isinstance(precisions, str):
            raise ValueError(
                'precisions must be a sequence of precision names, not a bare string.'
            )
        targets = []
        for prec in precisions:
            if prec not in available:
                raise ValueError(
                    f'Precision {prec!r} is not available for ONNX preset '
                    f'{model_name!r}. Available precisions: {", ".join(available)}.'
                )
            if prec not in targets:
                targets.append(prec)

    if not targets:
        return []

    if land_val:
        lon, lat = _sample_codec_land_points(
            n_pts, include_antarctica=antarctica_val, seed=seed
        )
    else:
        lon, lat = sample_sphere_points(n_pts, seed=seed)
    year_arr = None if year is None else np.full(n_pts, float(year), dtype=np.float64)
    month_arr = (
        None if month is None else np.full(n_pts, float(month), dtype=np.float64)
    )
    has_temporal = year_arr is not None or month_arr is not None

    ref_encoder = get_model(
        model_name,
        backend='onnx',
        precision=resolved_ref,
        device=device,
        num_threads=threads,
    )
    try:
        ref_disk_mib = _measure_onnx_disk_mib(ref_encoder)
        ref_embeddings = (
            ref_encoder.encode(lon, lat, year=year_arr, month=month_arr)
            if has_temporal
            else ref_encoder.encode(lon, lat)
        )
    finally:
        del ref_encoder
        gc.collect()

    rows: list[dict[str, Any]] = []
    for prec in targets:
        if prec == resolved_ref:
            quant_embeddings = ref_embeddings
            disk_mib = ref_disk_mib
        else:
            quant_encoder = get_model(
                model_name,
                backend='onnx',
                precision=prec,
                device=device,
                num_threads=threads,
            )
            try:
                disk_mib = _measure_onnx_disk_mib(quant_encoder)
                quant_embeddings = (
                    quant_encoder.encode(lon, lat, year=year_arr, month=month_arr)
                    if has_temporal
                    else quant_encoder.encode(lon, lat)
                )
            finally:
                del quant_encoder
                gc.collect()

        drift = embedding_quantization_drift(ref_embeddings, quant_embeddings, k=k_val)
        compression_ratio: float | None = (
            ref_disk_mib / disk_mib
            if ref_disk_mib is not None and disk_mib is not None and disk_mib > 0.0
            else None
        )
        rows.append(
            {
                'model_name': model_name,
                'ref_precision': resolved_ref,
                'precision': prec,
                'ref_disk_mib': ref_disk_mib,
                'disk_mib': disk_mib,
                'compression_ratio': compression_ratio,
                **drift,
            }
        )
    return rows


def rate_resolution_metrics(
    disk_mib: float,
    *,
    l_95: float | None = None,
    lmax: int | None = None,
    half_sill_km: float | None = None,
    downstream_score: float | None = None,
) -> dict[str, float | bool | None]:
    """Compute rate-resolution and rate-distortion efficiency metrics for an INR.

    Converts checkpoint storage size into total bits and normalizes it against
    spherical harmonic degrees of freedom ``(l_95 + 1)^2``, exact spherical-cap
    resolved cells ``1 / sin^2(min(half_sill_km, pi * R) / (2 * R))``, and
    downstream benchmark accuracy. Note that when *l_95* approaches the SHT
    cutoff *lmax*, ``bits_per_harmonic_dof`` is an upper bound; pass *lmax* to
    populate ``'l_95_saturated'``.

    Args:
        disk_mib: On-disk model size in mebibytes (must be finite and positive).
        l_95: Optional effective 95%-energy spherical harmonic bandwidth degree.
        lmax: Optional SHT maximum degree used to compute *l_95*. When provided,
            flags ``'l_95_saturated'`` if ``l_95 >= lmax - 1``.
        half_sill_km: Optional implicit spatial half-sill distance in kilometres.
        downstream_score: Optional finite downstream benchmark score (e.g. R2 or
            accuracy).

    Returns:
        Dictionary containing ``'disk_mib'``, ``'total_bits'``,
        ``'bits_per_harmonic_dof'``, ``'l_95_saturated'``,
        ``'bits_per_resolved_cell'``, and ``'score_per_mib'``.

    Raises:
        TypeError: If any optional numeric argument is a boolean.
        ValueError: If *disk_mib* or *lmax* is invalid.
    """
    disk_mib_f = _validate_positive_float(disk_mib, name='disk_mib')
    lmax_val: int | None = None
    if lmax is not None:
        lmax_val = _validate_positive_int(lmax, name='lmax', minimum=1)
    for opt_name, opt_val in (
        ('l_95', l_95),
        ('half_sill_km', half_sill_km),
        ('downstream_score', downstream_score),
    ):
        if isinstance(opt_val, bool):
            raise TypeError(f'{opt_name} must not be a boolean, got {opt_val!r}.')

    total_bits = disk_mib_f * 1024.0 * 1024.0 * 8.0

    bits_per_harmonic_dof: float | None = None
    l_95_saturated: bool | None = None
    if l_95 is not None and np.isfinite(l_95) and l_95 > 0:
        l95_f = float(l_95)
        bits_per_harmonic_dof = total_bits / ((l95_f + 1.0) ** 2)
        if lmax_val is not None:
            l_95_saturated = l95_f >= float(lmax_val - 1)

    bits_per_resolved_cell: float | None = None
    if half_sill_km is not None and np.isfinite(half_sill_km) and half_sill_km > 0.0:
        # Exact spherical cap fraction: (2*pi*R^2*(1 - cos(h/R))) / (4*pi*R^2) = sin^2(h/(2R)).
        half_angle = min(float(half_sill_km), math.pi * EARTH_RADIUS_KM) / (
            2.0 * EARTH_RADIUS_KM
        )
        bits_per_resolved_cell = total_bits * (math.sin(half_angle) ** 2)

    score_per_mib: float | None = (
        float(downstream_score) / disk_mib_f
        if downstream_score is not None and np.isfinite(downstream_score)
        else None
    )

    return {
        'disk_mib': disk_mib_f,
        'total_bits': total_bits,
        'bits_per_harmonic_dof': bits_per_harmonic_dof,
        'l_95_saturated': l_95_saturated,
        'bits_per_resolved_cell': bits_per_resolved_cell,
        'score_per_mib': score_per_mib,
    }


def geodesic_spline_density(
    encoder: 'LocationEncoder',
    *,
    n_transects: int = 8,
    steps_per_transect: int = 256,
    arc_km: float = 2000.0,
    land_only: bool = False,
    include_antarctica: bool = True,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, float | None]:
    """Measure 1D spline hyperplane-crossing density and variation along geodesic transects.

    Samples *n_transects* uniform random great-circle arcs of length *arc_km* on
    the sphere (or strictly over terrestrial land when ``land_only=True``). For
    PyTorch :class:`torch.nn.Module` encoders containing continuous
    piecewise-linear activations (``nn.ReLU``, ``nn.LeakyReLU``, ``nn.PReLU``),
    registers forward pre-hooks to record binary pre-activation sign codes
    ``x > 0`` and counts Hamming hyperplane crossings ``sum(codes[t+1] != codes[t])``
    (the continuum-limit SplineCam 1D linear region density) alongside
    ``relu_step_saturation`` (fraction of sample steps with at least one bit
    flip). Note that functional calls such as ``F.relu`` cannot be observed via
    module hooks. For all encoders (including SIREN, GELU, hash-grid, ONNX, and
    duck-typed encoders), computes ULP-guarded discrete output turning-point
    density across active channels and total embedding path variation per 1,000 km.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        n_transects: Number of random great-circle transects to evaluate.
        steps_per_transect: Number of evenly spaced samples along each transect
            (must be at least 3).
        arc_km: Geodesic arc length of each transect in kilometres (must be
            finite and positive).
        land_only: If ``True``, keep only transects whose every sample lies on
            terrestrial land. Recommended for land-trained encoders.
        include_antarctica: Whether Antarctica counts as land when ``land_only=True``.
        year: Optional constant observation year broadcast across all transect
            points.
        month: Optional constant calendar month broadcast across all transect
            points.
        seed: Random seed for reproducible transect sampling.

    Returns:
        Dictionary containing ``'n_cpwl_modules'``,
        ``'relu_transitions_per_1000km'`` (``None`` when ``n_cpwl_modules == 0``),
        ``'relu_step_saturation'`` (``None`` when ``n_cpwl_modules == 0``),
        ``'turning_points_per_1000km'``, and ``'total_variation_per_1000km'``.

    Raises:
        ValueError: If *n_transects*, *steps_per_transect*, or *arc_km* is
            invalid, or if *encoder* produces non-finite embeddings.
    """
    n_trans = _validate_positive_int(n_transects, name='n_transects', minimum=1)
    n_steps = _validate_positive_int(
        steps_per_transect, name='steps_per_transect', minimum=3
    )
    arc_val = _validate_positive_float(arc_km, name='arc_km')
    land_val = _validate_bool_flag(land_only, name='land_only')
    antarctica_val = _validate_bool_flag(include_antarctica, name='include_antarctica')

    if land_val:
        lons, lats = _sample_land_transects(
            n_trans, n_steps, arc_val, include_antarctica=antarctica_val, seed=seed
        )
    else:
        lons, lats = _sample_great_circle_transects(n_trans, n_steps, arc_val, seed)
    year_arr = None if year is None else np.full(n_steps, float(year), dtype=np.float64)
    month_arr = (
        None if month is None else np.full(n_steps, float(month), dtype=np.float64)
    )

    is_module = isinstance(encoder, nn.Module)
    cpwl_modules = (
        [mod for mod in encoder.modules() if isinstance(mod, _CPWL_MODULES)]
        if is_module
        else []
    )
    n_cpwl_modules = len(cpwl_modules)
    chunks: list[list[NDArray[np.bool_]]] = []
    expected_batch: list[int] = [0]
    handles: list[RemovableHandle] = []

    if n_cpwl_modules > 0:

        def _on_encoder_start(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            chunks.append([])
            first = inputs[0]
            expected_batch[0] = (
                int(first.shape[0])
                if isinstance(first, Tensor) and first.ndim >= 1
                else 0
            )

        def _on_cpwl_input(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            tensor = inputs[0]
            if (
                not isinstance(tensor, Tensor)
                or tensor.ndim < 1
                or int(tensor.shape[0]) != expected_batch[0]
            ):
                return
            bits = (tensor.detach() > 0).cpu().numpy()
            chunks[-1].append(bits.reshape(bits.shape[0], -1))

        handles.append(encoder.register_forward_pre_hook(_on_encoder_start))
        for mod in cpwl_modules:
            handles.append(mod.register_forward_pre_hook(_on_cpwl_input))

    prev_training: list[tuple[nn.Module, bool]] = []
    if is_module:
        prev_training = [(mod, mod.training) for mod in encoder.modules()]
        encoder.eval()

    path_lengths: list[float] = []
    turning_counts: list[float] = []
    relu_crossings: list[float] = []
    step_saturations: list[float] = []

    try:
        for idx in range(n_trans):
            chunks.clear()
            emb = np.asarray(
                encoder.encode(lons[idx], lats[idx], year=year_arr, month=month_arr),
                dtype=np.float64,
            )
            if not np.all(np.isfinite(emb)):
                raise ValueError('encoder produced non-finite embeddings.')
            step_norms = np.linalg.norm(np.diff(emb, axis=0), axis=1)
            path_lengths.append(float(np.sum(step_norms)))
            turning_counts.append(_transect_turning_points(emb))
            if n_cpwl_modules > 0:
                non_empty = [np.concatenate(c, axis=1) for c in chunks if c]
                if non_empty:
                    codes = np.concatenate(non_empty, axis=0)
                    flips = codes[1:] != codes[:-1]
                    relu_crossings.append(float(np.sum(flips)))
                    step_saturations.append(float(np.mean(np.any(flips, axis=1))))
    finally:
        for handle in handles:
            handle.remove()
        for mod, was_training in prev_training:
            mod.train(was_training)

    scale = arc_val / 1000.0
    relu_density: float | None = None
    relu_saturation: float | None = None
    if n_cpwl_modules > 0:
        relu_density = float(np.mean(relu_crossings)) / scale if relu_crossings else 0.0
        relu_saturation = float(np.mean(step_saturations)) if step_saturations else 0.0

    return {
        'n_cpwl_modules': n_cpwl_modules,
        'relu_transitions_per_1000km': relu_density,
        'relu_step_saturation': relu_saturation,
        'turning_points_per_1000km': float(np.mean(turning_counts)) / scale,
        'total_variation_per_1000km': float(np.mean(path_lengths)) / scale,
    }


__all__ = (
    'analyze_quantization_drift',
    'embedding_quantization_drift',
    'geodesic_spline_density',
    'linear_cka',
    'rate_resolution_metrics',
)
