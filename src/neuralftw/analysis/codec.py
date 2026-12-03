# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""INR codec efficiency, ONNX quantization drift, and geodesic spline density."""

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
from .variogram import EARTH_RADIUS_KM, sample_sphere_points

if TYPE_CHECKING:
    from ..models._base import LocationEncoder

_EPS: float = 1e-12
_ACTIVE_SPAN_EPS: float = 1e-8
_TURNING_REL_TOL: float = 1e-6
_CPWL_MODULES: tuple[type[nn.Module], ...] = (nn.ReLU, nn.LeakyReLU, nn.PReLU)


def _to_float64_2d(
    embeddings: NDArray[np.floating[Any]] | Tensor, *, name: str
) -> NDArray[np.float64]:
    """Validate and convert a 2D embedding array or tensor to float64."""
    if isinstance(embeddings, Tensor):
        arr = embeddings.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(
            f'{name} must be a 2D array with at least 2 samples and 1 feature.'
        )
    return arr


def _validate_positive_int(value: Any, *, name: str, minimum: int = 1) -> int:
    """Validate that *value* is a non-boolean integer at least *minimum*."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an int >= {minimum}, got {value!r}.')
    return value


def _measure_onnx_disk_mib(encoder: Any) -> float | None:
    """Return on-disk size in MiB for an ONNX model plus optional ``.data`` sidecar."""
    model_path = getattr(encoder, 'model_path', None)
    if not isinstance(model_path, str) or not os.path.exists(model_path):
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


def _sample_great_circle_transects(
    n_transects: int, steps_per_transect: int, arc_km: float, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample random great-circle transects of exact geodesic length *arc_km*."""
    rng = np.random.default_rng(seed)
    sin_lat = rng.uniform(-1.0, 1.0, size=n_transects)
    lat0 = np.degrees(np.arcsin(sin_lat))
    lon0 = rng.uniform(-180.0, 180.0, size=n_transects)
    bearings = rng.uniform(0.0, 2.0 * np.pi, size=n_transects)

    p1 = np.radians(lat0)[:, None]
    l1 = np.radians(lon0)[:, None]
    brg = bearings[:, None]
    ang = np.linspace(
        0.0, arc_km / EARTH_RADIUS_KM, steps_per_transect, dtype=np.float64
    )[None, :]

    sin_p2 = np.sin(p1) * np.cos(ang) + np.cos(p1) * np.sin(ang) * np.cos(brg)
    p2 = np.arcsin(np.clip(sin_p2, -1.0, 1.0))
    l2 = l1 + np.arctan2(
        np.sin(brg) * np.sin(ang) * np.cos(p1), np.cos(ang) - np.sin(p1) * np.sin(p2)
    )
    lons = ((np.degrees(l2) + 180.0) % 360.0 - 180.0).astype(np.float64)
    lats = np.degrees(p2).astype(np.float64)
    return lons, lats


def _transect_turning_points(emb: NDArray[np.float64]) -> float:
    """Count mean discrete turning points across active channels of one transect."""
    spans = np.ptp(emb, axis=0)
    active = np.flatnonzero(spans > _ACTIVE_SPAN_EPS)
    if active.size == 0:
        return 0.0
    diffs = np.diff(emb[:, active], axis=0)
    tols = _TURNING_REL_TOL * spans[active]
    total = 0
    for col in range(active.size):
        col_diff = diffs[:, col]
        nz = np.sign(col_diff[np.abs(col_diff) > tols[col]])
        total += int(np.sum(nz[1:] != nz[:-1]))
    return float(total) / float(active.size)


def linear_cka(
    x: NDArray[np.floating[Any]] | Tensor, y: NDArray[np.floating[Any]] | Tensor
) -> float:
    """Compute exact linear Centered Kernel Alignment (CKA) in float64.

    Evaluates ``||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)`` where
    ``X_c`` and ``Y_c`` are column-centered representations. Invariant to
    orthogonal transformations and isotropic scaling, and supports differing
    embedding widths across *x* and *y*.

    Args:
        x: 2D array or PyTorch tensor of shape ``(N, D_x)`` with ``N >= 2``.
        y: 2D array or PyTorch tensor of shape ``(N, D_y)`` with ``N >= 2``.

    Returns:
        Linear CKA similarity in ``[0, 1]`` as a Python float, or ``nan`` if
        either representation is constant (zero variance).

    Raises:
        ValueError: If *x* or *y* is not a valid 2D matrix or their sample counts
            differ.
    """
    x_arr = _to_float64_2d(x, name='x')
    y_arr = _to_float64_2d(y, name='y')
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f'x and y must have the same number of samples, '
            f'got {x_arr.shape[0]} and {y_arr.shape[0]}.'
        )

    # Shift by first row before column centering so constant arrays cancel exactly.
    dx = x_arr - x_arr[:1]
    dy = y_arr - y_arr[:1]
    xc = dx - dx.mean(axis=0, keepdims=True)
    yc = dy - dy.mean(axis=0, keepdims=True)
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if not (nx > 0.0 and ny > 0.0):
        return float('nan')

    xn = xc / nx
    yn = yc / ny
    cross = yn.T @ xn
    hsic_xy = float(np.sum(cross * cross))
    norm_xx = float(
        np.linalg.norm(xn.T @ xn if xn.shape[0] >= xn.shape[1] else xn @ xn.T)
    )
    norm_yy = float(
        np.linalg.norm(yn.T @ yn if yn.shape[0] >= yn.shape[1] else yn @ yn.T)
    )
    return float(np.clip(hsic_xy / (norm_xx * norm_yy), 0.0, 1.0))


def embedding_quantization_drift(
    ref_embeddings: NDArray[np.floating[Any]] | Tensor,
    quant_embeddings: NDArray[np.floating[Any]] | Tensor,
    *,
    k: int = 10,
) -> dict[str, float]:
    """Measure representational drift between reference and quantized embeddings.

    Computes per-sample cosine alignment, tail cosine degradation (5th percentile),
    mean relative L2 distortion, global linear CKA similarity, and local top-*k*
    Euclidean neighborhood preservation.

    Args:
        ref_embeddings: Reference embedding matrix of shape ``(N, D)``.
        quant_embeddings: Quantized or compressed embedding matrix of shape
            ``(N, D)`` matching *ref_embeddings*.
        k: Number of Euclidean nearest neighbors used for ``knn_overlap_at_k``
            (must satisfy ``1 <= k < N``).

    Returns:
        Dictionary containing ``'cosine_mean'``, ``'cosine_p05'``,
        ``'relative_l2_error'``, ``'linear_cka'``, and ``'knn_overlap_at_k'``.

    Raises:
        ValueError: If inputs are malformed, shapes differ, or *k* is out of range.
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
    cosines = np.where(denom > 0.0, np.clip(dots / safe_denom, -1.0, 1.0), 0.0)

    diff_norms = np.linalg.norm(quant - ref, axis=1)
    rel_l2 = float(np.mean(diff_norms) / max(float(np.mean(r_norms)), _EPS))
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
    device: str | torch.device = 'cpu',
    num_threads: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Evaluate ONNX quantization drift and compression ratio across precisions.

    Loads the reference ONNX precision via :func:`~neuralftw.models.get_model`,
    encodes *n_points* uniform-area spherical coordinates, and measures disk
    compression and embedding fidelity for each target precision.

    Args:
        model_name: Registered ONNX preset identifier in
            :data:`~neuralftw.models.onnx.ONNX_PRESET_PRECISIONS`.
        precisions: Optional sequence of target ONNX precisions to compare against
            *ref_precision*. Defaults to all available precisions for *model_name*
            other than *ref_precision*.
        ref_precision: Optional reference ONNX precision. Defaults to ``'fp32'``
            when available for *model_name*, otherwise the first available
            precision.
        n_points: Number of uniform-area coordinates sampled on the sphere.
        k: Number of nearest neighbors used for ``knn_overlap_at_k``.
        device: Execution device passed to :func:`~neuralftw.models.get_model`.
        num_threads: Optional ONNX Runtime intra-op CPU thread limit.
        seed: Random seed for reproducible coordinate sampling.

    Returns:
        List of dictionaries (one per target precision) containing ``'model_name'``,
        ``'ref_precision'``, ``'precision'``, ``'ref_disk_mib'``, ``'disk_mib'``,
        ``'compression_ratio'``, and all drift metrics from
        :func:`embedding_quantization_drift`.

    Raises:
        ValueError: If *model_name*, *precisions*, *ref_precision*, *n_points*, or
            *k* is invalid.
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

    lon, lat = sample_sphere_points(n_pts, seed=seed)
    ref_encoder = get_model(
        model_name,
        backend='onnx',
        precision=resolved_ref,
        device=device,
        num_threads=num_threads,
    )
    ref_disk_mib = _measure_onnx_disk_mib(ref_encoder)
    ref_embeddings = ref_encoder.encode(lon, lat)
    del ref_encoder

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
                num_threads=num_threads,
            )
            disk_mib = _measure_onnx_disk_mib(quant_encoder)
            quant_embeddings = quant_encoder.encode(lon, lat)
            del quant_encoder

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
    half_sill_km: float | None = None,
    downstream_score: float | None = None,
) -> dict[str, float | None]:
    """Compute rate-resolution and rate-distortion efficiency metrics for an INR.

    Converts checkpoint storage size into total bits and normalizes it against
    spherical harmonic degrees of freedom ``(l_95 + 1)^2``, spherical resolved
    disk cells ``4 * pi * R^2 / (pi * half_sill_km^2)``, and downstream benchmark
    accuracy.

    Args:
        disk_mib: On-disk model size in mebibytes (must be finite and positive).
        l_95: Optional effective 95%-energy spherical harmonic bandwidth degree.
        half_sill_km: Optional implicit spatial half-sill distance in kilometres.
        downstream_score: Optional downstream benchmark score (e.g. R2 or accuracy).

    Returns:
        Dictionary containing ``'disk_mib'``, ``'total_bits'``,
        ``'bits_per_harmonic_dof'``, ``'bits_per_resolved_cell'``, and
        ``'score_per_mib'``.

    Raises:
        ValueError: If *disk_mib* is not finite and strictly positive.
    """
    if not np.isfinite(disk_mib) or disk_mib <= 0.0:
        raise ValueError(f'disk_mib must be finite and positive, got {disk_mib}.')

    disk_mib_f = float(disk_mib)
    total_bits = disk_mib_f * 1024.0 * 1024.0 * 8.0

    bits_per_harmonic_dof: float | None = None
    if l_95 is not None and np.isfinite(l_95) and l_95 > 0:
        bits_per_harmonic_dof = total_bits / ((float(l_95) + 1.0) ** 2)

    bits_per_resolved_cell: float | None = None
    if half_sill_km is not None and np.isfinite(half_sill_km) and half_sill_km > 0.0:
        earth_area_km2 = 4.0 * np.pi * EARTH_RADIUS_KM * EARTH_RADIUS_KM
        cell_area_km2 = np.pi * float(half_sill_km) * float(half_sill_km)
        bits_per_resolved_cell = total_bits / (earth_area_km2 / cell_area_km2)

    score_per_mib: float | None = (
        float(downstream_score) / disk_mib_f if downstream_score is not None else None
    )

    return {
        'disk_mib': disk_mib_f,
        'total_bits': total_bits,
        'bits_per_harmonic_dof': bits_per_harmonic_dof,
        'bits_per_resolved_cell': bits_per_resolved_cell,
        'score_per_mib': score_per_mib,
    }


def geodesic_spline_density(
    encoder: 'LocationEncoder',
    *,
    n_transects: int = 8,
    steps_per_transect: int = 256,
    arc_km: float = 2000.0,
    year: float | None = None,
    month: float | None = None,
    seed: int = 0,
) -> dict[str, float | None]:
    """Measure 1D spline-region density and path variation along geodesic transects.

    Samples *n_transects* uniform random great-circle arcs of length *arc_km* on
    the sphere. For PyTorch encoders containing continuous piecewise-linear
    activations (``nn.ReLU``, ``nn.LeakyReLU``, ``nn.PReLU``), registers forward
    pre-hooks to record binary pre-activation sign codes ``x > 0`` and counts
    adjacent sign-pattern transitions (SplineCam 1D slice density). For all
    encoders (including SIREN, GELU, hash-grid, and ONNX models), computes
    black-box discrete output turning-point density across active channels and
    total embedding path variation per 1,000 km.

    Args:
        encoder: Instantiated :class:`~neuralftw.models.LocationEncoder`.
        n_transects: Number of random great-circle transects to evaluate.
        steps_per_transect: Number of evenly spaced samples along each transect
            (must be at least 3).
        arc_km: Geodesic arc length of each transect in kilometres (must be
            finite and positive).
        year: Optional constant observation year broadcast across all transect
            points.
        month: Optional constant calendar month broadcast across all transect
            points.
        seed: Random seed for reproducible transect sampling.

    Returns:
        Dictionary containing ``'n_cpwl_modules'``,
        ``'relu_transitions_per_1000km'`` (``None`` when ``n_cpwl_modules == 0``),
        ``'turning_points_per_1000km'``, and ``'total_variation_per_1000km'``.

    Raises:
        ValueError: If *n_transects*, *steps_per_transect*, or *arc_km* is invalid.
    """
    n_trans = _validate_positive_int(n_transects, name='n_transects', minimum=1)
    n_steps = _validate_positive_int(
        steps_per_transect, name='steps_per_transect', minimum=3
    )
    if not np.isfinite(arc_km) or arc_km <= 0.0:
        raise ValueError(f'arc_km must be finite and positive, got {arc_km}.')

    lons, lats = _sample_great_circle_transects(n_trans, n_steps, float(arc_km), seed)
    year_arr = None if year is None else np.full(n_steps, float(year), dtype=np.float64)
    month_arr = (
        None if month is None else np.full(n_steps, float(month), dtype=np.float64)
    )

    cpwl_modules = [mod for mod in encoder.modules() if isinstance(mod, _CPWL_MODULES)]
    n_cpwl_modules = len(cpwl_modules)
    chunks: list[list[NDArray[np.bool_]]] = []
    handles: list[RemovableHandle] = []

    if n_cpwl_modules > 0:

        def _on_encoder_start(_module: nn.Module, _inputs: tuple[Any, ...]) -> None:
            chunks.append([])

        def _on_cpwl_input(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            tensor = inputs[0]
            bits = (tensor.detach() > 0).cpu().numpy()
            chunks[-1].append(bits.reshape(bits.shape[0], -1))

        handles.append(encoder.register_forward_pre_hook(_on_encoder_start))
        for mod in cpwl_modules:
            handles.append(mod.register_forward_pre_hook(_on_cpwl_input))

    path_lengths: list[float] = []
    turning_counts: list[float] = []
    relu_transitions: list[float] = []

    try:
        for idx in range(n_trans):
            chunks.clear()
            emb = np.asarray(
                encoder.encode(lons[idx], lats[idx], year=year_arr, month=month_arr),
                dtype=np.float64,
            )
            step_norms = np.linalg.norm(np.diff(emb, axis=0), axis=1)
            path_lengths.append(float(np.sum(step_norms)))
            turning_counts.append(_transect_turning_points(emb))
            if n_cpwl_modules > 0:
                non_empty = [np.concatenate(c, axis=1) for c in chunks if c]
                if non_empty:
                    codes = np.concatenate(non_empty, axis=0)
                    transitions = np.any(codes[1:] != codes[:-1], axis=1)
                    relu_transitions.append(float(np.sum(transitions)))
    finally:
        for handle in handles:
            handle.remove()

    scale = float(arc_km) / 1000.0
    relu_density: float | None = None
    if n_cpwl_modules > 0:
        relu_density = (
            float(np.mean(relu_transitions)) / scale if relu_transitions else 0.0
        )

    return {
        'n_cpwl_modules': n_cpwl_modules,
        'relu_transitions_per_1000km': relu_density,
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
