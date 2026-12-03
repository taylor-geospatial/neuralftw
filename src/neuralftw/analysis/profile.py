# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Throughput, FLOPs/MACs, and memory profiling for location encoders."""

import argparse
import contextlib
import csv
import dataclasses
import gc
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

import numpy as np
import torch
from filelock import FileLock
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.flop_counter import FlopCounterMode

from .._types import Path
from .._utils import resolve_device
from ..models._base import LocationEncoder
from ..models.onnx import ONNX_PRESET_PRECISIONS, ONNX_PRESET_SPECS, ONNXLocationEncoder
from ..models.registry import (
    _CUSTOM_FACTORIES,
    build_model,
    get_model,
    get_model_preset,
    list_models,
    resolve_model_preset,
)
from ..viz import make_coord_grid, make_land_mask

#: Supported PyTorch FP32 execution backends.
TORCH_BACKENDS: tuple[str, ...] = ('torch-eager', 'torch-compile')

#: Supported ONNX Runtime execution backends.
ONNX_BACKENDS: tuple[str, ...] = ('onnx-fp32', 'onnx-fp16', 'onnx-int8', 'onnx-int4')

#: All supported profiling backends.
SUPPORTED_BACKENDS: tuple[str, ...] = (*TORCH_BACKENDS, *ONNX_BACKENDS)

#: Supported PyTorch float32 matmul precision modes.
MATMUL_PRECISIONS: tuple[str, ...] = ('highest', 'high', 'medium')

#: Supported ``torch.compile`` optimization modes.
COMPILE_MODES: tuple[str, ...] = (
    'default',
    'reduce-overhead',
    'max-autotune',
    'max-autotune-no-cudagraphs',
)

#: Default forward batch sizes swept when profiling.
DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 8192, 65536)

#: Default upper cap for GPU max-batch-size probing (8,388,608 coords).
DEFAULT_MAX_BATCH_CAP: int = 1 << 23

#: Max host RAM budget (2 GiB) when probing ONNX Runtime outputs returned to CPU.
_ONNX_HOST_RAM_MAX_BYTES: int = 2 * 1024 * 1024 * 1024
_MEMINFO_PATH = '/proc/meminfo'

#: Cloud Zarr streaming product target prefix excluded from compute sweeps.
_PRODUCT_TARGET_PREFIX = 'neuralftw.models.products.'
_CPUINFO_PATH = '/proc/cpuinfo'

#: Ordered CSV schema written by :func:`profile_models`.
PROFILE_CSV_COLUMNS: tuple[str, ...] = (
    'model_name',
    'model_target',
    'backend',
    'mode',
    'batch_size',
    'n_coords',
    'device',
    'hardware',
    'matmul_precision',
    'compile_mode',
    'num_threads',
    'embed_dim',
    'params',
    'params_m',
    'param_bytes_mib',
    'disk_mib',
    'flops_per_coord',
    'mflops_per_coord',
    'mmacs_per_coord',
    'gflops_total',
    'gmacs_total',
    'compile_time_s',
    'warmup_iters',
    'timed_iters',
    'latency_p50_ms',
    'latency_p95_ms',
    'latency_mean_ms',
    'latency_std_ms',
    'throughput_coords_per_s',
    'achieved_gflops_per_s',
    'achieved_gmacs_per_s',
    'static_vram_mib',
    'peak_vram_mib',
    'activation_vram_mib',
    'peak_vram_reserved_mib',
    'peak_rss_mib',
    'max_batch_size',
    'max_batch_hit_cap',
    'torch_version',
    'ort_version',
    'ort_providers',
    'status',
    'error',
)

#: Key columns used by ``--resume`` to skip already-recorded benchmark rows.
PROFILE_RESUME_KEY_COLS: tuple[str, ...] = (
    'model_name',
    'backend',
    'mode',
    'batch_size',
    'n_coords',
    'device',
    'hardware',
    'matmul_precision',
    'compile_mode',
    'num_threads',
)


class _FlopMetrics(TypedDict):
    flops_per_coord: float | None
    mflops_per_coord: float | None
    mmacs_per_coord: float | None
    gflops_total: float | None
    gmacs_total: float | None


class _CommonMeta(TypedDict):
    model_name: str
    model_target: str
    backend: str
    device: str
    hardware: str
    matmul_precision: str
    compile_mode: str
    num_threads: int | None
    embed_dim: int | None
    params: int | None
    params_m: float | None
    param_bytes_mib: float | None
    disk_mib: float | None
    static_vram_mib: float | None
    torch_version: str
    ort_version: str
    ort_providers: str


def _opt_int(val: Any) -> int | None:
    return None if val is None else int(val)


def _opt_float(val: Any) -> float | None:
    return None if val is None else float(val)


def _opt_bool(val: Any) -> bool | None:
    return None if val is None else bool(val)


@dataclasses.dataclass(frozen=True)
class ProfileResult:
    """Single profiling benchmark measurement row."""

    model_name: str
    model_target: str
    backend: str
    mode: str
    batch_size: int
    n_coords: int
    device: str
    hardware: str
    matmul_precision: str = ''
    compile_mode: str = ''
    num_threads: int | None = None
    embed_dim: int | None = None
    params: int | None = None
    params_m: float | None = None
    param_bytes_mib: float | None = None
    disk_mib: float | None = None
    flops_per_coord: float | None = None
    mflops_per_coord: float | None = None
    mmacs_per_coord: float | None = None
    gflops_total: float | None = None
    gmacs_total: float | None = None
    compile_time_s: float | None = None
    warmup_iters: int = 0
    timed_iters: int = 0
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_mean_ms: float | None = None
    latency_std_ms: float | None = None
    throughput_coords_per_s: float | None = None
    achieved_gflops_per_s: float | None = None
    achieved_gmacs_per_s: float | None = None
    static_vram_mib: float | None = None
    peak_vram_mib: float | None = None
    activation_vram_mib: float | None = None
    peak_vram_reserved_mib: float | None = None
    peak_rss_mib: float | None = None
    max_batch_size: int | None = None
    max_batch_hit_cap: bool | None = None
    torch_version: str = ''
    ort_version: str = ''
    ort_providers: str = ''
    status: str = 'ok'
    error: str = ''

    def to_row(self) -> dict[str, Any]:
        """Return a flat dictionary matching :data:`PROFILE_CSV_COLUMNS`."""
        data = dataclasses.asdict(self)
        return {col: data[col] for col in PROFILE_CSV_COLUMNS}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> 'ProfileResult':
        """Reconstruct a :class:`ProfileResult` from a JSON/dict mapping."""
        return cls(
            model_name=str(row.get('model_name', '')),
            model_target=str(row.get('model_target', '')),
            backend=str(row.get('backend', '')),
            mode=str(row.get('mode', '')),
            batch_size=int(row.get('batch_size', 0)),
            n_coords=int(row.get('n_coords', 0)),
            device=str(row.get('device', '')),
            hardware=str(row.get('hardware', '')),
            matmul_precision=str(row.get('matmul_precision', '')),
            compile_mode=str(row.get('compile_mode', '')),
            num_threads=_opt_int(row.get('num_threads')),
            embed_dim=_opt_int(row.get('embed_dim')),
            params=_opt_int(row.get('params')),
            params_m=_opt_float(row.get('params_m')),
            param_bytes_mib=_opt_float(row.get('param_bytes_mib')),
            disk_mib=_opt_float(row.get('disk_mib')),
            flops_per_coord=_opt_float(row.get('flops_per_coord')),
            mflops_per_coord=_opt_float(row.get('mflops_per_coord')),
            mmacs_per_coord=_opt_float(row.get('mmacs_per_coord')),
            gflops_total=_opt_float(row.get('gflops_total')),
            gmacs_total=_opt_float(row.get('gmacs_total')),
            compile_time_s=_opt_float(row.get('compile_time_s')),
            warmup_iters=int(row.get('warmup_iters', 0)),
            timed_iters=int(row.get('timed_iters', 0)),
            latency_p50_ms=_opt_float(row.get('latency_p50_ms')),
            latency_p95_ms=_opt_float(row.get('latency_p95_ms')),
            latency_mean_ms=_opt_float(row.get('latency_mean_ms')),
            latency_std_ms=_opt_float(row.get('latency_std_ms')),
            throughput_coords_per_s=_opt_float(row.get('throughput_coords_per_s')),
            achieved_gflops_per_s=_opt_float(row.get('achieved_gflops_per_s')),
            achieved_gmacs_per_s=_opt_float(row.get('achieved_gmacs_per_s')),
            static_vram_mib=_opt_float(row.get('static_vram_mib')),
            peak_vram_mib=_opt_float(row.get('peak_vram_mib')),
            activation_vram_mib=_opt_float(row.get('activation_vram_mib')),
            peak_vram_reserved_mib=_opt_float(row.get('peak_vram_reserved_mib')),
            peak_rss_mib=_opt_float(row.get('peak_rss_mib')),
            max_batch_size=_opt_int(row.get('max_batch_size')),
            max_batch_hit_cap=_opt_bool(row.get('max_batch_hit_cap')),
            torch_version=str(row.get('torch_version', '')),
            ort_version=str(row.get('ort_version', '')),
            ort_providers=str(row.get('ort_providers', '')),
            status=str(row.get('status', 'ok')),
            error=str(row.get('error', '')),
        )


def resolve_backends(backends: Sequence[str] | str) -> tuple[str, ...]:
    """Expand backend shorthands (``'all'``, ``'torch'``, ``'onnx'``) and validate.

    Args:
        backends: Single backend string or sequence of backend names / shorthands.

    Returns:
        Deduplicated tuple of canonical backend identifiers in requested order.

    Raises:
        ValueError: If *backends* is empty or contains an unsupported identifier.
    """
    raw_items: list[str] = [backends] if isinstance(backends, str) else list(backends)
    if not raw_items:
        raise ValueError('At least one backend must be specified.')

    expanded: list[str] = []
    seen: set[str] = set()
    shorthands: dict[str, tuple[str, ...]] = {
        'all': SUPPORTED_BACKENDS,
        'torch': TORCH_BACKENDS,
        'onnx': ONNX_BACKENDS,
    }
    valid_set = set(SUPPORTED_BACKENDS)
    for item in raw_items:
        key = item.strip().lower()
        targets = shorthands.get(key)
        if targets is not None:
            for backend in targets:
                if backend not in seen:
                    seen.add(backend)
                    expanded.append(backend)
        elif key in valid_set:
            if key not in seen:
                seen.add(key)
                expanded.append(key)
        else:
            allowed = ', '.join((*SUPPORTED_BACKENDS, 'all', 'torch', 'onnx'))
            raise ValueError(
                f'Unsupported backend {item!r}. Expected one of: {allowed}.'
            )
    return tuple(expanded)


def is_streaming_product_preset(name: str) -> bool:
    """Return True if *name* resolves to a cloud Zarr streaming product preset."""
    preset = get_model_preset(name)
    return preset.target.startswith(_PRODUCT_TARGET_PREFIX)


def resolve_profile_models(
    models: Sequence[str] | str | None = None, *, custom_target: str | None = None
) -> tuple[str, ...]:
    """Resolve model selection, expanding ``'all'`` to non-product presets.

    Args:
        models: Preset name(s), ``'all'``, or ``None`` (defaults to ``'all'`` when
            *custom_target* is omitted).
        custom_target: Optional dotted Python target for an unregistered model.

    Returns:
        Deduplicated tuple of model names in requested order.

    Raises:
        ValueError: If a streaming Zarr product is explicitly requested or if
            *models* is invalid.
    """
    if custom_target is not None:
        if models is None:
            return (custom_target.rsplit('.', 1)[-1],)
        items = [models] if isinstance(models, str) else list(models)
        if len(items) != 1 or not items[0].strip():
            raise ValueError(
                'When target is provided, supply at most one model display name.'
            )
        return (items[0].strip(),)

    if models is None:
        raw_items = ['all']
    elif isinstance(models, str):
        raw_items = [models]
    else:
        raw_items = list(models)

    if not raw_items:
        raise ValueError('At least one model must be specified.')

    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        name = item.strip()
        if name == 'all':
            for preset_name in list_models():
                if not is_streaming_product_preset(preset_name) and (
                    preset_name not in seen
                ):
                    seen.add(preset_name)
                    resolved.append(preset_name)
        else:
            preset = get_model_preset(name)
            if preset.target.startswith(_PRODUCT_TARGET_PREFIX):
                raise ValueError(
                    f'Preset {name!r} is a cloud Zarr streaming product and cannot be '
                    'benchmarked with local compute profiling.'
                )
            if name not in seen:
                seen.add(name)
                resolved.append(name)
    return tuple(resolved)


def is_backend_supported(
    model_name: str, backend: str, *, custom_target: str | None = None
) -> bool:
    """Return True if *backend* can run for *model_name*.

    Args:
        model_name: Registered preset name or custom model display name.
        backend: Canonical backend name from :data:`SUPPORTED_BACKENDS`.
        custom_target: Optional dotted target for an unregistered custom encoder.

    Returns:
        True when the model and backend combination is supported.
    """
    if backend in TORCH_BACKENDS:
        return True
    if backend in ONNX_BACKENDS:
        if custom_target is not None:
            return False
        precision = backend.removeprefix('onnx-')
        return (
            model_name in ONNX_PRESET_SPECS
            and precision in ONNX_PRESET_PRECISIONS[model_name]
        )
    return False


def _darwin_cpu_brand() -> str | None:
    """Return macOS CPU brand string via ``sysctl``, or ``None`` if unavailable."""
    try:
        proc = subprocess.run(
            ['sysctl', '-n', 'machdep.cpu.brand_string'],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    brand = proc.stdout.strip()
    return brand if proc.returncode == 0 and brand else None


def detect_hardware_name(device: torch.device) -> str:
    """Return a concise human-readable hardware name for *device*."""
    if device.type == 'cuda':
        return str(torch.cuda.get_device_name(device))
    if device.type == 'mps':
        brand = _darwin_cpu_brand() if sys.platform == 'darwin' else None
        return f'{brand} (MPS)' if brand else f'Apple MPS ({platform.machine()})'
    if sys.platform == 'darwin':
        brand = _darwin_cpu_brand()
        if brand:
            return brand
    if sys.platform.startswith('linux') and os.path.isfile(_CPUINFO_PATH):
        try:
            with open(_CPUINFO_PATH, encoding='utf-8') as f:
                for line in f:
                    if line.lower().startswith('model name'):
                        _, val = line.split(':', 1)
                        cleaned = val.strip()
                        if cleaned:
                            return cleaned
        except OSError:
            pass
    proc = platform.processor().strip()
    return proc if proc else (platform.machine() or 'cpu')


def _peak_rss_mib() -> float:
    """Return the current process peak resident set size in MiB."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == 'darwin':
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _count_parameters(module: nn.Module) -> int:
    """Return total number of scalar parameters in *module*."""
    return sum(p.numel() for p in module.parameters())


def _measure_param_bytes_mib(module: nn.Module) -> float:
    """Return deduplicated parameter + buffer tensor storage in MiB."""
    seen_ptrs: set[int] = set()
    total_bytes = 0
    for tensor in (*module.parameters(), *module.buffers()):
        ptr = tensor.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_bytes += tensor.numel() * tensor.element_size()
    return float(total_bytes) / (1024.0 * 1024.0)


def _measure_onnx_disk_mib(encoder: ONNXLocationEncoder) -> float | None:
    """Return on-disk size in MiB for an ONNX model plus any ``.data`` sidecar."""
    model_path = encoder.model_path
    if not os.path.exists(model_path):
        return None
    total_bytes = os.path.getsize(model_path)
    sidecar = f'{model_path}.data'
    if os.path.exists(sidecar):
        total_bytes += os.path.getsize(sidecar)
    return float(total_bytes) / (1024.0 * 1024.0)


def measure_flops_per_coord(
    encoder: LocationEncoder, *, sample_batch_size: int = 16, seed: int = 0
) -> float:
    """Measure per-coordinate GEMM/Conv/SDPA FLOPs via PyTorch ``FlopCounterMode``.

    Note that PyTorch's native ``FlopCounterMode`` counts matrix multiplications,
    convolutions, and scaled dot-product attention. Trigonometric activations,
    hash-table gathers, and analytical recurrences (such as spherical harmonics)
    are not counted and therefore contribute ``0`` FLOPs.

    Args:
        encoder: Instantiated PyTorch :class:`LocationEncoder` (uncompiled).
        sample_batch_size: Number of synthetic coordinates used during tracing.
        seed: Deterministic seed for synthetic WGS84 coordinates.

    Returns:
        Floating-point operations per single coordinate.

    Raises:
        ValueError: If *sample_batch_size* is not positive.
    """
    if isinstance(sample_batch_size, bool) or sample_batch_size <= 0:
        raise ValueError(
            f'sample_batch_size must be a positive int, got {sample_batch_size!r}.'
        )
    rng = np.random.default_rng(seed)
    coords_np = np.empty((sample_batch_size, 2), dtype=np.float32)
    coords_np[:, 0] = rng.uniform(-180.0, 180.0, size=sample_batch_size)
    coords_np[:, 1] = rng.uniform(-89.9, 89.9, size=sample_batch_size)
    coords = torch.as_tensor(coords_np, dtype=torch.float32, device=encoder.device)
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        _ = encoder(coords)
    return float(counter.get_total_flops()) / float(sample_batch_size)


def _sync_device(device: torch.device) -> None:
    """Synchronize asynchronous device execution when applicable."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def _mark_cudagraph_step() -> None:
    """Notify PyTorch CUDAGraph trees of a fresh step boundary when available."""
    compiler = getattr(torch, 'compiler', None)
    mark_fn = getattr(compiler, 'cudagraph_mark_step_begin', None)
    if callable(mark_fn):
        mark_fn()


def _sample_coords(
    n: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate deterministic random WGS84 ``(lon, lat)`` arrays of length *n*."""
    rng = np.random.default_rng(seed)
    lon = rng.uniform(-180.0, 180.0, size=n)
    lat = rng.uniform(-89.9, 89.9, size=n)
    return lon, lat


def _build_grid_coords(
    step_deg: float, *, land_only: bool = False
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate flattened global grid coordinates with optional land filtering."""
    lon_2d, lat_2d = make_coord_grid(step_deg=step_deg)
    lon = lon_2d.ravel()
    lat = lat_2d.ravel()
    if land_only:
        mask = make_land_mask(lon, lat)
        lon = lon[mask]
        lat = lat[mask]
    return lon, lat


def _summarize_timings(
    times_ms: Sequence[float], n_coords: int, flops_per_coord: float | None
) -> dict[str, float | None]:
    """Compute latency percentiles, throughput, and achieved GFLOP/s."""
    arr = np.asarray(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50.0))
    p95 = float(np.percentile(arr, 95.0))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    throughput: float | None = float(n_coords) / (p50 / 1000.0) if p50 > 0.0 else None

    achieved_gflops: float | None = None
    achieved_gmacs: float | None = None
    if flops_per_coord is not None and flops_per_coord > 0.0 and p50 > 0.0:
        achieved_gflops = (flops_per_coord * float(n_coords)) / (p50 * 1e6)
        achieved_gmacs = achieved_gflops / 2.0

    return {
        'latency_p50_ms': p50,
        'latency_p95_ms': p95,
        'latency_mean_ms': mean,
        'latency_std_ms': std,
        'throughput_coords_per_s': throughput,
        'achieved_gflops_per_s': achieved_gflops,
        'achieved_gmacs_per_s': achieved_gmacs,
    }


def _classify_error(err: BaseException) -> tuple[str, str]:
    """Classify an exception into ``('oom' | 'error', concise_message)``."""
    msg = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
    msg = msg[:240]
    if isinstance(err, torch.cuda.OutOfMemoryError) or 'out of memory' in msg.lower():
        return 'oom', msg
    return 'error', f'{type(err).__name__}: {msg}'


def _flop_fields(flops_per_coord: float | None, n_coords: int) -> _FlopMetrics:
    """Expand per-coordinate FLOPs into MFLOPs, MMACs, and total GFLOPs/GMACs."""
    if flops_per_coord is None:
        return {
            'flops_per_coord': None,
            'mflops_per_coord': None,
            'mmacs_per_coord': None,
            'gflops_total': None,
            'gmacs_total': None,
        }
    mflops = flops_per_coord / 1e6
    gflops_total = (flops_per_coord * float(n_coords)) / 1e9
    return {
        'flops_per_coord': flops_per_coord,
        'mflops_per_coord': mflops,
        'mmacs_per_coord': mflops / 2.0,
        'gflops_total': gflops_total,
        'gmacs_total': gflops_total / 2.0,
    }


def _torch_cuda_vram(
    device: torch.device, static_vram_mib: float | None
) -> tuple[float, float | None, float]:
    """Read peak allocated, activation delta, and peak reserved CUDA MiB."""
    peak = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    reserved = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    act = max(0.0, peak - static_vram_mib) if static_vram_mib is not None else None
    return peak, act, reserved


def _onnx_cuda_vram(
    cuda_free_before: int | None, min_free: int | None, static_vram_mib: float | None
) -> tuple[float | None, float | None]:
    """Estimate peak and activation CUDA MiB from ``mem_get_info`` free deltas."""
    if cuda_free_before is None or min_free is None:
        return None, None
    used = max(0.0, float(cuda_free_before - min_free) / (1024.0 * 1024.0))
    peak = max(static_vram_mib, used) if static_vram_mib is not None else used
    act = max(0.0, peak - static_vram_mib) if static_vram_mib is not None else None
    return peak, act


def _time_torch_forward(
    encoder: LocationEncoder,
    coords: Tensor,
    *,
    warmup: int,
    iters: int,
    compiled: bool,
    static_vram_mib: float | None,
) -> tuple[list[float], float | None, float | None, float | None, float | None]:
    """Benchmark pure PyTorch ``forward(coords)`` latency and CUDA memory."""
    device = encoder.device
    compile_time_s: float | None = None

    with torch.inference_mode():
        if compiled and warmup > 0:
            _sync_device(device)
            t0 = time.perf_counter()
            _mark_cudagraph_step()
            _ = encoder(coords)
            _sync_device(device)
            compile_time_s = time.perf_counter() - t0
            rem_warmup = warmup - 1
        else:
            rem_warmup = warmup

        for _ in range(rem_warmup):
            if compiled:
                _mark_cudagraph_step()
            _ = encoder(coords)
        _sync_device(device)

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        times_ms: list[float] = []
        if device.type == 'cuda':
            for _ in range(iters):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                if compiled:
                    _mark_cudagraph_step()
                start_ev.record()
                _ = encoder(coords)
                end_ev.record()
                torch.cuda.synchronize(device)
                times_ms.append(float(start_ev.elapsed_time(end_ev)))
            peak_vram_mib, act_vram_mib, peak_reserved_mib = _torch_cuda_vram(
                device, static_vram_mib
            )
            return (
                times_ms,
                compile_time_s,
                peak_vram_mib,
                act_vram_mib,
                peak_reserved_mib,
            )

        for _ in range(iters):
            _sync_device(device)
            t0 = time.perf_counter()
            if compiled:
                _mark_cudagraph_step()
            _ = encoder(coords)
            _sync_device(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return times_ms, compile_time_s, None, None, None


def _time_onnx_forward(
    encoder: ONNXLocationEncoder,
    lon: NDArray[np.float64],
    lat: NDArray[np.float64],
    *,
    warmup: int,
    iters: int,
    cuda_free_before: int | None,
    static_vram_mib: float | None,
) -> tuple[list[float], float | None, float | None, float | None]:
    """Benchmark single-batch ONNX Runtime inference via ``_encode``."""
    device = encoder.device
    for _ in range(warmup):
        _ = encoder._encode(lon, lat)
    _sync_device(device)

    min_free = cuda_free_before
    if device.type == 'cuda' and cuda_free_before is not None:
        cur_free, _ = torch.cuda.mem_get_info(device)
        min_free = min(cuda_free_before, int(cur_free))

    times_ms: list[float] = []
    for _ in range(iters):
        _sync_device(device)
        t0 = time.perf_counter()
        _ = encoder._encode(lon, lat)
        _sync_device(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if device.type == 'cuda' and min_free is not None:
            cur_free, _ = torch.cuda.mem_get_info(device)
            min_free = min(min_free, int(cur_free))

    if device.type == 'cuda':
        peak_vram_mib, act_vram_mib = _onnx_cuda_vram(
            cuda_free_before, min_free, static_vram_mib
        )
        return times_ms, peak_vram_mib, act_vram_mib, None
    return times_ms, None, None, None


def _time_grid_encode(
    encoder: LocationEncoder,
    lon: NDArray[np.float64],
    lat: NDArray[np.float64],
    *,
    grid_batch_size: int,
    warmup: int,
    iters: int,
    is_onnx: bool,
    compiled: bool,
    cuda_free_before: int | None,
    static_vram_mib: float | None,
) -> tuple[list[float], float | None, float | None, float | None, float | None]:
    """Benchmark end-to-end ``encoder.encode(lon, lat)`` over a coordinate grid."""
    device = encoder.device
    prev_batch_size = encoder.batch_size
    encoder.batch_size = grid_batch_size
    compile_time_s: float | None = None

    try:
        if compiled and warmup > 0:
            _sync_device(device)
            t0 = time.perf_counter()
            _ = encoder.encode(lon, lat)
            _sync_device(device)
            compile_time_s = time.perf_counter() - t0
            rem_warmup = warmup - 1
        else:
            rem_warmup = warmup

        for _ in range(rem_warmup):
            _ = encoder.encode(lon, lat)
        _sync_device(device)

        min_free = cuda_free_before
        if device.type == 'cuda':
            if not is_onnx:
                torch.cuda.reset_peak_memory_stats(device)
            elif cuda_free_before is not None:
                cur_free, _ = torch.cuda.mem_get_info(device)
                min_free = min(cuda_free_before, int(cur_free))

        times_ms: list[float] = []
        for _ in range(iters):
            _sync_device(device)
            t0 = time.perf_counter()
            _ = encoder.encode(lon, lat)
            _sync_device(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if device.type == 'cuda' and is_onnx and min_free is not None:
                cur_free, _ = torch.cuda.mem_get_info(device)
                min_free = min(min_free, int(cur_free))

        if device.type == 'cuda' and not is_onnx:
            peak_vram_mib, act_vram_mib, peak_reserved_mib = _torch_cuda_vram(
                device, static_vram_mib
            )
            return (
                times_ms,
                compile_time_s,
                peak_vram_mib,
                act_vram_mib,
                peak_reserved_mib,
            )
        if device.type == 'cuda' and is_onnx:
            peak_vram_mib, act_vram_mib = _onnx_cuda_vram(
                cuda_free_before, min_free, static_vram_mib
            )
            return times_ms, compile_time_s, peak_vram_mib, act_vram_mib, None
    finally:
        encoder.batch_size = prev_batch_size

    return times_ms, compile_time_s, None, None, None


def _load_encoder_for_profile(
    model_name: str,
    backend: str,
    *,
    device: torch.device,
    grid_batch_size: int,
    num_threads: int | None = None,
    custom_target: str | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> tuple[LocationEncoder, str]:
    """Instantiate a PyTorch or ONNX encoder for profiling."""
    if backend in TORCH_BACKENDS:
        preset = resolve_model_preset(
            model_name, target=custom_target, kwargs=model_kwargs
        )
        encoder = build_model(preset, device=device, batch_size=grid_batch_size)
        encoder.eval()
        return encoder, preset.target

    precision = backend.removeprefix('onnx-')
    onnx_kwargs: dict[str, Any] = dict(model_kwargs or {})
    onnx_kwargs.update(
        {'precision': precision, 'device': device, 'batch_size': grid_batch_size}
    )
    if num_threads is not None:
        onnx_kwargs['num_threads'] = num_threads
    encoder = get_model(model_name, backend='onnx', **onnx_kwargs)
    assert isinstance(encoder, ONNXLocationEncoder)
    return encoder, f'onnx:{os.path.basename(encoder.model_path)}'


def _cleanup_device(device: torch.device) -> None:
    """Release cached tensors and allocator pools between models."""
    gc.collect()
    if device.type == 'cuda':
        with contextlib.suppress(RuntimeError):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.synchronize()
        empty_fn = getattr(torch.mps, 'empty_cache', None)
        if callable(empty_fn):
            empty_fn()


def _onnx_host_ram_budget_bytes() -> int:
    """Return a conservative host RAM budget for ONNX CPU-returned outputs.

    Leaves generous headroom for multi-pass concatenation (e.g. ``climplicit``)
    and ONNX Runtime pinned staging buffers so probing never trips the Linux
    OOM killer on smaller VMs.
    """
    if os.path.isfile(_MEMINFO_PATH):
        try:
            with open(_MEMINFO_PATH, encoding='utf-8') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        avail_kib = int(line.split()[1])
                        return min(_ONNX_HOST_RAM_MAX_BYTES, (avail_kib * 1024) // 16)
        except (OSError, ValueError, IndexError):
            pass
    return _ONNX_HOST_RAM_MAX_BYTES // 4


def probe_max_batch_size(
    encoder: LocationEncoder,
    *,
    start_batch: int = 1024,
    max_batch_cap: int = DEFAULT_MAX_BATCH_CAP,
    search_steps: int = 4,
    compiled: bool = False,
    seed: int = 0,
) -> tuple[int, bool]:
    """Find the largest forward batch size that fits in memory up to *max_batch_cap*.

    Uses exponential doubling followed by optional bisection refinement. For
    :class:`ONNXLocationEncoder`, clamps *max_batch_cap* to stay within a 4 GiB
    CPU output buffer budget so host RAM is not exhausted.

    Args:
        encoder: Instantiated PyTorch or ONNX :class:`LocationEncoder`.
        start_batch: Initial batch size probed before doubling or halving.
        max_batch_cap: Maximum batch size tested.
        search_steps: Bisection refinement iterations between last-OK and first-OOM
            (use ``0`` for power-of-two probing on compiled graphs).
        compiled: Whether *encoder* is wrapped with ``torch.compile``.
        seed: Deterministic seed used when sampling ONNX probe coordinates.

    Returns:
        Tuple ``(max_batch_size, hit_cap)`` where *hit_cap* is True if the probe
        succeeded all the way up to the effective cap without OOM.

    Raises:
        ValueError: If *start_batch*, *max_batch_cap*, or *search_steps* is invalid.
    """
    if start_batch <= 0 or max_batch_cap <= 0 or search_steps < 0:
        raise ValueError(
            f'Expected start_batch > 0, max_batch_cap > 0, search_steps >= 0; got '
            f'start_batch={start_batch}, max_batch_cap={max_batch_cap}, '
            f'search_steps={search_steps}.'
        )
    is_onnx = isinstance(encoder, ONNXLocationEncoder)
    cap = max_batch_cap
    if is_onnx:
        bytes_per_row = max(1, int(encoder.embed_dim) * 4)
        budget = _onnx_host_ram_budget_bytes()
        cap = min(max_batch_cap, max(1, budget // bytes_per_row))

    device = encoder.device
    sticky_cuda_error = False

    def _try_batch(bsz: int) -> bool:
        nonlocal sticky_cuda_error
        if sticky_cuda_error:
            return False
        try:
            if is_onnx:
                lon_p, lat_p = _sample_coords(bsz, seed=seed)
                out_np = encoder._encode(lon_p, lat_p, None)
                _sync_device(device)
                del out_np, lon_p, lat_p
            else:
                coords_p = torch.zeros((bsz, 2), dtype=torch.float32, device=device)
                with torch.inference_mode():
                    if compiled:
                        _mark_cudagraph_step()
                    out_t = encoder(coords_p)
                _sync_device(device)
                del out_t, coords_p
            return True
        except Exception as err:  # noqa: BLE001
            # Treat CUDA OOM and ORT BFC arena allocation failures as upper bounds.
            # On sticky CUDA faults (e.g. ORT 32-bit int Gemm overflow on 96GB GPUs),
            # stop probing immediately instead of reusing a poisoned CUDA context.
            msg = str(err).lower()
            if (
                'illegal memory access' in msg
                or 'device-side assert' in msg
                or 'cuda failure 700' in msg
                or 'cublas failure' in msg
            ):
                sticky_cuda_error = True
            else:
                _cleanup_device(device)
            return False

    cur = min(start_batch, cap)
    if not _try_batch(cur):
        hi = cur
        lo = 0
        probe = cur // 2
        while probe >= 1:
            if _try_batch(probe):
                lo = probe
                break
            hi = probe
            probe //= 2
        if lo == 0:
            _cleanup_device(device)
            return 0, False
    else:
        lo = cur
        hi = cur
        while lo < cap:
            nxt = min(cap, lo * 2)
            if _try_batch(nxt):
                lo = nxt
            else:
                hi = nxt
                break
        else:
            _cleanup_device(device)
            return lo, True

    if not sticky_cuda_error:
        for _ in range(search_steps):
            mid = (lo + hi) // 2
            if mid <= lo:
                break
            if _try_batch(mid):
                lo = mid
            else:
                hi = mid
                if sticky_cuda_error:
                    break

    _cleanup_device(device)
    return lo, False


def _restore_num_threads(prev_threads: int | None) -> None:
    """Restore previous PyTorch CPU thread count when it was overridden."""
    if prev_threads is not None:
        torch.set_num_threads(prev_threads)


def profile_single_backend(
    model_name: str,
    backend: str,
    *,
    device: str | torch.device = 'auto',
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    run_forward: bool = True,
    run_grid: bool = True,
    grid_step_deg: float = 1.0,
    grid_batch_size: int = 8192,
    land_only: bool = False,
    warmup: int = 5,
    iters: int = 20,
    grid_warmup: int = 1,
    grid_iters: int = 3,
    matmul_precision: str = 'highest',
    compile_mode: str = 'default',
    num_threads: int | None = None,
    find_max_batch: bool = True,
    max_batch_cap: int = DEFAULT_MAX_BATCH_CAP,
    seed: int = 0,
    custom_target: str | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> list[ProfileResult]:
    """Profile a single ``(model_name, backend)`` pair in-process.

    Args:
        model_name: Registered preset name or custom display name.
        backend: Canonical backend from :data:`SUPPORTED_BACKENDS`.
        device: Execution device (``'auto'``, ``'cpu'``, ``'mps'``, ``'cuda[:idx]'``).
        batch_sizes: Batch sizes evaluated for pure ``forward`` microbenchmarks.
        run_forward: Whether to run per-batch ``forward`` benchmarks.
        run_grid: Whether to run the end-to-end coordinate grid ``encode()`` benchmark.
        grid_step_deg: Angular spacing in degrees for the global coordinate grid.
        grid_batch_size: Chunk size used by ``encode()`` during the grid benchmark.
        land_only: Whether to restrict the coordinate grid to land points.
        warmup: Warmup iterations per forward batch size.
        iters: Timed iterations per forward batch size.
        grid_warmup: Warmup iterations for the grid benchmark.
        grid_iters: Timed iterations for the grid benchmark.
        matmul_precision: PyTorch float32 matmul precision (``'highest'``, ``'high'``,
            or ``'medium'``).
        compile_mode: ``torch.compile`` optimization mode when
            ``backend='torch-compile'``.
        num_threads: Optional CPU intra-op thread limit applied to both PyTorch
            and ONNX Runtime sessions.
        find_max_batch: Whether to probe the maximum single-batch size before OOM
            on CUDA devices.
        max_batch_cap: Upper cap for GPU max-batch-size probing.
        seed: Deterministic random seed for synthetic coordinates.
        custom_target: Optional dotted Python target for an unregistered encoder.
        model_kwargs: Optional constructor kwargs forwarded to the model builder.

    Returns:
        List of :class:`ProfileResult` rows produced for this model/backend pair.
    """
    resolved_device = resolve_device(device)
    hardware = detect_hardware_name(resolved_device)
    is_torch = backend in TORCH_BACKENDS
    is_compiled = backend == 'torch-compile'
    eff_matmul = matmul_precision if is_torch else ''
    eff_compile = compile_mode if is_compiled else ''
    torch_ver = str(torch.__version__)

    prev_threads: int | None = None
    if num_threads is not None:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(num_threads)

    if is_torch:
        torch.set_float32_matmul_precision(matmul_precision)

    cuda_free_before: int | None = None
    if resolved_device.type == 'cuda':
        _cleanup_device(resolved_device)
        free_b, _ = torch.cuda.mem_get_info(resolved_device)
        cuda_free_before = int(free_b)

    ort_ver = ''
    ort_providers = ''
    encoder: LocationEncoder | None = None
    try:
        encoder, model_target = _load_encoder_for_profile(
            model_name,
            backend,
            device=resolved_device,
            grid_batch_size=grid_batch_size,
            num_threads=num_threads,
            custom_target=custom_target,
            model_kwargs=model_kwargs,
        )
    except Exception as err:  # noqa: BLE001
        # Record load failures per model so multi-model sweeps continue.
        status, err_msg = _classify_error(err)
        _restore_num_threads(prev_threads)
        return [
            ProfileResult(
                model_name=model_name,
                model_target=custom_target or '',
                backend=backend,
                mode='load',
                batch_size=0,
                n_coords=0,
                device=str(resolved_device),
                hardware=hardware,
                matmul_precision=eff_matmul,
                compile_mode=eff_compile,
                num_threads=num_threads,
                peak_rss_mib=_peak_rss_mib(),
                torch_version=torch_ver,
                status=status,
                error=err_msg,
            )
        ]

    _sync_device(resolved_device)
    embed_dim = int(encoder.embed_dim)
    params: int | None = None
    params_m: float | None = None
    param_bytes_mib: float | None = None
    disk_mib: float | None = None
    flops_per_coord: float | None = None
    static_vram_mib: float | None = None

    if isinstance(encoder, ONNXLocationEncoder):
        import onnxruntime as ort

        ort_ver = str(ort.__version__)
        ort_providers = ','.join(str(p) for p in encoder.session.get_providers())
        disk_mib = _measure_onnx_disk_mib(encoder)
        if resolved_device.type == 'cuda' and cuda_free_before is not None:
            free_after, _ = torch.cuda.mem_get_info(resolved_device)
            static_vram_mib = max(
                0.0, float(cuda_free_before - int(free_after)) / (1024.0 * 1024.0)
            )
    else:
        params = _count_parameters(encoder)
        params_m = float(params) / 1e6
        param_bytes_mib = _measure_param_bytes_mib(encoder)
        if resolved_device.type == 'cuda':
            static_vram_mib = float(torch.cuda.memory_allocated(resolved_device)) / (
                1024.0 * 1024.0
            )
        try:
            flops_per_coord = measure_flops_per_coord(encoder, seed=seed)
        except Exception:  # noqa: BLE001
            # Custom or unsupported ATen dispatch ops leave FLOPs unmeasured.
            flops_per_coord = None

    if is_compiled:
        try:
            encoder.compile(mode=compile_mode)
        except Exception as err:  # noqa: BLE001
            status, err_msg = _classify_error(err)
            del encoder
            _cleanup_device(resolved_device)
            _restore_num_threads(prev_threads)
            return [
                ProfileResult(
                    model_name=model_name,
                    model_target=model_target,
                    backend=backend,
                    mode='compile',
                    batch_size=0,
                    n_coords=0,
                    device=str(resolved_device),
                    hardware=hardware,
                    matmul_precision=eff_matmul,
                    compile_mode=eff_compile,
                    num_threads=num_threads,
                    embed_dim=embed_dim,
                    params=params,
                    params_m=params_m,
                    param_bytes_mib=param_bytes_mib,
                    disk_mib=disk_mib,
                    **_flop_fields(flops_per_coord, 1),
                    static_vram_mib=static_vram_mib,
                    peak_rss_mib=_peak_rss_mib(),
                    torch_version=torch_ver,
                    status=status,
                    error=err_msg,
                )
            ]

    results: list[ProfileResult] = []
    common_meta: _CommonMeta = {
        'model_name': model_name,
        'model_target': model_target,
        'backend': backend,
        'device': str(resolved_device),
        'hardware': hardware,
        'matmul_precision': eff_matmul,
        'compile_mode': eff_compile,
        'num_threads': num_threads,
        'embed_dim': embed_dim,
        'params': params,
        'params_m': params_m,
        'param_bytes_mib': param_bytes_mib,
        'disk_mib': disk_mib,
        'static_vram_mib': static_vram_mib,
        'torch_version': torch_ver,
        'ort_version': ort_ver,
        'ort_providers': ort_providers,
    }

    if run_forward:
        for bsz in batch_sizes:
            lon_b, lat_b = _sample_coords(bsz, seed=seed)
            flop_info = _flop_fields(flops_per_coord, bsz)
            try:
                if isinstance(encoder, ONNXLocationEncoder):
                    times_ms, peak_vram, act_vram, peak_res = _time_onnx_forward(
                        encoder,
                        lon_b,
                        lat_b,
                        warmup=warmup,
                        iters=iters,
                        cuda_free_before=cuda_free_before,
                        static_vram_mib=static_vram_mib,
                    )
                    compile_time_s = None
                else:
                    coords_np = np.stack((lon_b, lat_b), axis=-1).astype(
                        np.float32, copy=False
                    )
                    coords_t = torch.as_tensor(
                        coords_np, dtype=torch.float32, device=resolved_device
                    )
                    (times_ms, compile_time_s, peak_vram, act_vram, peak_res) = (
                        _time_torch_forward(
                            encoder,
                            coords_t,
                            warmup=warmup,
                            iters=iters,
                            compiled=is_compiled,
                            static_vram_mib=static_vram_mib,
                        )
                    )
                    del coords_t
                stats = _summarize_timings(times_ms, bsz, flops_per_coord)
                results.append(
                    ProfileResult(
                        **common_meta,
                        mode='forward',
                        batch_size=bsz,
                        n_coords=bsz,
                        **flop_info,
                        compile_time_s=compile_time_s,
                        warmup_iters=warmup,
                        timed_iters=iters,
                        latency_p50_ms=stats['latency_p50_ms'],
                        latency_p95_ms=stats['latency_p95_ms'],
                        latency_mean_ms=stats['latency_mean_ms'],
                        latency_std_ms=stats['latency_std_ms'],
                        throughput_coords_per_s=stats['throughput_coords_per_s'],
                        achieved_gflops_per_s=stats['achieved_gflops_per_s'],
                        achieved_gmacs_per_s=stats['achieved_gmacs_per_s'],
                        peak_vram_mib=peak_vram,
                        activation_vram_mib=act_vram,
                        peak_vram_reserved_mib=peak_res,
                        peak_rss_mib=_peak_rss_mib(),
                        status='ok',
                        error='',
                    )
                )
            except Exception as err:  # noqa: BLE001
                status, err_msg = _classify_error(err)
                _cleanup_device(resolved_device)
                results.append(
                    ProfileResult(
                        **common_meta,
                        mode='forward',
                        batch_size=bsz,
                        n_coords=bsz,
                        **flop_info,
                        warmup_iters=warmup,
                        timed_iters=iters,
                        peak_rss_mib=_peak_rss_mib(),
                        status=status,
                        error=err_msg,
                    )
                )

    if run_grid:
        lon_g, lat_g = _build_grid_coords(grid_step_deg, land_only=land_only)
        n_grid = int(lon_g.shape[0])
        flop_info = _flop_fields(flops_per_coord, n_grid)
        try:
            (times_ms, compile_time_s, peak_vram, act_vram, peak_res) = (
                _time_grid_encode(
                    encoder,
                    lon_g,
                    lat_g,
                    grid_batch_size=grid_batch_size,
                    warmup=grid_warmup,
                    iters=grid_iters,
                    is_onnx=isinstance(encoder, ONNXLocationEncoder),
                    compiled=is_compiled,
                    cuda_free_before=cuda_free_before,
                    static_vram_mib=static_vram_mib,
                )
            )
            stats = _summarize_timings(times_ms, n_grid, flops_per_coord)
            results.append(
                ProfileResult(
                    **common_meta,
                    mode='grid',
                    batch_size=grid_batch_size,
                    n_coords=n_grid,
                    **flop_info,
                    compile_time_s=compile_time_s,
                    warmup_iters=grid_warmup,
                    timed_iters=grid_iters,
                    latency_p50_ms=stats['latency_p50_ms'],
                    latency_p95_ms=stats['latency_p95_ms'],
                    latency_mean_ms=stats['latency_mean_ms'],
                    latency_std_ms=stats['latency_std_ms'],
                    throughput_coords_per_s=stats['throughput_coords_per_s'],
                    achieved_gflops_per_s=stats['achieved_gflops_per_s'],
                    achieved_gmacs_per_s=stats['achieved_gmacs_per_s'],
                    peak_vram_mib=peak_vram,
                    activation_vram_mib=act_vram,
                    peak_vram_reserved_mib=peak_res,
                    peak_rss_mib=_peak_rss_mib(),
                    status='ok',
                    error='',
                )
            )
        except Exception as err:  # noqa: BLE001
            status, err_msg = _classify_error(err)
            _cleanup_device(resolved_device)
            results.append(
                ProfileResult(
                    **common_meta,
                    mode='grid',
                    batch_size=grid_batch_size,
                    n_coords=n_grid,
                    **flop_info,
                    warmup_iters=grid_warmup,
                    timed_iters=grid_iters,
                    peak_rss_mib=_peak_rss_mib(),
                    status=status,
                    error=err_msg,
                )
            )

    if find_max_batch and resolved_device.type == 'cuda' and results:
        start_bsz = max(batch_sizes) if run_forward and batch_sizes else grid_batch_size
        max_bsz, hit_cap = probe_max_batch_size(
            encoder,
            start_batch=start_bsz,
            max_batch_cap=max_batch_cap,
            search_steps=0 if is_compiled else 4,
            compiled=is_compiled,
            seed=seed,
        )
        results = [
            dataclasses.replace(r, max_batch_size=max_bsz, max_batch_hit_cap=hit_cap)
            for r in results
        ]

    del encoder
    if is_compiled:
        dynamo = getattr(torch, '_dynamo', None)
        reset_fn = getattr(dynamo, 'reset', None)
        if callable(reset_fn):
            reset_fn()
    _cleanup_device(resolved_device)
    _restore_num_threads(prev_threads)
    return results


def _profile_single_backend_isolated(spec: Mapping[str, Any]) -> list[ProfileResult]:
    """Run :func:`profile_single_backend` in a clean child Python subprocess."""
    with tempfile.TemporaryDirectory(prefix='neuralftw_prof_') as tmpdir:
        spec_path = os.path.join(tmpdir, 'spec.json')
        out_path = os.path.join(tmpdir, 'out.json')
        with open(spec_path, 'w', encoding='utf-8') as f:
            json.dump(dict(spec), f)

        worker_env: dict[str, str] | None = None
        raw_threads = spec.get('num_threads')
        if raw_threads is not None:
            t_str = str(raw_threads)
            worker_env = dict(os.environ)
            worker_env['OMP_NUM_THREADS'] = t_str
            worker_env['MKL_NUM_THREADS'] = t_str
            worker_env['OPENBLAS_NUM_THREADS'] = t_str
            worker_env['VECLIB_MAXIMUM_THREADS'] = t_str

        proc = subprocess.run(
            [
                sys.executable,
                '-c',
                (
                    'from neuralftw.analysis.profile import _worker_main; '
                    'raise SystemExit(_worker_main())'
                ),
                '--worker-spec',
                spec_path,
                '--worker-out',
                out_path,
            ],
            capture_output=True,
            text=True,
            env=worker_env,
            check=False,
        )
        if proc.returncode == 0 and os.path.isfile(out_path):
            with open(out_path, encoding='utf-8') as f:
                raw_rows = json.load(f)
            return [ProfileResult.from_row(row) for row in raw_rows]

        is_oom = proc.returncode in (-9, 137) or 'out of memory' in proc.stderr.lower()
        tail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ''
        err_msg = f'worker exited with code {proc.returncode}' + (
            f': {tail[:200]}' if tail else ''
        )
        resolved_device = resolve_device(str(spec['device']))
        is_torch = str(spec['backend']) in TORCH_BACKENDS
        return [
            ProfileResult(
                model_name=str(spec['model_name']),
                model_target=str(spec.get('custom_target') or ''),
                backend=str(spec['backend']),
                mode='worker',
                batch_size=0,
                n_coords=0,
                device=str(resolved_device),
                hardware=detect_hardware_name(resolved_device),
                matmul_precision=str(spec['matmul_precision']) if is_torch else '',
                compile_mode=(
                    str(spec['compile_mode'])
                    if spec['backend'] == 'torch-compile'
                    else ''
                ),
                num_threads=_opt_int(spec.get('num_threads')),
                torch_version=str(torch.__version__),
                status='oom' if is_oom else 'error',
                error=err_msg,
            )
        ]


def _write_csv_atomic(
    filepath: str, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> None:
    """Write *rows* to a temporary file and atomically replace *filepath*."""
    directory = os.path.dirname(os.path.abspath(filepath))
    fd, tmp_path = tempfile.mkstemp(
        dir=directory, prefix='.neuralftw_prof_', suffix='.tmp'
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        os.replace(tmp_path, filepath)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)
        raise


def append_profile_rows_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append profiling rows to a CSV file safely under a cross-process file lock."""
    if not rows:
        return
    filepath = os.fspath(path)
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)

    lock = FileLock(f'{filepath}.lock')
    with lock:
        if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
            _write_csv_atomic(filepath, PROFILE_CSV_COLUMNS, rows)
            return

        with open(filepath, encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            existing_cols = next(reader, [])

        merged_cols = list(existing_cols)
        for col in PROFILE_CSV_COLUMNS:
            if col not in merged_cols:
                merged_cols.append(col)

        if merged_cols == existing_cols:
            with open(filepath, 'a', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=existing_cols)
                for row in rows:
                    writer.writerow(row)
            return

        with open(filepath, encoding='utf-8', newline='') as f:
            existing_rows = list(csv.DictReader(f))
        _write_csv_atomic(filepath, merged_cols, [*existing_rows, *rows])


def _resume_key_from_mapping(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Build a canonical resume-key tuple from a profile row mapping."""
    return tuple(str(row.get(col, '') or '') for col in PROFILE_RESUME_KEY_COLS)


def _load_existing_resume_keys(path: Path) -> set[tuple[str, ...]]:
    """Read already-recorded resume keys from an existing profile CSV."""
    filepath = os.fspath(path)
    if not os.path.isfile(filepath) or os.path.getsize(filepath) == 0:
        return set()
    with open(filepath, encoding='utf-8', newline='') as f:
        return {_resume_key_from_mapping(row) for row in csv.DictReader(f)}


def _expected_keys_for_pair(
    model_name: str,
    backend: str,
    *,
    device_str: str,
    hardware: str,
    matmul_precision: str,
    compile_mode: str,
    num_threads: int | None = None,
    batch_sizes: Sequence[int],
    run_forward: bool,
    run_grid: bool,
    grid_batch_size: int,
    n_grid: int,
) -> list[tuple[str, ...]]:
    """Build the expected resume keys for one ``(model_name, backend)`` job."""
    eff_matmul = matmul_precision if backend in TORCH_BACKENDS else ''
    eff_compile = compile_mode if backend == 'torch-compile' else ''
    eff_threads = '' if num_threads is None else str(num_threads)
    keys: list[tuple[str, ...]] = []
    if run_forward:
        for bsz in batch_sizes:
            keys.append(
                (
                    model_name,
                    backend,
                    'forward',
                    str(bsz),
                    str(bsz),
                    device_str,
                    hardware,
                    eff_matmul,
                    eff_compile,
                    eff_threads,
                )
            )
    if run_grid:
        keys.append(
            (
                model_name,
                backend,
                'grid',
                str(grid_batch_size),
                str(n_grid),
                device_str,
                hardware,
                eff_matmul,
                eff_compile,
                eff_threads,
            )
        )
    return keys


def _uses_custom_in_memory_factory(model_name: str, custom_target: str | None) -> bool:
    """Return True if *model_name* resolves to an in-memory custom factory callable."""
    if custom_target is not None:
        return False
    preset = get_model_preset(model_name)
    return (preset.name, preset.target) in _CUSTOM_FACTORIES


def _validate_profile_args(
    *,
    batch_sizes: Sequence[int],
    run_forward: bool,
    run_grid: bool,
    grid_step_deg: float,
    grid_batch_size: int,
    warmup: int,
    iters: int,
    grid_warmup: int,
    grid_iters: int,
    matmul_precision: str,
    compile_mode: str,
    num_threads: int | None = None,
    max_batch_cap: int = DEFAULT_MAX_BATCH_CAP,
) -> tuple[int, ...]:
    """Validate numeric and enum profiling arguments."""
    if not run_forward and not run_grid:
        raise ValueError('At least one of run_forward or run_grid must be enabled.')
    resolved_batches = tuple(int(b) for b in batch_sizes)
    if run_forward and (not resolved_batches or any(b <= 0 for b in resolved_batches)):
        raise ValueError(
            f'batch_sizes must contain positive integers, got {list(batch_sizes)!r}.'
        )
    if run_grid and (not math.isfinite(grid_step_deg) or grid_step_deg <= 0.0):
        raise ValueError(
            f'grid_step_deg must be finite and positive, got {grid_step_deg!r}.'
        )
    if grid_batch_size <= 0:
        raise ValueError(
            f'grid_batch_size must be a positive int, got {grid_batch_size!r}.'
        )
    if warmup < 0 or iters <= 0:
        raise ValueError(
            f'Expected warmup >= 0 and iters > 0, got warmup={warmup}, iters={iters}.'
        )
    if grid_warmup < 0 or grid_iters <= 0:
        raise ValueError(
            f'Expected grid_warmup >= 0 and grid_iters > 0, got '
            f'grid_warmup={grid_warmup}, grid_iters={grid_iters}.'
        )
    if max_batch_cap <= 0:
        raise ValueError(
            f'max_batch_cap must be a positive int, got {max_batch_cap!r}.'
        )
    if num_threads is not None and (isinstance(num_threads, bool) or num_threads <= 0):
        raise ValueError(f'num_threads must be a positive int, got {num_threads!r}.')
    if matmul_precision not in MATMUL_PRECISIONS:
        allowed = ', '.join(MATMUL_PRECISIONS)
        raise ValueError(
            f'Invalid matmul_precision {matmul_precision!r}. Expected one of: {allowed}.'
        )
    if compile_mode not in COMPILE_MODES:
        allowed = ', '.join(COMPILE_MODES)
        raise ValueError(
            f'Invalid compile_mode {compile_mode!r}. Expected one of: {allowed}.'
        )
    return resolved_batches


def profile_models(
    models: Sequence[str] | str | None = None,
    *,
    backends: Sequence[str] | str = 'all',
    device: str | torch.device = 'auto',
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    run_forward: bool = True,
    run_grid: bool = True,
    grid_step_deg: float = 1.0,
    grid_batch_size: int = 8192,
    land_only: bool = False,
    warmup: int = 5,
    iters: int = 20,
    grid_warmup: int = 1,
    grid_iters: int = 3,
    matmul_precision: str = 'highest',
    compile_mode: str = 'default',
    num_threads: int | None = None,
    find_max_batch: bool = True,
    max_batch_cap: int = DEFAULT_MAX_BATCH_CAP,
    isolate: bool = True,
    output: Path | None = None,
    resume: bool = False,
    seed: int = 0,
    custom_target: str | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> list[ProfileResult]:
    """Benchmark throughput, FLOPs/MACs, and peak GPU/CPU memory across models.

    Evaluates PyTorch FP32 (``torch-eager`` and ``torch-compile``) and ONNX
    Runtime (``onnx-fp32``, ``onnx-fp16``, ``onnx-int8``, ``onnx-int4``) across
    per-batch ``forward`` microbenchmarks and end-to-end global coordinate grid
    encoding. Unsupported ``(model, backend)`` pairs (such as ONNX precisions
    absent from the model zoo) are skipped automatically.

    Args:
        models: Preset name(s), ``'all'`` (all non-product presets), or display
            name when paired with *custom_target*.
        backends: Backend name(s) or shorthands (``'all'``, ``'torch'``, ``'onnx'``).
        device: Execution device (``'auto'``, ``'cpu'``, ``'mps'``, ``'cuda[:idx]'``).
        batch_sizes: Batch sizes for ``mode='forward'`` microbenchmarks.
        run_forward: Whether to run pure ``forward`` microbenchmarks.
        run_grid: Whether to run end-to-end ``encode()`` over a coordinate grid.
        grid_step_deg: Uniform angular spacing in degrees for the global grid.
        grid_batch_size: Chunk size used by ``encode()`` on the coordinate grid.
        land_only: Whether to restrict the grid to land points.
        warmup: Warmup iterations per forward batch size.
        iters: Timed iterations per forward batch size.
        grid_warmup: Warmup iterations for the grid benchmark.
        grid_iters: Timed iterations for the grid benchmark.
        matmul_precision: PyTorch float32 matmul precision (``'highest'`` for exact
            FP32, ``'high'`` for TF32 on Ampere/Blackwell, or ``'medium'``).
        compile_mode: ``torch.compile`` optimization mode.
        num_threads: Optional CPU intra-op thread limit applied to both PyTorch
            and ONNX Runtime (and exported via ``OMP_NUM_THREADS`` / BLAS env
            vars to isolated subprocesses).
        find_max_batch: Whether to probe the maximum single-batch size before OOM
            on CUDA devices.
        max_batch_cap: Upper cap for GPU max-batch-size probing.
        isolate: If True, execute each ``(model, backend)`` pair in a fresh
            subprocess for clean peak VRAM / RSS measurement and allocator
            isolation (falls back to in-process for in-memory custom factories).
        output: Optional CSV path to persist rows atomically after each pair.
        resume: When True and *output* exists, skip rows already present in CSV.
        seed: Deterministic random seed for synthetic coordinates.
        custom_target: Optional dotted Python target for an unregistered encoder.
        model_kwargs: Optional keyword overrides forwarded to model constructors.

    Returns:
        List of newly measured :class:`ProfileResult` rows.

    Raises:
        ValueError: If arguments are invalid or zero supported ``(model, backend)``
            pairs remain.
    """
    resolved_batches = _validate_profile_args(
        batch_sizes=batch_sizes,
        run_forward=run_forward,
        run_grid=run_grid,
        grid_step_deg=grid_step_deg,
        grid_batch_size=grid_batch_size,
        warmup=warmup,
        iters=iters,
        grid_warmup=grid_warmup,
        grid_iters=grid_iters,
        matmul_precision=matmul_precision,
        compile_mode=compile_mode,
        num_threads=num_threads,
        max_batch_cap=max_batch_cap,
    )
    resolved_models = resolve_profile_models(models, custom_target=custom_target)
    resolved_backends = resolve_backends(backends)
    resolved_device = resolve_device(device)
    hardware = detect_hardware_name(resolved_device)

    pairs: list[tuple[str, str]] = [
        (m, b)
        for m in resolved_models
        for b in resolved_backends
        if is_backend_supported(m, b, custom_target=custom_target)
    ]
    if not pairs:
        raise ValueError(
            f'No supported (model, backend) pairs for models={list(resolved_models)!r} '
            f'and backends={list(resolved_backends)!r}.'
        )

    n_grid = 0
    if run_grid:
        lon_g, _ = _build_grid_coords(grid_step_deg, land_only=land_only)
        n_grid = int(lon_g.shape[0])

    existing_keys: set[tuple[str, ...]] = (
        _load_existing_resume_keys(output) if resume and output is not None else set()
    )

    all_results: list[ProfileResult] = []
    for model_name, backend in pairs:
        expected = _expected_keys_for_pair(
            model_name,
            backend,
            device_str=str(resolved_device),
            hardware=hardware,
            matmul_precision=matmul_precision,
            compile_mode=compile_mode,
            num_threads=num_threads,
            batch_sizes=resolved_batches,
            run_forward=run_forward,
            run_grid=run_grid,
            grid_batch_size=grid_batch_size,
            n_grid=n_grid,
        )
        if existing_keys and all(key in existing_keys for key in expected):
            continue

        use_subprocess = isolate and not _uses_custom_in_memory_factory(
            model_name, custom_target
        )
        if use_subprocess:
            spec = {
                'model_name': model_name,
                'backend': backend,
                'device': str(resolved_device),
                'batch_sizes': list(resolved_batches),
                'run_forward': run_forward,
                'run_grid': run_grid,
                'grid_step_deg': grid_step_deg,
                'grid_batch_size': grid_batch_size,
                'land_only': land_only,
                'warmup': warmup,
                'iters': iters,
                'grid_warmup': grid_warmup,
                'grid_iters': grid_iters,
                'matmul_precision': matmul_precision,
                'compile_mode': compile_mode,
                'num_threads': num_threads,
                'find_max_batch': find_max_batch,
                'max_batch_cap': max_batch_cap,
                'seed': seed,
                'custom_target': custom_target,
                'model_kwargs': dict(model_kwargs) if model_kwargs else None,
            }
            pair_results = _profile_single_backend_isolated(spec)
        else:
            pair_results = profile_single_backend(
                model_name,
                backend,
                device=resolved_device,
                batch_sizes=resolved_batches,
                run_forward=run_forward,
                run_grid=run_grid,
                grid_step_deg=grid_step_deg,
                grid_batch_size=grid_batch_size,
                land_only=land_only,
                warmup=warmup,
                iters=iters,
                grid_warmup=grid_warmup,
                grid_iters=grid_iters,
                matmul_precision=matmul_precision,
                compile_mode=compile_mode,
                num_threads=num_threads,
                find_max_batch=find_max_batch,
                max_batch_cap=max_batch_cap,
                seed=seed,
                custom_target=custom_target,
                model_kwargs=model_kwargs,
            )

        filtered: list[ProfileResult] = []
        for res in pair_results:
            key = _resume_key_from_mapping(res.to_row())
            if existing_keys and key in existing_keys:
                continue
            filtered.append(res)
            existing_keys.add(key)

        if output is not None and filtered:
            append_profile_rows_atomic(output, [r.to_row() for r in filtered])
        all_results.extend(filtered)

    return all_results


def _fmt_opt(value: float | None, fmt: str) -> str:
    """Format an optional float or return ``'-'`` when ``None``."""
    return '-' if value is None else format(value, fmt)


def format_profile_table(results: Sequence[ProfileResult]) -> str:
    """Format profiling results as a compact fixed-width ASCII table."""
    headers = (
        'model',
        'backend',
        'mode',
        'batch',
        'n_coords',
        'params_M',
        'GMACs',
        'p50_ms',
        'coords/s',
        'peak_vram_MiB',
        'max_batch',
        'status',
    )
    rows: list[tuple[str, ...]] = []
    for r in results:
        max_b = (
            '-'
            if r.max_batch_size is None
            else f'{r.max_batch_size:,}{"+" if r.max_batch_hit_cap else ""}'
        )
        rows.append(
            (
                r.model_name,
                r.backend,
                r.mode,
                str(r.batch_size),
                str(r.n_coords),
                _fmt_opt(r.params_m, '.2f'),
                _fmt_opt(r.gmacs_total, '.3f'),
                _fmt_opt(r.latency_p50_ms, '.2f'),
                _fmt_opt(r.throughput_coords_per_s, ',.0f'),
                _fmt_opt(r.peak_vram_mib, '.1f'),
                max_b,
                r.status,
            )
        )
    widths = [
        max(len(h), *(len(row[i]) for row in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]
    right_align = {3, 4, 5, 6, 7, 8, 9, 10}

    def _fmt_line(cells: Sequence[str]) -> str:
        parts = [
            cell.rjust(widths[i]) if i in right_align else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return '  '.join(parts)

    lines = [_fmt_line(headers), '  '.join('-' * w for w in widths)]
    lines.extend(_fmt_line(row) for row in rows)
    return '\n'.join(lines)


def _worker_main(argv: Sequence[str] | None = None) -> int:
    """Internal subprocess worker entrypoint for isolated ``--isolate`` runs."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--worker-spec', required=True)
    parser.add_argument('--worker-out', required=True)
    args = parser.parse_args(argv)

    with open(args.worker_spec, encoding='utf-8') as f:
        spec = json.load(f)

    rows = profile_single_backend(
        spec['model_name'],
        spec['backend'],
        device=spec['device'],
        batch_sizes=spec['batch_sizes'],
        run_forward=spec['run_forward'],
        run_grid=spec['run_grid'],
        grid_step_deg=spec['grid_step_deg'],
        grid_batch_size=spec['grid_batch_size'],
        land_only=spec['land_only'],
        warmup=spec['warmup'],
        iters=spec['iters'],
        grid_warmup=spec['grid_warmup'],
        grid_iters=spec['grid_iters'],
        matmul_precision=spec['matmul_precision'],
        compile_mode=spec['compile_mode'],
        num_threads=spec.get('num_threads'),
        find_max_batch=spec.get('find_max_batch', True),
        max_batch_cap=spec.get('max_batch_cap', DEFAULT_MAX_BATCH_CAP),
        seed=spec['seed'],
        custom_target=spec.get('custom_target'),
        model_kwargs=spec.get('model_kwargs'),
    )
    with open(args.worker_out, 'w', encoding='utf-8') as f:
        json.dump([r.to_row() for r in rows], f)
    return 0


__all__ = (
    'COMPILE_MODES',
    'DEFAULT_BATCH_SIZES',
    'DEFAULT_MAX_BATCH_CAP',
    'MATMUL_PRECISIONS',
    'ONNX_BACKENDS',
    'PROFILE_CSV_COLUMNS',
    'PROFILE_RESUME_KEY_COLS',
    'SUPPORTED_BACKENDS',
    'TORCH_BACKENDS',
    'ProfileResult',
    'append_profile_rows_atomic',
    'detect_hardware_name',
    'format_profile_table',
    'is_backend_supported',
    'is_streaming_product_preset',
    'measure_flops_per_coord',
    'probe_max_batch_size',
    'profile_models',
    'profile_single_backend',
    'resolve_backends',
    'resolve_profile_models',
)
