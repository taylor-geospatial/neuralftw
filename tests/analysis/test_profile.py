# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import csv
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

import neuralftw.analysis.profile as prof_mod
import neuralftw.models.onnx as onnx_mod
from neuralftw.analysis import (
    ONNX_BACKENDS,
    PROFILE_CSV_COLUMNS,
    SUPPORTED_BACKENDS,
    TORCH_BACKENDS,
    ProfileResult,
    append_profile_rows_atomic,
    detect_hardware_name,
    format_profile_table,
    is_backend_supported,
    is_streaming_product_preset,
    measure_flops_per_coord,
    probe_max_batch_size,
    profile_models,
    profile_single_backend,
    resolve_backends,
    resolve_profile_models,
)
from neuralftw.models import LocationEncoder, register_model, unregister_model


class _TinyMLPEncoder(LocationEncoder):
    """Minimal deterministic two-layer linear encoder with exact known FLOPs."""

    name = 'tiny-mlp'
    embed_dim = 8

    def __init__(
        self,
        hidden_dim: int = 16,
        *,
        device: str | torch.device = 'cpu',
        batch_size: int = 8192,
    ) -> None:
        super().__init__(device=device, batch_size=batch_size)
        self.fc1 = nn.Linear(2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, self.embed_dim)
        self.to(self.device)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return self.fc2(torch.relu(self.fc1(coords)))


class _FailingEncoder(LocationEncoder):
    """Encoder that triggers controllable OOM / runtime errors during profiling."""

    name = 'failing-enc'
    embed_dim = 4

    def __init__(
        self,
        *,
        fail_on_batch: int | None = None,
        oom: bool = False,
        fail_compile: bool = False,
        device: str | torch.device = 'cpu',
        batch_size: int = 8192,
    ) -> None:
        super().__init__(device=device, batch_size=batch_size)
        self.fail_on_batch = fail_on_batch
        self.oom = oom
        self.fail_compile = fail_compile
        self.lin = nn.Linear(2, 4)

    def compile(self, *args: Any, **kwargs: Any) -> None:
        if self.fail_compile:
            raise RuntimeError('inductor compile failed')

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        if self.fail_on_batch is not None and coords.shape[0] == self.fail_on_batch:
            if self.oom:
                raise RuntimeError('CUDA out of memory while allocating activations')
            raise RuntimeError('synthetic forward failure')
        return self.lin(coords)


class _FakeNodeArg:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _FakeInferenceSession:
    def __init__(
        self,
        model_path: str,
        *,
        providers: list[str] | None = None,
        embed_dim: int = 16,
    ) -> None:
        self.model_path = model_path
        self.providers = (
            list(providers) if providers is not None else ['CPUExecutionProvider']
        )
        self.embed_dim = embed_dim

    def get_providers(self) -> list[str]:
        return list(self.providers)

    def get_inputs(self) -> list[_FakeNodeArg]:
        return [_FakeNodeArg('coords', ['batch', 2])]

    def get_outputs(self) -> list[_FakeNodeArg]:
        return [_FakeNodeArg('embedding', ['batch', self.embed_dim])]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        coords = input_feed['coords']
        out = np.zeros((coords.shape[0], self.embed_dim), dtype=np.float32)
        out[:, 0] = coords[:, 0]
        return [out]


def _install_fake_ort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, with_sidecar: bool = False
) -> Path:
    model_file = tmp_path / 'model.onnx'
    model_file.write_bytes(b'x' * (1024 * 64))
    if with_sidecar:
        (tmp_path / 'model.onnx.data').write_bytes(b'y' * (1024 * 128))

    fake_ort: Any = ModuleType('onnxruntime')
    fake_ort.__version__ = '1.21.0'
    fake_ort.SessionOptions = lambda: SimpleNamespace(
        intra_op_num_threads=0, inter_op_num_threads=0
    )
    fake_ort.InferenceSession = lambda path, sess_options=None, providers=None: (
        _FakeInferenceSession(path, providers=providers, embed_dim=256)
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake_ort)

    def _fake_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        if filename.endswith('.data'):
            return str(tmp_path / 'model.onnx.data')
        return str(model_file)

    monkeypatch.setattr(onnx_mod, 'hf_download', _fake_download)
    return model_file


class TestResolutionAndValidation:
    def test_resolve_backends_shorthands_and_dedup(self) -> None:
        assert resolve_backends('all') == SUPPORTED_BACKENDS
        assert resolve_backends('torch') == TORCH_BACKENDS
        assert resolve_backends('onnx') == ONNX_BACKENDS
        assert resolve_backends(['torch', 'all']) == SUPPORTED_BACKENDS
        assert resolve_backends(['TORCH-EAGER', 'onnx-int8', 'torch-eager']) == (
            'torch-eager',
            'onnx-int8',
        )

        with pytest.raises(ValueError, match='At least one backend'):
            resolve_backends([])
        with pytest.raises(ValueError, match='Unsupported backend'):
            resolve_backends(['tensorrt'])

    def test_resolve_profile_models_excludes_products(self) -> None:
        all_models = resolve_profile_models('all')
        assert resolve_profile_models(None) == all_models
        assert 'satclip' in all_models
        assert 'sincos' in all_models
        assert 'aef' not in all_models
        assert 'tessera' not in all_models
        assert is_streaming_product_preset('aef') is True
        assert is_streaming_product_preset('sincos') is False

        assert resolve_profile_models(['sincos', 'xyz', 'sincos']) == ('sincos', 'xyz')
        assert resolve_profile_models(
            None, custom_target='neuralftw.models.encoders.XYZLocationEncoder'
        ) == ('XYZLocationEncoder',)
        assert resolve_profile_models(
            ['my-xyz'], custom_target='neuralftw.models.encoders.XYZLocationEncoder'
        ) == ('my-xyz',)

        with pytest.raises(ValueError, match='streaming product'):
            resolve_profile_models(['aef'])
        with pytest.raises(ValueError, match='At least one model'):
            resolve_profile_models([])
        with pytest.raises(ValueError, match='at most one model'):
            resolve_profile_models(
                ['a', 'b'], custom_target='neuralftw.models.encoders.XYZLocationEncoder'
            )

    def test_is_backend_supported(self) -> None:
        assert is_backend_supported('sincos', 'torch-eager') is True
        assert is_backend_supported('sincos', 'torch-compile') is True
        assert is_backend_supported('sincos', 'onnx-fp32') is False
        assert is_backend_supported('satclip', 'onnx-fp32') is True
        assert is_backend_supported('satclip', 'onnx-int4') is True
        assert is_backend_supported('mind', 'onnx-fp32') is False
        assert is_backend_supported('mind', 'onnx-int8') is True
        assert is_backend_supported('terranova', 'onnx-fp32') is True
        assert is_backend_supported('terranova', 'onnx-int8') is False
        assert (
            is_backend_supported(
                'custom', 'onnx-fp32', custom_target='pkg.CustomEncoder'
            )
            is False
        )
        assert is_backend_supported('satclip', 'bogus') is False


class TestFlopsAndMetrics:
    def test_measure_flops_per_coord_exact_counts(self) -> None:
        enc = _TinyMLPEncoder(hidden_dim=16)
        # Linear(2, 16) + Linear(16, 8) -> 2 * (32 + 128) = 320 FLOPs/coord
        flops = measure_flops_per_coord(enc, sample_batch_size=8, seed=0)
        assert flops == pytest.approx(320.0)

        from neuralftw import get_model

        sincos = get_model('sincos', device='cpu')
        assert measure_flops_per_coord(sincos, sample_batch_size=8) == 0.0

        rff = get_model('rff3072', device='cpu')
        # 3D xyz * 1536 frequencies * 2 FLOPs/MAC = 9216 FLOPs/coord
        assert measure_flops_per_coord(rff, sample_batch_size=8) == pytest.approx(
            9216.0
        )

        with pytest.raises(ValueError, match='positive int'):
            measure_flops_per_coord(enc, sample_batch_size=0)

    def test_profile_torch_eager_and_compile_in_process(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        compile_calls: list[str] = []

        def _fake_compile(self: nn.Module, *args: Any, **kwargs: Any) -> None:
            compile_calls.append(str(kwargs.get('mode', 'default')))

        monkeypatch.setattr(_TinyMLPEncoder, 'compile', _fake_compile)
        register_model('test-tiny-mlp', _TinyMLPEncoder, overwrite=True)
        try:
            out_csv = tmp_path / 'prof.csv'
            rows = profile_models(
                ['test-tiny-mlp'],
                backends=['torch'],
                device='cpu',
                batch_sizes=(4, 16),
                grid_step_deg=60.0,
                grid_batch_size=8,
                warmup=1,
                iters=3,
                grid_warmup=1,
                grid_iters=2,
                matmul_precision='highest',
                compile_mode='reduce-overhead',
                isolate=True,  # falls back cleanly for in-memory custom factory
                output=out_csv,
                resume=True,
                seed=42,
            )
            # 2 backends x (2 forward batch sizes + 1 grid) = 6 rows
            assert len(rows) == 6
            assert compile_calls == ['reduce-overhead']
            assert out_csv.is_file()

            fwd_16 = next(
                r
                for r in rows
                if r.backend == 'torch-eager'
                and r.mode == 'forward'
                and r.batch_size == 16
            )
            assert fwd_16.status == 'ok'
            assert fwd_16.embed_dim == 8
            assert fwd_16.params == (2 * 16 + 16) + (16 * 8 + 8)
            assert fwd_16.flops_per_coord == pytest.approx(320.0)
            assert fwd_16.mflops_per_coord == pytest.approx(320.0 / 1e6)
            assert fwd_16.mmacs_per_coord == pytest.approx(160.0 / 1e6)
            assert fwd_16.gflops_total == pytest.approx((320.0 * 16) / 1e9)
            assert fwd_16.gmacs_total == pytest.approx((160.0 * 16) / 1e9)
            assert fwd_16.latency_p50_ms is not None
            assert fwd_16.latency_p50_ms > 0.0
            assert fwd_16.throughput_coords_per_s is not None
            assert fwd_16.throughput_coords_per_s > 0.0
            assert fwd_16.achieved_gflops_per_s is not None
            assert fwd_16.static_vram_mib is None
            assert fwd_16.peak_rss_mib is not None
            assert fwd_16.peak_rss_mib > 0.0

            comp_grid = next(
                r for r in rows if r.backend == 'torch-compile' and r.mode == 'grid'
            )
            assert comp_grid.n_coords == 3 * 6  # 60 deg step -> 3 lat x 6 lon
            assert comp_grid.compile_mode == 'reduce-overhead'
            assert comp_grid.compile_time_s is not None
            assert comp_grid.compile_time_s >= 0.0

            # Second run with resume=True skips all existing rows
            rows_again = profile_models(
                ['test-tiny-mlp'],
                backends=['torch'],
                device='cpu',
                batch_sizes=(4, 16),
                grid_step_deg=60.0,
                grid_batch_size=8,
                warmup=1,
                iters=3,
                grid_warmup=1,
                grid_iters=2,
                matmul_precision='highest',
                compile_mode='reduce-overhead',
                isolate=False,
                output=out_csv,
                resume=True,
                seed=42,
            )
            assert rows_again == []

            table = format_profile_table(rows)
            assert 'test-tiny-mlp' in table
            assert 'torch-eager' in table
            assert 'torch-compile' in table
        finally:
            unregister_model('test-tiny-mlp')

    def test_profile_onnx_backend_offline(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_ort(monkeypatch, tmp_path, with_sidecar=True)
        rows = profile_models(
            ['satclip'],
            backends=['onnx-fp32', 'onnx-int8'],
            device='cpu',
            batch_sizes=(8,),
            grid_step_deg=90.0,
            grid_batch_size=8,
            land_only=True,
            warmup=1,
            iters=2,
            grid_warmup=1,
            grid_iters=2,
            isolate=False,
        )
        assert len(rows) == 4
        for row in rows:
            assert row.status == 'ok'
            assert row.ort_version == '1.21.0'
            assert row.ort_providers == 'CPUExecutionProvider'
            assert row.params is None
            assert row.flops_per_coord is None
            assert row.disk_mib == pytest.approx((64 + 128) / 1024.0)
            assert row.matmul_precision == ''

    def test_isolated_subprocess_worker_and_error_recovery(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        out_csv = tmp_path / 'isolated.csv'
        rows = profile_models(
            ['sincos'],
            backends=['torch-eager'],
            device='cpu',
            batch_sizes=(4,),
            grid_step_deg=90.0,
            grid_batch_size=8,
            warmup=1,
            iters=2,
            grid_warmup=0,
            grid_iters=1,
            isolate=True,
            output=out_csv,
        )
        assert len(rows) == 2
        assert {r.mode for r in rows} == {'forward', 'grid'}
        assert all(r.status == 'ok' for r in rows)

        with open(out_csv, encoding='utf-8', newline='') as f:
            reader = list(csv.DictReader(f))
        assert len(reader) == 2
        assert tuple(reader[0].keys()) == PROFILE_CSV_COLUMNS

        # Simulate crashed worker subprocess (SIGKILL -> oom status)
        monkeypatch.setattr(
            subprocess,
            'run',
            lambda *a, **kw: SimpleNamespace(
                returncode=137, stdout='', stderr='Killed'
            ),
        )
        crashed = profile_models(
            ['sincos'],
            backends=['torch-eager'],
            device='cpu',
            batch_sizes=(4,),
            run_grid=False,
            isolate=True,
        )
        assert len(crashed) == 1
        assert crashed[0].status == 'oom'
        assert '137' in crashed[0].error

    def test_error_and_oom_handling_in_process(self) -> None:
        register_model(
            'test-failing-oom',
            _FailingEncoder,
            kwargs={'fail_on_batch': 8, 'oom': True},
            overwrite=True,
        )
        register_model(
            'test-failing-compile',
            _FailingEncoder,
            kwargs={'fail_compile': True},
            overwrite=True,
        )
        try:
            rows_oom = profile_single_backend(
                'test-failing-oom',
                'torch-eager',
                device='cpu',
                batch_sizes=(4, 8),
                run_grid=False,
                warmup=0,
                iters=1,
            )
            assert len(rows_oom) == 2
            assert rows_oom[0].status == 'ok'
            assert rows_oom[1].status == 'oom'
            assert 'out of memory' in rows_oom[1].error.lower()

            rows_compile = profile_single_backend(
                'test-failing-compile',
                'torch-compile',
                device='cpu',
                batch_sizes=(4,),
                run_grid=False,
                warmup=0,
                iters=1,
            )
            assert len(rows_compile) == 1
            assert rows_compile[0].mode == 'compile'
            assert rows_compile[0].status == 'error'
            assert 'inductor compile failed' in rows_compile[0].error

            rows_load = profile_single_backend(
                'does-not-exist-preset',
                'torch-eager',
                device='cpu',
                batch_sizes=(4,),
                run_grid=False,
            )
            assert len(rows_load) == 1
            assert rows_load[0].mode == 'load'
            assert rows_load[0].status == 'error'
        finally:
            unregister_model('test-failing-oom')
            unregister_model('test-failing-compile')

    def test_atomic_csv_schema_upgrade_and_mocked_cuda(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        csv_path = tmp_path / 'upgrade.csv'
        csv_path.write_text('model_name,backend\nold,torch-eager\n', encoding='utf-8')
        sample = ProfileResult(
            model_name='sincos',
            model_target='neuralftw.models.encoders.SinCosLocationEncoder',
            backend='torch-eager',
            mode='forward',
            batch_size=4,
            n_coords=4,
            device='cpu',
            hardware='test-cpu',
        )
        append_profile_rows_atomic(csv_path, [sample.to_row()])
        with open(csv_path, encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]['model_name'] == 'old'
        assert rows[1]['model_name'] == 'sincos'
        assert 'peak_vram_mib' in rows[1]

        # Test hardware detection and mocked CUDA timing/VRAM accounting
        assert isinstance(detect_hardware_name(torch.device('cpu')), str)
        assert 'MPS' in detect_hardware_name(torch.device('mps'))
        monkeypatch.setattr(
            torch.cuda, 'get_device_name', lambda dev: 'NVIDIA RTX PRO 6000 Blackwell'
        )
        assert (
            detect_hardware_name(torch.device('cuda:0'))
            == 'NVIDIA RTX PRO 6000 Blackwell'
        )

    def test_mocked_cuda_torch_and_onnx_vram_timing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        class _FakeCudaEvent:
            def __init__(self, *, enable_timing: bool = False) -> None:
                self.enable_timing = enable_timing

            def record(self) -> None:
                return None

            def elapsed_time(self, other: '_FakeCudaEvent') -> float:
                return 2.5

        monkeypatch.setattr(torch.cuda, 'Event', _FakeCudaEvent)
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda dev=None: None)
        monkeypatch.setattr(
            torch.cuda, 'reset_peak_memory_stats', lambda dev=None: None
        )
        monkeypatch.setattr(
            torch.cuda, 'max_memory_allocated', lambda dev=None: 120 * 1024 * 1024
        )
        monkeypatch.setattr(
            torch.cuda, 'max_memory_reserved', lambda dev=None: 160 * 1024 * 1024
        )

        # PyTorch CUDA forward + grid timing/VRAM accounting
        enc = _TinyMLPEncoder(hidden_dim=16, device='cpu')
        enc.device = torch.device('cuda', 0)
        coords = torch.zeros(16, 2)
        times, comp_s, peak, act, res = prof_mod._time_torch_forward(
            enc, coords, warmup=1, iters=3, compiled=False, static_vram_mib=100.0
        )
        assert times == [2.5, 2.5, 2.5]
        assert comp_s is None
        assert peak == pytest.approx(120.0)
        assert act == pytest.approx(20.0)
        assert res == pytest.approx(160.0)

        # ONNX CUDA mem_get_info delta tracking
        _install_fake_ort(monkeypatch, tmp_path)
        monkeypatch.setattr(prof_mod, '_sync_device', lambda dev: None)
        free_seq = iter([900 * 1024 * 1024, 850 * 1024 * 1024, 840 * 1024 * 1024])
        monkeypatch.setattr(
            torch.cuda,
            'mem_get_info',
            lambda dev=None: (next(free_seq), 1024 * 1024 * 1024),
        )
        onnx_enc = onnx_mod.onnx_encoder(str(tmp_path / 'model.onnx'), device='cpu')
        onnx_enc.device = torch.device('cuda', 0)
        lon = np.zeros(8, dtype=np.float64)
        lat = np.zeros(8, dtype=np.float64)
        o_times, o_peak, o_act, o_res = prof_mod._time_onnx_forward(
            onnx_enc,
            lon,
            lat,
            warmup=1,
            iters=2,
            cuda_free_before=1000 * 1024 * 1024,
            static_vram_mib=100.0,
        )
        assert len(o_times) == 2
        assert o_peak == pytest.approx(160.0)
        assert o_act == pytest.approx(60.0)
        assert o_res is None
        assert prof_mod._onnx_cuda_vram(None, None, None) == (None, None)

        # Compiled CUDA forward (warmup=2 exercises rem_warmup + compiled branch)
        c_times, c_comp, c_peak, c_act, c_res = prof_mod._time_torch_forward(
            enc, coords, warmup=2, iters=2, compiled=True, static_vram_mib=100.0
        )
        assert c_times == [2.5, 2.5]
        assert c_comp is not None
        assert c_peak == pytest.approx(120.0)
        assert c_act == pytest.approx(20.0)
        assert c_res == pytest.approx(160.0)

        # Grid encode on mocked CUDA (both PyTorch and ONNX)
        monkeypatch.setattr(
            torch,
            'as_tensor',
            lambda arr, dtype=None, device=None: torch.tensor(arr, dtype=dtype),
        )
        monkeypatch.setattr(
            torch,
            'zeros',
            lambda shape, dtype=None, device=None: torch.empty(
                shape, dtype=dtype
            ).fill_(0.0),
        )
        enc_grid_t, _, g_peak, g_act, g_res = prof_mod._time_grid_encode(
            enc,
            lon,
            lat,
            grid_batch_size=4,
            warmup=0,
            iters=1,
            is_onnx=False,
            compiled=False,
            cuda_free_before=None,
            static_vram_mib=100.0,
        )
        assert len(enc_grid_t) == 1
        assert g_peak == pytest.approx(120.0)
        assert g_act == pytest.approx(20.0)
        assert g_res == pytest.approx(160.0)

        free_seq_grid = iter([920 * 1024 * 1024, 880 * 1024 * 1024])
        monkeypatch.setattr(
            torch.cuda,
            'mem_get_info',
            lambda dev=None: (next(free_seq_grid), 1024 * 1024 * 1024),
        )
        og_times, _, og_peak, og_act, og_res = prof_mod._time_grid_encode(
            onnx_enc,
            lon,
            lat,
            grid_batch_size=4,
            warmup=0,
            iters=1,
            is_onnx=True,
            compiled=False,
            cuda_free_before=1000 * 1024 * 1024,
            static_vram_mib=80.0,
        )
        assert len(og_times) == 1
        assert og_peak == pytest.approx(120.0)
        assert og_act == pytest.approx(40.0)
        assert og_res is None

        og_none_t, _, og_none_peak, og_none_act, _ = prof_mod._time_grid_encode(
            onnx_enc,
            lon,
            lat,
            grid_batch_size=4,
            warmup=0,
            iters=1,
            is_onnx=True,
            compiled=False,
            cuda_free_before=None,
            static_vram_mib=None,
        )
        assert len(og_none_t) == 1
        assert og_none_peak is None
        assert og_none_act is None

        # Full profile_single_backend on mocked CUDA for both PyTorch and ONNX
        monkeypatch.setattr(
            prof_mod, 'resolve_device', lambda d: torch.device('cuda', 0)
        )
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        monkeypatch.setattr(
            torch.cuda, 'memory_allocated', lambda dev=None: 100 * 1024 * 1024
        )
        monkeypatch.setattr(
            torch.cuda,
            'mem_get_info',
            lambda dev=None: (900 * 1024 * 1024, 1024 * 1024 * 1024),
        )
        monkeypatch.setattr(
            torch.cuda, 'get_device_name', lambda dev=None: 'NVIDIA A100-SXM4-80GB'
        )
        monkeypatch.setattr(
            prof_mod,
            '_load_encoder_for_profile',
            lambda *a, **kw: (enc, 'test.TinyMLP'),
        )
        monkeypatch.setattr(
            prof_mod,
            'measure_flops_per_coord',
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('no flops')),
        )
        cuda_rows = profile_single_backend(
            'tiny',
            'torch-eager',
            device='cuda:0',
            batch_sizes=(4,),
            run_forward=False,
            run_grid=True,
            grid_step_deg=90.0,
            grid_batch_size=4,
            grid_warmup=0,
            grid_iters=1,
            max_batch_cap=16,
        )
        assert len(cuda_rows) == 1
        assert cuda_rows[0].status == 'ok'
        assert cuda_rows[0].flops_per_coord is None
        assert cuda_rows[0].static_vram_mib == pytest.approx(100.0)
        assert cuda_rows[0].max_batch_size == 16
        assert cuda_rows[0].max_batch_hit_cap is True

        monkeypatch.setattr(
            prof_mod,
            '_load_encoder_for_profile',
            lambda *a, **kw: (onnx_enc, 'onnx:model.onnx'),
        )
        cuda_onnx_rows = profile_single_backend(
            'satclip',
            'onnx-fp32',
            device='cuda:0',
            batch_sizes=(4,),
            run_forward=True,
            run_grid=False,
            warmup=0,
            iters=1,
            max_batch_cap=16,
        )
        assert len(cuda_onnx_rows) == 1
        assert cuda_onnx_rows[0].status == 'ok'
        assert cuda_onnx_rows[0].static_vram_mib == pytest.approx(0.0)
        assert cuda_onnx_rows[0].max_batch_size == 16
        assert cuda_onnx_rows[0].max_batch_hit_cap is True
        table_with_max = format_profile_table(cuda_onnx_rows)
        assert '16+' in table_with_max

    def test_probe_max_batch_size_branches(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        class _CappedEncoder(LocationEncoder):
            name = 'capped'
            embed_dim = 4

            def __init__(self, limit: int) -> None:
                super().__init__(device='cpu')
                self.limit = limit

            def forward(
                self,
                coords: Tensor,
                year: Tensor | None = None,
                month: Tensor | None = None,
            ) -> Tensor:
                if coords.shape[0] > self.limit:
                    raise RuntimeError('CUDA out of memory')
                return torch.zeros((coords.shape[0], 4), dtype=torch.float32)

        # Invalid arguments
        with pytest.raises(ValueError, match='start_batch'):
            probe_max_batch_size(_CappedEncoder(10), start_batch=0)

        # Doubling + bisection finds exact bound below cap (compiled=False)
        enc_30 = _CappedEncoder(30)
        max_b, hit_cap = probe_max_batch_size(
            enc_30, start_batch=8, max_batch_cap=128, search_steps=5
        )
        assert max_b == 30
        assert hit_cap is False

        # Exhaust search_steps cleanly without early break
        max_b_step1, hit_step1 = probe_max_batch_size(
            enc_30, start_batch=8, max_batch_cap=128, search_steps=1
        )
        assert max_b_step1 == 24
        assert hit_step1 is False

        # Hit cap cleanly (compiled=True exercises _mark_cudagraph_step)
        max_b_cap, hit_cap_t = probe_max_batch_size(
            _CappedEncoder(100), start_batch=16, max_batch_cap=32, compiled=True
        )
        assert max_b_cap == 32
        assert hit_cap_t is True

        # Start above limit -> halves down then bisects (also exercises mid <= lo break)
        max_b_down, hit_down = probe_max_batch_size(
            _CappedEncoder(3), start_batch=16, max_batch_cap=64, search_steps=6
        )
        assert max_b_down == 3
        assert hit_down is False

        # Fails even at batch size 1 -> returns (0, False)
        assert probe_max_batch_size(
            _CappedEncoder(0), start_batch=4, max_batch_cap=16
        ) == (0, False)

        # Sticky CUDA fault (e.g. ORT 32-bit int Gemm overflow) stops probing cleanly
        class _StickyFaultEncoder(LocationEncoder):
            name = 'sticky'
            embed_dim = 4

            def __init__(self, fault_above: int) -> None:
                super().__init__(device='cpu')
                self.fault_above = fault_above
                self.calls: list[int] = []

            def forward(
                self,
                coords: Tensor,
                year: Tensor | None = None,
                month: Tensor | None = None,
            ) -> Tensor:
                self.calls.append(coords.shape[0])
                if coords.shape[0] > self.fault_above:
                    raise RuntimeError('CUDA failure 700: illegal memory access')
                return torch.zeros((coords.shape[0], 4), dtype=torch.float32)

        # Sticky fault during doubling skips bisection immediately
        sticky_dbl = _StickyFaultEncoder(16)
        assert probe_max_batch_size(
            sticky_dbl, start_batch=8, max_batch_cap=64, search_steps=4
        ) == (16, False)
        assert sticky_dbl.calls == [8, 16, 32]

        # Sticky fault during halving stops immediately without retrying poisoned context
        sticky_half = _StickyFaultEncoder(0)
        assert probe_max_batch_size(
            sticky_half, start_batch=8, max_batch_cap=64, search_steps=4
        ) == (0, False)
        assert sticky_half.calls == [8]

        # Sticky fault during bisection breaks out cleanly
        class _BisectStickyEncoder(LocationEncoder):
            name = 'bisect-sticky'
            embed_dim = 4

            def __init__(self) -> None:
                super().__init__(device='cpu')

            def forward(
                self,
                coords: Tensor,
                year: Tensor | None = None,
                month: Tensor | None = None,
            ) -> Tensor:
                if coords.shape[0] >= 32:
                    raise RuntimeError('CUDA out of memory')
                if coords.shape[0] >= 20:
                    raise RuntimeError('CUBLAS failure 14: internal error')
                return torch.zeros((coords.shape[0], 4), dtype=torch.float32)

        assert probe_max_batch_size(
            _BisectStickyEncoder(), start_batch=8, max_batch_cap=64, search_steps=4
        ) == (16, False)

        # ONNX host RAM budget clamping + /proc/meminfo parsing branches
        meminfo = tmp_path / 'meminfo'
        meminfo.write_text(
            'MemTotal: 16000000 kB\nMemAvailable: 8388608 kB\n', encoding='utf-8'
        )
        monkeypatch.setattr(prof_mod, '_MEMINFO_PATH', str(meminfo))
        assert prof_mod._onnx_host_ram_budget_bytes() == (8388608 * 1024) // 16

        meminfo.write_text('MemTotal: 16000000 kB\n', encoding='utf-8')
        assert (
            prof_mod._onnx_host_ram_budget_bytes()
            == prof_mod._ONNX_HOST_RAM_MAX_BYTES // 4
        )

        meminfo.write_text('MemAvailable: bad\n', encoding='utf-8')
        assert (
            prof_mod._onnx_host_ram_budget_bytes()
            == prof_mod._ONNX_HOST_RAM_MAX_BYTES // 4
        )

        monkeypatch.setattr(prof_mod, '_MEMINFO_PATH', str(tmp_path / 'no_meminfo'))
        assert (
            prof_mod._onnx_host_ram_budget_bytes()
            == prof_mod._ONNX_HOST_RAM_MAX_BYTES // 4
        )

        _install_fake_ort(monkeypatch, tmp_path)
        onnx_enc = onnx_mod.onnx_encoder(str(tmp_path / 'model.onnx'), device='cpu')
        onnx_max, onnx_hit = probe_max_batch_size(
            onnx_enc, start_batch=4, max_batch_cap=16, search_steps=2
        )
        assert onnx_max == 16
        assert onnx_hit is True

    def test_platform_helpers_worker_and_edge_branches(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Linux /proc/cpuinfo branches (found, missing model name, OSError) + darwin + RSS
        cpuinfo = tmp_path / 'cpuinfo'
        cpuinfo.write_text(
            'vendor_id : GenuineIntel\nmodel name : Xeon E5\n', encoding='utf-8'
        )
        monkeypatch.setattr(sys, 'platform', 'linux')
        monkeypatch.setattr(prof_mod, '_CPUINFO_PATH', str(cpuinfo))
        assert detect_hardware_name(torch.device('cpu')) == 'Xeon E5'
        assert detect_hardware_name(torch.device('mps')).startswith('Apple MPS (')
        assert prof_mod._peak_rss_mib() > 0.0

        monkeypatch.setattr(sys, 'platform', 'darwin')
        monkeypatch.setattr(
            prof_mod.subprocess,
            'run',
            lambda *a, **kw: SimpleNamespace(returncode=0, stdout='Apple M5 Pro\n'),
        )
        assert detect_hardware_name(torch.device('cpu')) == 'Apple M5 Pro'
        assert detect_hardware_name(torch.device('mps')) == 'Apple M5 Pro (MPS)'
        assert prof_mod._peak_rss_mib() > 0.0

        monkeypatch.setattr(
            prof_mod.subprocess,
            'run',
            lambda *a, **kw: SimpleNamespace(returncode=1, stdout=''),
        )
        assert isinstance(detect_hardware_name(torch.device('cpu')), str)
        assert detect_hardware_name(torch.device('mps')).startswith('Apple MPS (')

        monkeypatch.setattr(
            prof_mod.subprocess,
            'run',
            lambda *a, **kw: (_ for _ in ()).throw(OSError('no sysctl')),
        )
        assert prof_mod._darwin_cpu_brand() is None

        monkeypatch.setattr(sys, 'platform', 'linux')

        cpuinfo.write_text(
            'vendor_id : GenuineIntel\nmodel name :   \n', encoding='utf-8'
        )
        assert isinstance(detect_hardware_name(torch.device('cpu')), str)

        monkeypatch.setattr(
            'builtins.open',
            lambda *a, **kw: (_ for _ in ()).throw(OSError('perm denied')),
        )
        assert isinstance(detect_hardware_name(torch.device('cpu')), str)
        monkeypatch.undo()

        # Deduplicated shared parameter/buffer bytes + missing ONNX file + no sidecar
        enc = _TinyMLPEncoder(hidden_dim=8)
        enc.register_buffer('shared_alias', enc.fc1.weight.detach(), persistent=False)
        assert prof_mod._measure_param_bytes_mib(enc) > 0.0

        _install_fake_ort(monkeypatch, tmp_path, with_sidecar=False)
        onnx_enc = onnx_mod.onnx_encoder(str(tmp_path / 'model.onnx'), device='cpu')
        assert prof_mod._measure_onnx_disk_mib(onnx_enc) == pytest.approx(64 / 1024.0)
        onnx_enc.model_path = str(tmp_path / 'missing.onnx')
        assert prof_mod._measure_onnx_disk_mib(onnx_enc) is None

        # MPS sync / cleanup + missing cudagraph_mark_step_begin / dynamo.reset
        mps_calls: list[str] = []
        monkeypatch.setattr(torch.mps, 'synchronize', lambda: mps_calls.append('sync'))
        monkeypatch.setattr(torch.mps, 'empty_cache', lambda: mps_calls.append('empty'))
        prof_mod._sync_device(torch.device('mps'))
        prof_mod._cleanup_device(torch.device('mps'))
        assert mps_calls == ['sync', 'sync', 'empty']

        monkeypatch.setattr(torch.mps, 'empty_cache', None)
        prof_mod._cleanup_device(torch.device('mps'))
        monkeypatch.setattr(torch, 'compiler', SimpleNamespace())
        prof_mod._mark_cudagraph_step()

        # Grid failure inside profile_single_backend + dynamo.reset absent
        monkeypatch.setattr(torch, '_dynamo', SimpleNamespace())
        register_model(
            'test-grid-fail',
            _FailingEncoder,
            kwargs={'fail_on_batch': 8, 'oom': False},
            overwrite=True,
        )
        monkeypatch.setattr(_FailingEncoder, 'compile', lambda self, **kw: None)
        try:
            grid_err_rows = profile_single_backend(
                'test-grid-fail',
                'torch-compile',
                device='cpu',
                run_forward=False,
                run_grid=True,
                grid_step_deg=90.0,
                grid_batch_size=8,
                grid_warmup=0,
                grid_iters=1,
            )
            assert len(grid_err_rows) == 1
            assert grid_err_rows[0].mode == 'grid'
            assert grid_err_rows[0].status == 'error'
        finally:
            unregister_model('test-grid-fail')

        # Atomic CSV empty rows no-op, bare filename (no parent dir), and write failure cleanup
        append_profile_rows_atomic(tmp_path / 'noop.csv', [])
        assert not (tmp_path / 'noop.csv').exists()

        monkeypatch.chdir(tmp_path)
        sample_row = ProfileResult(
            model_name='sincos',
            model_target='t',
            backend='torch-eager',
            mode='forward',
            batch_size=4,
            n_coords=4,
            device='cpu',
            hardware='cpu',
        ).to_row()
        append_profile_rows_atomic('bare.csv', [sample_row])
        assert (tmp_path / 'bare.csv').is_file()

        monkeypatch.setattr(
            prof_mod.os,
            'replace',
            lambda *a: (_ for _ in ()).throw(OSError('disk full')),
        )
        with pytest.raises(OSError, match='disk full'):
            prof_mod._write_csv_atomic(
                str(tmp_path / 'fail.csv'), PROFILE_CSV_COLUMNS, [sample_row]
            )
        monkeypatch.undo()

        # Partial resume skips only existing rows; custom_target bypasses in-memory factory check
        assert (
            prof_mod._uses_custom_in_memory_factory(
                'x', 'neuralftw.models.encoders.XYZLocationEncoder'
            )
            is False
        )
        partial_csv = tmp_path / 'partial.csv'
        hw = detect_hardware_name(torch.device('cpu'))
        first_only = profile_models(
            ['sincos'],
            backends=['torch-eager'],
            device='cpu',
            batch_sizes=(4,),
            run_grid=False,
            warmup=0,
            iters=1,
            isolate=False,
            output=partial_csv,
        )
        assert len(first_only) == 1
        assert first_only[0].hardware == hw
        second_partial = profile_models(
            ['sincos'],
            backends=['torch-eager'],
            device='cpu',
            batch_sizes=(4, 8),
            run_grid=False,
            warmup=0,
            iters=1,
            isolate=False,
            output=partial_csv,
            resume=True,
        )
        assert [r.batch_size for r in second_partial] == [8]

        # Grid-only profile_models (run_forward=False)
        grid_only = profile_models(
            ['sincos'],
            backends=['torch-eager'],
            device='cpu',
            run_forward=False,
            run_grid=True,
            grid_step_deg=90.0,
            grid_batch_size=8,
            grid_warmup=0,
            grid_iters=1,
            isolate=False,
        )
        assert len(grid_only) == 1
        assert grid_only[0].mode == 'grid'

        # num_threads bounds PyTorch (restoring prior count), ONNX sessions, and worker env
        _install_fake_ort(monkeypatch, tmp_path)
        prev_threads = torch.get_num_threads()
        thr_onnx_rows = profile_single_backend(
            'satclip',
            'onnx-fp32',
            device='cpu',
            batch_sizes=(4,),
            run_grid=False,
            warmup=0,
            iters=1,
            num_threads=2,
        )
        assert len(thr_onnx_rows) == 1
        assert thr_onnx_rows[0].status == 'ok'
        assert thr_onnx_rows[0].num_threads == 2
        assert torch.get_num_threads() == prev_threads
        monkeypatch.undo()

        thr_iso_rows = profile_models(
            ['sincos'],
            backends=['torch-eager'],
            device='cpu',
            batch_sizes=(4,),
            run_grid=False,
            warmup=0,
            iters=1,
            num_threads=2,
            isolate=True,
        )
        assert len(thr_iso_rows) == 1
        assert thr_iso_rows[0].num_threads == 2

        # Direct in-process _worker_main test
        spec_file = tmp_path / 'spec.json'
        out_file = tmp_path / 'out.json'
        import json

        spec_file.write_text(
            json.dumps(
                {
                    'model_name': 'sincos',
                    'backend': 'torch-eager',
                    'device': 'cpu',
                    'batch_sizes': [4],
                    'run_forward': True,
                    'run_grid': False,
                    'grid_step_deg': 90.0,
                    'grid_batch_size': 8,
                    'land_only': False,
                    'warmup': 0,
                    'iters': 1,
                    'grid_warmup': 0,
                    'grid_iters': 1,
                    'matmul_precision': 'highest',
                    'compile_mode': 'default',
                    'seed': 0,
                }
            ),
            encoding='utf-8',
        )
        assert (
            prof_mod._worker_main(
                ['--worker-spec', str(spec_file), '--worker-out', str(out_file)]
            )
            == 0
        )
        loaded = json.loads(out_file.read_text(encoding='utf-8'))
        assert len(loaded) == 1
        assert loaded[0]['model_name'] == 'sincos'

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match='run_forward or run_grid'):
            profile_models(['sincos'], run_forward=False, run_grid=False)
        with pytest.raises(ValueError, match='batch_sizes'):
            profile_models(['sincos'], batch_sizes=(0,), device='cpu')
        with pytest.raises(ValueError, match='grid_step_deg'):
            profile_models(['sincos'], grid_step_deg=-1.0, device='cpu')
        with pytest.raises(ValueError, match='grid_batch_size'):
            profile_models(['sincos'], grid_batch_size=0, device='cpu')
        with pytest.raises(ValueError, match='warmup'):
            profile_models(['sincos'], warmup=-1, device='cpu')
        with pytest.raises(ValueError, match='grid_warmup'):
            profile_models(['sincos'], grid_iters=0, device='cpu')
        with pytest.raises(ValueError, match='max_batch_cap'):
            profile_models(['sincos'], max_batch_cap=0, device='cpu')
        with pytest.raises(ValueError, match='num_threads'):
            profile_models(['sincos'], num_threads=0, device='cpu')
        with pytest.raises(ValueError, match='num_threads'):
            profile_models(['sincos'], num_threads=True, device='cpu')
        with pytest.raises(ValueError, match='matmul_precision'):
            profile_models(['sincos'], matmul_precision='fp16', device='cpu')
        with pytest.raises(ValueError, match='compile_mode'):
            profile_models(['sincos'], compile_mode='fast', device='cpu')
        with pytest.raises(ValueError, match='No supported'):
            profile_models(['sincos'], backends=['onnx-fp32'], device='cpu')
