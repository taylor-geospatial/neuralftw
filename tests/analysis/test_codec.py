# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

import neuralftw.analysis.codec as codec_mod
import neuralftw.models.onnx as onnx_mod
from neuralftw.analysis.codec import (
    analyze_quantization_drift,
    embedding_quantization_drift,
    geodesic_spline_density,
    linear_cka,
    rate_resolution_metrics,
)
from neuralftw.analysis.variogram import EARTH_RADIUS_KM
from neuralftw.models import LocationEncoder, get_model


class _ConstantEncoder(LocationEncoder):
    name = 'constant'
    embed_dim = 4

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return torch.ones((coords.shape[0], self.embed_dim), dtype=torch.float32)


class _FreqEncoder(LocationEncoder):
    """Smooth black-box sinusoidal encoder with controllable spherical frequency."""

    name = 'freq'
    embed_dim = 6

    def __init__(self, freq: float, *, include_dead_channel: bool = False) -> None:
        super().__init__(device='cpu', batch_size=256)
        self.freq = freq
        self.include_dead_channel = include_dead_channel
        self.saw_year: float | None = None
        self.saw_month: float | None = None

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        if year is not None:
            self.saw_year = float(year[0].item())
        if month is not None:
            self.saw_month = float(month[0].item())
        lon = torch.deg2rad(coords[:, 0])
        lat = torch.deg2rad(coords[:, 1])
        x = torch.cos(lat) * torch.cos(lon)
        y = torch.cos(lat) * torch.sin(lon)
        z = torch.sin(lat)
        feats = torch.stack(
            (
                torch.sin(self.freq * x),
                torch.cos(self.freq * y),
                torch.sin(self.freq * z),
                torch.cos(self.freq * (x + y)),
                torch.sin(self.freq * (y - z)),
                torch.zeros_like(x)
                if self.include_dead_channel
                else torch.cos(self.freq * (z - x)),
            ),
            dim=-1,
        )
        return feats


class _CPWLEncoder(LocationEncoder):
    """Deterministic CPWL MLP supporting ReLU (inplace or not), LeakyReLU, PReLU."""

    name = 'cpwl'
    embed_dim = 4

    def __init__(
        self,
        *,
        inplace: bool = False,
        batch_size: int = 32,
        fail_in_forward: bool = False,
    ) -> None:
        super().__init__(device='cpu', batch_size=batch_size)
        self.fail_in_forward = fail_in_forward
        torch.manual_seed(7)
        self.fc1 = nn.Linear(3, 16)
        self.act1 = nn.ReLU(inplace=inplace)
        self.fc2 = nn.Linear(16, 12)
        self.act2 = nn.LeakyReLU(negative_slope=0.2, inplace=inplace)
        self.fc3 = nn.Linear(12, 8)
        self.act3 = nn.PReLU(num_parameters=8)
        self.fc4 = nn.Linear(8, self.embed_dim)
        # Scale weights so hyperplanes cut densely across the unit sphere.
        with torch.no_grad():
            self.fc1.weight.mul_(5.0)
            self.fc1.bias.uniform_(-2.0, 2.0)
            self.act3.weight.fill_(-0.25)
        self.eval()

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        if self.fail_in_forward:
            raise RuntimeError('forced failure')
        lon = torch.deg2rad(coords[:, 0])
        lat = torch.deg2rad(coords[:, 1])
        xyz = torch.stack(
            (
                torch.cos(lat) * torch.cos(lon),
                torch.cos(lat) * torch.sin(lon),
                torch.sin(lat),
            ),
            dim=-1,
        )
        h = self.act1(self.fc1(xyz))
        h = self.act2(self.fc2(h))
        h = self.act3(self.fc3(h))
        return self.fc4(h)


class _UnusedCPWLEncoder(LocationEncoder):
    """Encoder declaring an nn.ReLU attribute that is never invoked in forward."""

    name = 'unused-cpwl'
    embed_dim = 3

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=128)
        self.unused_relu = nn.ReLU()

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        lon = torch.deg2rad(coords[:, 0])
        lat = torch.deg2rad(coords[:, 1])
        return torch.stack(
            (
                torch.cos(lat) * torch.cos(lon),
                torch.cos(lat) * torch.sin(lon),
                torch.sin(lat),
            ),
            dim=-1,
        )


class _FakeNodeArg:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _FakeQuantSession:
    """Offline fake ORT session producing deterministic precision-dependent drift."""

    def __init__(self, model_path: str, *, embed_dim: int = 16) -> None:
        self.model_path = model_path
        self.embed_dim = embed_dim
        self.noise_scale = _noise_for_filename(Path(model_path).name)

    def get_inputs(self) -> list[_FakeNodeArg]:
        return [_FakeNodeArg('coords', ['batch', 2])]

    def get_outputs(self) -> list[_FakeNodeArg]:
        return [_FakeNodeArg('embedding', ['batch', self.embed_dim])]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        coords = input_feed['coords'].astype(np.float64)
        lon = np.radians(coords[:, 0])
        lat = np.radians(coords[:, 1])
        x = np.cos(lat) * np.cos(lon)
        y = np.cos(lat) * np.sin(lon)
        z = np.sin(lat)
        freqs = np.arange(1, self.embed_dim + 1, dtype=np.float64)[None, :]
        base = np.sin(x[:, None] * freqs + y[:, None] * 0.5) + np.cos(
            z[:, None] * freqs * 0.7
        )
        if self.noise_scale > 0.0:
            rng = np.random.default_rng(1234)
            base = base + rng.normal(0.0, self.noise_scale, size=base.shape)
        return [base.astype(np.float32)]


def _noise_for_filename(filename: str) -> float:
    if 'fp16' in filename:
        return 0.01
    if 'int8' in filename:
        return 0.08
    if 'int4' in filename:
        return 0.35
    return 0.0


def _install_fake_ort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, with_sidecar: bool = False
) -> dict[str, Any]:
    """Install an offline fake onnxruntime and hf_download backed by tmp_path."""
    sizes_bytes = {
        'model.onnx': 1024 * 1024 * 4,
        'model_fp16.onnx': 1024 * 1024 * 2,
        'model_int8.onnx': 1024 * 1024 * 1,
        'model_int4_bs32.onnx': 1024 * 512,
    }
    state: dict[str, Any] = {'threads': [], 'sessions': []}

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0

    def _make_session(
        path: str, sess_options: Any = None, providers: Any = None
    ) -> _FakeQuantSession:
        if sess_options is not None:
            state['threads'].append(sess_options.intra_op_num_threads)
        sess = _FakeQuantSession(path, embed_dim=16)
        state['sessions'].append(path)
        return sess

    fake_ort: Any = ModuleType('onnxruntime')
    fake_ort.__version__ = '1.21.0'
    fake_ort.SessionOptions = _FakeSessionOptions
    fake_ort.InferenceSession = _make_session
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake_ort)

    def _fake_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        base = Path(filename).name
        target = tmp_path / base
        if not target.exists():
            if filename.endswith('.data'):
                n_bytes = 1024 * 1024 * 6 if with_sidecar else 1024 * 1024
            else:
                n_bytes = sizes_bytes.get(base, 1024 * 1024)
            target.write_bytes(b'x' * n_bytes)
        return str(target)

    monkeypatch.setattr(onnx_mod, 'hf_download', _fake_download)
    return state


class TestLinearCKA:
    def test_invariance_orthogonality_and_shapes(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((40, 8))
        q, _ = np.linalg.qr(rng.standard_normal((8, 8)))

        # Identity, rotation, isotropic scaling, and translation invariance (N >= D).
        assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-12)
        assert linear_cka(x, 7.5 * (x @ q) + 100.0) == pytest.approx(1.0, abs=1e-12)

        # Different embedding widths (D_x != D_y) and wide N < D branch for both inputs.
        x_wide = np.hstack([x[:6], np.zeros((6, 12))])  # (6, 20), N < D
        y_wide = np.hstack([x[:6] @ q, np.zeros((6, 4))])  # (6, 12), N < D
        assert linear_cka(x_wide, y_wide) == pytest.approx(1.0, abs=1e-12)
        assert linear_cka(x[:6], y_wide) == pytest.approx(1.0, abs=1e-12)

        # Orthogonal centered matrices yield exact 0.0.
        a = np.array([[-1.0], [-1.0], [1.0], [1.0]])
        b = np.array([[-1.0], [1.0], [-1.0], [1.0]])
        assert linear_cka(a, b) == pytest.approx(0.0, abs=1e-12)

        # Matches explicit centering-matrix Gram HSIC formula on arbitrary widths.
        u = rng.standard_normal((25, 7))
        v = rng.standard_normal((25, 11))
        h = np.eye(25) - np.full((25, 25), 1.0 / 25.0)
        k_mat = h @ (u @ u.T) @ h
        l_mat = h @ (v @ v.T) @ h
        expected_cka = float(
            np.trace(k_mat @ l_mat)
            / math.sqrt(np.trace(k_mat @ k_mat) * np.trace(l_mat @ l_mat))
        )
        assert linear_cka(u, v) == pytest.approx(expected_cka, rel=1e-12, abs=1e-12)

        # PyTorch tensor support.
        t_x = torch.from_numpy(x.astype(np.float32))
        t_y = torch.from_numpy((x @ q).astype(np.float32))
        assert linear_cka(t_x, t_y) == pytest.approx(1.0, abs=1e-6)

    def test_constant_matrices_return_nan(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((10, 4))
        # Constant 0.3 triggers float64 mean cancellation if centered naively.
        const = np.full((10, 4), 0.3)
        zeros = np.zeros((10, 4))
        assert math.isnan(linear_cka(const, x))
        assert math.isnan(linear_cka(x, const))
        assert math.isnan(linear_cka(zeros, zeros))

    def test_validation_errors(self) -> None:
        x = np.ones((4, 2))
        with pytest.raises(ValueError, match='x must be a 2D array'):
            linear_cka(np.ones(4), x)
        with pytest.raises(ValueError, match='y must be a 2D array'):
            linear_cka(x, np.ones((1, 2)))
        with pytest.raises(ValueError, match='1 feature'):
            linear_cka(np.ones((4, 0)), x)
        with pytest.raises(ValueError, match='same number of samples'):
            linear_cka(np.ones((4, 2)), np.ones((5, 2)))


class TestEmbeddingQuantizationDrift:
    def test_exact_identities_and_monotonic_degradation(self) -> None:
        rng = np.random.default_rng(1)
        ref = rng.standard_normal((64, 16))

        identical = embedding_quantization_drift(ref, ref, k=5)
        assert identical['cosine_mean'] == pytest.approx(1.0, abs=1e-12)
        assert identical['cosine_p05'] == pytest.approx(1.0, abs=1e-12)
        assert identical['relative_l2_error'] == pytest.approx(0.0, abs=1e-12)
        assert identical['linear_cka'] == pytest.approx(1.0, abs=1e-12)
        assert identical['knn_overlap_at_k'] == pytest.approx(1.0, abs=1e-12)

        # Positive scaling preserves cosine, CKA, and kNN while relative_l2_error == 1.
        scaled = embedding_quantization_drift(ref, 2.0 * ref, k=5)
        assert scaled['cosine_mean'] == pytest.approx(1.0, abs=1e-12)
        assert scaled['relative_l2_error'] == pytest.approx(1.0, abs=1e-12)
        assert scaled['linear_cka'] == pytest.approx(1.0, abs=1e-12)
        assert scaled['knn_overlap_at_k'] == pytest.approx(1.0, abs=1e-12)

        # Negation flips cosine to -1 and gives relative_l2_error == 2.
        negated = embedding_quantization_drift(ref, -ref, k=5)
        assert negated['cosine_mean'] == pytest.approx(-1.0, abs=1e-12)
        assert negated['cosine_p05'] == pytest.approx(-1.0, abs=1e-12)
        assert negated['relative_l2_error'] == pytest.approx(2.0, abs=1e-12)
        assert negated['linear_cka'] == pytest.approx(1.0, abs=1e-12)
        assert negated['knn_overlap_at_k'] == pytest.approx(1.0, abs=1e-12)

        # Increasing Gaussian noise degrades every fidelity metric monotonically.
        low_noise = embedding_quantization_drift(
            ref, ref + 0.05 * rng.standard_normal(ref.shape), k=10
        )
        high_noise = embedding_quantization_drift(
            ref, ref + 1.0 * rng.standard_normal(ref.shape), k=10
        )
        assert low_noise['cosine_mean'] > high_noise['cosine_mean']
        assert low_noise['cosine_p05'] > high_noise['cosine_p05']
        assert low_noise['relative_l2_error'] < high_noise['relative_l2_error']
        assert low_noise['linear_cka'] > high_noise['linear_cka']
        assert low_noise['knn_overlap_at_k'] > high_noise['knn_overlap_at_k']

    def test_tail_corruption_zero_rows_and_multichunk_knn(self) -> None:
        rng = np.random.default_rng(2)
        ref = rng.standard_normal((520, 4))
        quant = ref.copy()
        # Corrupt 10% of rows by negation so p05 catches the tail while mean stays high.
        quant[:52] = -quant[:52]
        # Set one pair to exact zero to exercise zero-norm guard without NaN.
        ref[519] = 0.0
        quant[519] = 0.0

        drift = embedding_quantization_drift(
            torch.from_numpy(ref.astype(np.float32)),
            torch.from_numpy(quant.astype(np.float32)),
            k=4,
        )
        assert drift['cosine_p05'] == pytest.approx(-1.0, abs=1e-5)
        assert drift['cosine_mean'] > 0.75
        assert math.isfinite(drift['relative_l2_error'])
        assert 0.0 <= drift['knn_overlap_at_k'] <= 1.0

        # Hand-verified exact kNN overlap: 4 of 5 points keep both neighbors, 1 keeps 0.
        line_ref = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
        line_q = np.array([[0.0], [1.0], [9.5], [10.0], [11.0]])
        exact = embedding_quantization_drift(line_ref, line_q, k=2)
        assert exact['knn_overlap_at_k'] == pytest.approx(0.8, abs=1e-12)

    def test_validation_errors(self) -> None:
        a = np.arange(20, dtype=np.float64).reshape(10, 2)
        with pytest.raises(ValueError, match='same shape'):
            embedding_quantization_drift(a, np.ones((10, 3)))
        with pytest.raises(ValueError, match='k must be an int >= 1'):
            embedding_quantization_drift(a, a, k=0)
        with pytest.raises(ValueError, match='k must be an int >= 1'):
            embedding_quantization_drift(a, a, k=True)
        with pytest.raises(ValueError, match='smaller than number of samples'):
            embedding_quantization_drift(a, a, k=10)


class TestAnalyzeQuantizationDrift:
    def test_default_fp32_reference_and_compression_metrics(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        state = _install_fake_ort(monkeypatch, tmp_path)
        rows = analyze_quantization_drift(
            'satclip', n_points=32, k=5, num_threads=2, seed=3
        )
        assert [row['precision'] for row in rows] == ['fp16', 'int8', 'int4']
        assert all(row['model_name'] == 'satclip' for row in rows)
        assert all(row['ref_precision'] == 'fp32' for row in rows)
        assert state['threads'] == [2, 2, 2, 2]

        # Exact disk sizes: fp32=4 MiB, fp16=2 MiB (2x), int8=1 MiB (4x), int4=0.5 MiB (8x).
        assert rows[0]['ref_disk_mib'] == pytest.approx(4.0)
        assert [row['disk_mib'] for row in rows] == pytest.approx([2.0, 1.0, 0.5])
        assert [row['compression_ratio'] for row in rows] == pytest.approx(
            [2.0, 4.0, 8.0]
        )

        # Drift increases monotonically with lower bit-width.
        assert rows[0]['cosine_mean'] > rows[1]['cosine_mean'] > rows[2]['cosine_mean']
        assert (
            rows[0]['relative_l2_error']
            < rows[1]['relative_l2_error']
            < rows[2]['relative_l2_error']
        )
        assert rows[0]['linear_cka'] > rows[1]['linear_cka'] > rows[2]['linear_cka']
        assert (
            rows[0]['knn_overlap_at_k']
            >= rows[1]['knn_overlap_at_k']
            >= rows[2]['knn_overlap_at_k']
        )

    def test_mind_non_fp32_default_reference_and_sidecar_disk_size(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_ort(monkeypatch, tmp_path, with_sidecar=True)

        # 'mind' has only ('int8', 'int4'), so ref_precision defaults to 'int8'.
        mind_rows = analyze_quantization_drift('mind', n_points=24, k=4, seed=1)
        assert len(mind_rows) == 1
        assert mind_rows[0]['ref_precision'] == 'int8'
        assert mind_rows[0]['precision'] == 'int4'
        assert mind_rows[0]['compression_ratio'] == pytest.approx(2.0)

        # 'nerf-earth' fp32 and fp16 include .onnx.data sidecars (+6 MiB each).
        ne_rows = analyze_quantization_drift(
            'nerf-earth', precisions=('fp16', 'int8'), n_points=24, k=4, seed=1
        )
        assert ne_rows[0]['ref_disk_mib'] == pytest.approx(10.0)
        assert ne_rows[0]['disk_mib'] == pytest.approx(8.0)
        assert ne_rows[0]['compression_ratio'] == pytest.approx(10.0 / 8.0)
        assert ne_rows[1]['disk_mib'] == pytest.approx(1.0)
        assert ne_rows[1]['compression_ratio'] == pytest.approx(10.0)

    def test_explicit_precisions_dedup_self_ref_and_empty_targets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        state = _install_fake_ort(monkeypatch, tmp_path)

        # 'terranova' only has 'fp32', so default target list is empty.
        assert analyze_quantization_drift('terranova', n_points=16, k=3) == []
        assert state['sessions'] == []

        # Explicit empty precisions also returns early.
        assert (
            analyze_quantization_drift('satclip', precisions=(), n_points=16, k=3) == []
        )

        # Explicit precisions with duplicate and self-reference reuses reference model.
        rows = analyze_quantization_drift(
            'satclip',
            ref_precision='fp16',
            precisions=('fp16', 'int8', 'int8'),
            n_points=20,
            k=4,
        )
        assert [row['precision'] for row in rows] == ['fp16', 'int8']
        assert len(state['sessions']) == 2
        assert rows[0]['compression_ratio'] == pytest.approx(1.0)
        assert rows[0]['cosine_mean'] == pytest.approx(1.0)
        assert rows[0]['relative_l2_error'] == pytest.approx(0.0)

    def test_missing_model_path_yields_none_disk_metrics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fake_get_model(name: str, *, backend: str = 'torch', **kwargs: Any) -> Any:
            return SimpleNamespace(
                model_path='/nonexistent/path/model.onnx',
                encode=lambda lon, lat: np.column_stack([lon, lat]).astype(np.float32),
            )

        monkeypatch.setattr(codec_mod, 'get_model', _fake_get_model)
        rows = analyze_quantization_drift(
            'satclip', precisions=('int8',), n_points=16, k=3
        )
        assert len(rows) == 1
        assert rows[0]['ref_disk_mib'] is None
        assert rows[0]['disk_mib'] is None
        assert rows[0]['compression_ratio'] is None

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match='does not have an ONNX export'):
            analyze_quantization_drift('xyz')
        with pytest.raises(ValueError, match='n_points must be an int >= 2'):
            analyze_quantization_drift('satclip', n_points=1)
        with pytest.raises(ValueError, match='smaller than n_points'):
            analyze_quantization_drift('satclip', n_points=10, k=10)
        with pytest.raises(ValueError, match='ref_precision'):
            analyze_quantization_drift('mind', ref_precision='fp32')
        with pytest.raises(ValueError, match='not available for ONNX preset'):
            analyze_quantization_drift('terranova', precisions=('int8',))


class TestRateResolutionMetrics:
    def test_exact_formulas_and_optional_none_handling(self) -> None:
        res = rate_resolution_metrics(
            2.0, l_95=39, half_sill_km=500.0, downstream_score=0.8
        )
        expected_bits = 2.0 * 1024.0 * 1024.0 * 8.0
        expected_cells = (4.0 * math.pi * EARTH_RADIUS_KM**2) / (math.pi * 500.0**2)
        assert res['disk_mib'] == pytest.approx(2.0)
        assert res['total_bits'] == pytest.approx(expected_bits)
        assert res['bits_per_harmonic_dof'] == pytest.approx(expected_bits / 1600.0)
        assert res['bits_per_resolved_cell'] == pytest.approx(
            expected_bits / expected_cells
        )
        assert res['score_per_mib'] == pytest.approx(0.4)

        # Negative downstream score (e.g. negative R2) is preserved.
        neg = rate_resolution_metrics(4.0, downstream_score=-0.2)
        assert neg['bits_per_harmonic_dof'] is None
        assert neg['bits_per_resolved_cell'] is None
        assert neg['score_per_mib'] == pytest.approx(-0.05)

        # Non-positive or non-finite resolution inputs map cleanly to None.
        degen = rate_resolution_metrics(
            1.0, l_95=0, half_sill_km=float('nan'), downstream_score=None
        )
        assert degen['bits_per_harmonic_dof'] is None
        assert degen['bits_per_resolved_cell'] is None
        assert degen['score_per_mib'] is None

        degen_neg = rate_resolution_metrics(1.0, l_95=-2, half_sill_km=0.0)
        assert degen_neg['bits_per_harmonic_dof'] is None
        assert degen_neg['bits_per_resolved_cell'] is None

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match='disk_mib must be finite and positive'):
            rate_resolution_metrics(0.0)
        with pytest.raises(ValueError, match='disk_mib must be finite and positive'):
            rate_resolution_metrics(-1.5)
        with pytest.raises(ValueError, match='disk_mib must be finite and positive'):
            rate_resolution_metrics(float('inf'))
        with pytest.raises(ValueError, match='disk_mib must be finite and positive'):
            rate_resolution_metrics(float('nan'))


class TestGeodesicSplineDensity:
    def test_xyz_analytical_total_variation_and_non_cpwl_fields(self) -> None:
        enc = get_model('xyz', device='cpu')
        res = geodesic_spline_density(
            enc, n_transects=6, steps_per_transect=256, arc_km=2000.0, seed=0
        )
        assert res['n_cpwl_modules'] == 0
        assert res['relu_transitions_per_1000km'] is None
        # Unit-sphere path length per 1000 km is 1000 / EARTH_RADIUS_KM.
        expected_tv = 1000.0 / EARTH_RADIUS_KM
        assert res['total_variation_per_1000km'] == pytest.approx(expected_tv, rel=1e-3)
        assert isinstance(res['turning_points_per_1000km'], float)
        assert res['turning_points_per_1000km'] >= 0.0

    def test_frequency_ordering_constant_and_temporal_forwarding(self) -> None:
        low = _FreqEncoder(freq=2.0)
        high = _FreqEncoder(freq=20.0)
        high_with_dead = _FreqEncoder(freq=20.0, include_dead_channel=True)

        res_low = geodesic_spline_density(
            low, n_transects=4, steps_per_transect=128, arc_km=2000.0, seed=5
        )
        res_high = geodesic_spline_density(
            high,
            n_transects=4,
            steps_per_transect=128,
            arc_km=2000.0,
            year=2021,
            month=7,
            seed=5,
        )
        res_dead = geodesic_spline_density(
            high_with_dead, n_transects=4, steps_per_transect=128, arc_km=2000.0, seed=5
        )

        assert isinstance(res_high['turning_points_per_1000km'], float)
        assert isinstance(res_low['turning_points_per_1000km'], float)
        assert isinstance(res_high['total_variation_per_1000km'], float)
        assert isinstance(res_low['total_variation_per_1000km'], float)
        assert isinstance(res_dead['turning_points_per_1000km'], float)

        assert (
            res_high['turning_points_per_1000km'] > res_low['turning_points_per_1000km']
        )
        assert (
            res_high['total_variation_per_1000km']
            > res_low['total_variation_per_1000km']
        )
        assert high.saw_year == pytest.approx(2021.0)
        assert high.saw_month == pytest.approx(7.0)
        # Dead constant channel is excluded from the active-channel turning-point mean.
        assert (
            res_dead['turning_points_per_1000km'] > res_low['turning_points_per_1000km']
        )

        # Constant encoder yields zero turning points and zero path variation.
        const_res = geodesic_spline_density(
            _ConstantEncoder(), n_transects=3, steps_per_transect=32, arc_km=1000.0
        )
        assert const_res['n_cpwl_modules'] == 0
        assert const_res['relu_transitions_per_1000km'] is None
        assert const_res['turning_points_per_1000km'] == pytest.approx(0.0)
        assert const_res['total_variation_per_1000km'] == pytest.approx(0.0)

    def test_cpwl_hooks_inplace_equivalence_cleanup_and_unused_module(self) -> None:
        enc_oop = _CPWLEncoder(inplace=False, batch_size=25)
        enc_inp = _CPWLEncoder(inplace=True, batch_size=25)

        res_oop = geodesic_spline_density(
            enc_oop, n_transects=4, steps_per_transect=64, arc_km=1500.0, seed=9
        )
        res_inp = geodesic_spline_density(
            enc_inp, n_transects=4, steps_per_transect=64, arc_km=1500.0, seed=9
        )
        assert res_oop['n_cpwl_modules'] == 3
        assert res_inp['n_cpwl_modules'] == 3
        assert res_oop['relu_transitions_per_1000km'] is not None
        assert res_oop['relu_transitions_per_1000km'] > 0.0
        assert res_inp['relu_transitions_per_1000km'] == pytest.approx(
            res_oop['relu_transitions_per_1000km'], abs=1e-12
        )

        # Forward pre-hooks are always removed after execution.
        assert len(enc_oop._forward_pre_hooks) == 0
        assert len(enc_oop.act1._forward_pre_hooks) == 0
        assert len(enc_oop.act2._forward_pre_hooks) == 0
        assert len(enc_oop.act3._forward_pre_hooks) == 0

        # Hooks are also removed when forward raises an exception.
        enc_fail = _CPWLEncoder(fail_in_forward=True)
        with pytest.raises(RuntimeError, match='forced failure'):
            geodesic_spline_density(
                enc_fail, n_transects=2, steps_per_transect=16, arc_km=500.0
            )
        assert len(enc_fail._forward_pre_hooks) == 0
        assert len(enc_fail.act1._forward_pre_hooks) == 0

        # Unused CPWL module yields 0.0 transitions rather than crashing.
        unused = _UnusedCPWLEncoder()
        res_unused = geodesic_spline_density(
            unused, n_transects=2, steps_per_transect=32, arc_km=1000.0
        )
        assert res_unused['n_cpwl_modules'] == 1
        assert res_unused['relu_transitions_per_1000km'] == pytest.approx(0.0)

    def test_onnx_black_box_encoder(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install_fake_ort(monkeypatch, tmp_path)
        onnx_enc = get_model('satclip', backend='onnx', precision='fp32')
        res = geodesic_spline_density(
            onnx_enc, n_transects=3, steps_per_transect=64, arc_km=2000.0, seed=0
        )
        assert res['n_cpwl_modules'] == 0
        assert res['relu_transitions_per_1000km'] is None
        assert isinstance(res['turning_points_per_1000km'], float)
        assert isinstance(res['total_variation_per_1000km'], float)
        assert res['turning_points_per_1000km'] > 0.0
        assert res['total_variation_per_1000km'] > 0.0

    def test_validation_errors(self) -> None:
        enc = _ConstantEncoder()
        with pytest.raises(ValueError, match='n_transects'):
            geodesic_spline_density(enc, n_transects=0)
        with pytest.raises(ValueError, match='n_transects'):
            geodesic_spline_density(enc, n_transects=True)
        with pytest.raises(ValueError, match='steps_per_transect'):
            geodesic_spline_density(enc, steps_per_transect=2)
        with pytest.raises(ValueError, match='arc_km'):
            geodesic_spline_density(enc, arc_km=0.0)
        with pytest.raises(ValueError, match='arc_km'):
            geodesic_spline_density(enc, arc_km=float('nan'))


def test_module_exports() -> None:
    import neuralftw.analysis as analysis_mod

    assert codec_mod.__all__ == (
        'analyze_quantization_drift',
        'embedding_quantization_drift',
        'geodesic_spline_density',
        'linear_cka',
        'rate_resolution_metrics',
    )
    for name in codec_mod.__all__:
        assert name in analysis_mod.__all__
        assert getattr(analysis_mod, name) is getattr(codec_mod, name)
