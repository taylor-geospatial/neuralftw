# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import math
import warnings
from typing import Any, cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from scipy.special import sph_harm_y
from torch import Tensor, nn

from neuralftw.analysis.intrinsic_dim import participation_ratio
from neuralftw.analysis.spectral import (
    alpha_req,
    analyze_spectral_and_locality,
    effective_rank,
    hyperspherical_uniformity,
    spatial_locality_metrics,
    spherical_harmonic_power_spectrum,
    weight_stable_rank,
)
from neuralftw.analysis.variogram import EARTH_RADIUS_KM, sample_sphere_points
from neuralftw.models import LocationEncoder, get_model


class _PureHarmonicEncoder(LocationEncoder):
    """Encoder emitting exact real spherical harmonic components."""

    name = 'pure_harmonic'
    embed_dim = 1

    def __init__(self, degree: int, order: int, *, imag: bool = False) -> None:
        super().__init__(device='cpu', batch_size=4096)
        self.degree = degree
        self.order = order
        self.imag = imag

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        lon_r = np.radians(coords[:, 0].detach().cpu().numpy().astype(np.float64))
        lat_r = np.radians(coords[:, 1].detach().cpu().numpy().astype(np.float64))
        theta = 0.5 * np.pi - lat_r
        phi = np.mod(lon_r, 2.0 * np.pi)
        ylm = sph_harm_y(self.degree, self.order, theta, phi)
        if self.order == 0:
            vals = np.real(ylm)
        elif self.imag:
            vals = np.sqrt(2.0) * np.imag(ylm)
        else:
            vals = np.sqrt(2.0) * np.real(ylm)
        return torch.from_numpy(vals.astype(np.float32)[:, None])


class _SyntheticSpectrumEncoder(LocationEncoder):
    """Encoder emitting zonal harmonics weighted to achieve target C_l values."""

    name = 'synthetic_spectrum'

    def __init__(self, target_power: NDArray[np.float64]) -> None:
        super().__init__(device='cpu', batch_size=4096)
        self.target_power = target_power
        self.embed_dim = int(target_power.shape[0])

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        lat_r = np.radians(coords[:, 1].detach().cpu().numpy().astype(np.float64))
        theta = 0.5 * np.pi - lat_r
        n_pts = theta.shape[0]
        out = np.zeros((n_pts, self.embed_dim), dtype=np.float64)
        for degree, c_l in enumerate(self.target_power):
            if c_l > 0.0:
                amp = math.sqrt((2.0 * degree + 1.0) * float(c_l))
                out[:, degree] = amp * np.real(sph_harm_y(degree, 0, theta, 0.0))
        return torch.from_numpy(out.astype(np.float32))


class _ConstantEncoder(LocationEncoder):
    name = 'constant'
    embed_dim = 3

    def __init__(self, value: float = 1.0) -> None:
        super().__init__(device='cpu', batch_size=4096)
        self.value = value

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return torch.full(
            (coords.shape[0], self.embed_dim), self.value, dtype=torch.float32
        )


class _ScaledXYZEncoder(LocationEncoder):
    """XYZ encoder scaled by latitude-dependent norm to exercise normalize=True."""

    name = 'scaled_xyz'
    embed_dim = 3

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        lon_r = torch.deg2rad(coords[:, 0])
        lat_r = torch.deg2rad(coords[:, 1])
        cos_lat = torch.cos(lat_r)
        xyz = torch.stack(
            (cos_lat * torch.cos(lon_r), cos_lat * torch.sin(lon_r), torch.sin(lat_r)),
            dim=-1,
        )
        scale = 1.0 + 3.0 * torch.cos(3.0 * lat_r).unsqueeze(-1) ** 2
        return (xyz * scale).to(dtype=torch.float32)


class _RecordingMLPEncoder(LocationEncoder):
    """Learnable MLP encoder recording year/month inputs for end-to-end tests."""

    name = 'recording_mlp'
    embed_dim = 8

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=512)
        gen = torch.Generator().manual_seed(0)
        self.fc1 = nn.Linear(3, 16)
        self.fc2 = nn.Linear(16, 8)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(16, 3, generator=gen))
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(torch.randn(8, 16, generator=gen))
            self.fc2.bias.zero_()
        self.saw_year = False
        self.saw_month = False

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        if year is not None:
            self.saw_year = True
        if month is not None:
            self.saw_month = True
        lon_r = torch.deg2rad(coords[:, 0])
        lat_r = torch.deg2rad(coords[:, 1])
        cos_lat = torch.cos(lat_r)
        xyz = torch.stack(
            (cos_lat * torch.cos(lon_r), cos_lat * torch.sin(lon_r), torch.sin(lat_r)),
            dim=-1,
        )
        return self.fc2(torch.tanh(self.fc1(xyz))).to(dtype=torch.float32)


class _DuckTypedEncoder:
    """Minimal non-nn.Module encoder implementing only ``encode``."""

    def encode(
        self,
        lon: NDArray[np.floating[Any]],
        lat: NDArray[np.floating[Any]],
        year: NDArray[np.floating[Any]] | None = None,
        month: NDArray[np.floating[Any]] | None = None,
    ) -> NDArray[np.float32]:
        rlon = np.radians(lon)
        rlat = np.radians(lat)
        cos_lat = np.cos(rlat)
        return np.column_stack(
            (cos_lat * np.cos(rlon), cos_lat * np.sin(rlon), np.sin(rlat))
        ).astype(np.float32)


class _BadRowCountEncoder:
    """Malformed encoder returning a mismatched number of rows."""

    def encode(
        self,
        lon: NDArray[np.floating[Any]],
        lat: NDArray[np.floating[Any]],
        year: NDArray[np.floating[Any]] | None = None,
        month: NDArray[np.floating[Any]] | None = None,
    ) -> NDArray[np.float32]:
        return np.ones((2, 3), dtype=np.float32)


def _make_spectrum_matrix(
    eigvals: NDArray[np.float64], n_samples: int, n_features: int, seed: int = 0
) -> NDArray[np.float64]:
    """Construct a centered matrix whose sample covariance has exact *eigvals*."""
    rng = np.random.default_rng(seed)
    rank = eigvals.shape[0]
    raw_u = rng.standard_normal((n_samples, rank))
    raw_u -= raw_u.mean(axis=0, keepdims=True)
    u, _ = np.linalg.qr(raw_u)
    q, _ = np.linalg.qr(rng.standard_normal((n_features, n_features)))
    v = q[:, :rank]
    # Sample covariance (X^T X) / N = V diag(eigvals) V^T.
    scales = np.sqrt(float(n_samples) * eigvals)
    return (u * scales[None, :]) @ v.T


class TestSphericalHarmonicPowerSpectrum:
    @pytest.mark.parametrize(
        ('degree', 'order', 'imag'),
        [(5, 0, False), (7, 3, False), (9, 6, True), (12, 12, False)],
    )
    def test_pure_spherical_harmonic_orthogonality(
        self, degree: int, order: int, imag: bool
    ) -> None:
        enc = _PureHarmonicEncoder(degree, order, imag=imag)
        res = spherical_harmonic_power_spectrum(enc, lmax=12)

        degrees = res['degrees']
        power = res['power']
        assert degrees.dtype == np.int64
        np.testing.assert_array_equal(degrees, np.arange(13, dtype=np.int64))
        assert power.dtype == np.float64
        assert power.shape == (13,)

        # Unit-norm harmonic has E_L = (2L + 1) * C_L == 1 and zero leakage elsewhere.
        assert power[degree] * (2 * degree + 1) == pytest.approx(1.0, rel=1e-5)
        off_target = np.delete(power, degree)
        assert float(np.max(off_target)) < 1e-12

        assert res['l_90'] == degree
        assert res['l_95'] == degree
        assert res['l_99'] == degree
        assert isinstance(res['l_95'], int)
        assert res['nyquist_km_95'] == pytest.approx(
            math.pi * EARTH_RADIUS_KM / degree, rel=1e-12
        )
        assert math.isnan(res['spectral_decay_slope'])
        assert res['spectral_entropy'] == pytest.approx(0.0, abs=1e-10)

    def test_synthetic_power_law_and_flat_white_spectrum(self) -> None:
        lmax = 16
        beta = 2.5
        target = np.zeros(lmax + 1, dtype=np.float64)
        target[1:] = np.arange(1, lmax + 1, dtype=np.float64) ** (-beta)
        enc_pl = _SyntheticSpectrumEncoder(target)
        res_pl = spherical_harmonic_power_spectrum(enc_pl, lmax=lmax)
        np.testing.assert_allclose(res_pl['power'][1:], target[1:], rtol=1e-4)
        assert res_pl['spectral_decay_slope'] == pytest.approx(beta, rel=1e-4)
        assert 0.0 < res_pl['spectral_entropy'] < 1.0
        assert 1 <= res_pl['l_90'] <= res_pl['l_95'] <= res_pl['l_99'] <= lmax

        # Flat spectrum C_l == 1 for all l = 0..lmax -> entropy == 1, decay slope == 0.
        enc_flat = _SyntheticSpectrumEncoder(np.ones(lmax + 1, dtype=np.float64))
        res_flat = spherical_harmonic_power_spectrum(enc_flat, lmax=lmax)
        assert res_flat['spectral_entropy'] == pytest.approx(1.0, rel=1e-5)
        assert res_flat['spectral_decay_slope'] == pytest.approx(0.0, abs=1e-4)
        assert res_flat['captured_energy_fraction'] == pytest.approx(1.0, rel=1e-4)

        # Adding a huge DC offset leaves non-DC spectral_entropy and decay_slope invariant.
        target_dc = target.copy()
        target_dc[0] = 1e6
        res_dc = spherical_harmonic_power_spectrum(
            _SyntheticSpectrumEncoder(target_dc), lmax=lmax
        )
        assert res_dc['spectral_entropy'] == pytest.approx(
            res_pl['spectral_entropy'], rel=1e-4
        )
        assert res_dc['spectral_decay_slope'] == pytest.approx(beta, rel=1e-4)

        # Tiny float32 noise tail above cutoff L is ignored by spectral_decay_slope.
        target_noisy_tail = np.zeros(lmax + 1, dtype=np.float64)
        target_noisy_tail[1:9] = np.arange(1, 9, dtype=np.float64) ** (-1.5)
        target_noisy_tail[9:] = 1e-10
        res_tail = spherical_harmonic_power_spectrum(
            _SyntheticSpectrumEncoder(target_noisy_tail), lmax=lmax
        )
        assert res_tail['spectral_decay_slope'] == pytest.approx(1.5, rel=1e-3)

        # lmax == 1 returns 0.0 entropy (not nan from 0 / log(1)); oversample=2 detects
        # out-of-band energy via captured_energy_fraction < 1.
        xyz = get_model('xyz', device='cpu')
        res_l1 = spherical_harmonic_power_spectrum(xyz, lmax=1)
        assert res_l1['spectral_entropy'] == pytest.approx(0.0)
        assert res_l1['captured_energy_fraction'] == pytest.approx(1.0, rel=1e-4)

        high_harm = _PureHarmonicEncoder(degree=6, order=2)
        res_os = spherical_harmonic_power_spectrum(high_harm, lmax=4, oversample=2)
        assert res_os['l_95'] == 0
        assert res_os['captured_energy_fraction'] == pytest.approx(0.0)

        # Mixed in-band (l=2) + out-of-band (l=6) yields captured_energy_fraction ~ 0.5.
        mixed_power = np.zeros(7, dtype=np.float64)
        mixed_power[2] = 1.0 / 5.0
        mixed_power[6] = 1.0 / 13.0
        res_mix = spherical_harmonic_power_spectrum(
            _SyntheticSpectrumEncoder(mixed_power), lmax=4, oversample=2
        )
        assert res_mix['captured_energy_fraction'] == pytest.approx(0.5, rel=1e-3)

    def test_constant_and_zero_encoders(self) -> None:
        res_const = spherical_harmonic_power_spectrum(_ConstantEncoder(2.0), lmax=6)
        assert res_const['l_90'] == 0
        assert res_const['l_95'] == 0
        assert res_const['l_99'] == 0
        assert math.isnan(res_const['nyquist_km_95'])
        assert math.isnan(res_const['spectral_decay_slope'])
        assert math.isnan(res_const['spectral_entropy'])
        assert math.isnan(res_const['captured_energy_fraction'])

        res_zero = spherical_harmonic_power_spectrum(_ConstantEncoder(0.0), lmax=6)
        assert res_zero['l_90'] == 0
        assert res_zero['l_95'] == 0
        assert res_zero['l_99'] == 0
        assert math.isnan(res_zero['nyquist_km_95'])
        assert math.isnan(res_zero['spectral_decay_slope'])
        assert math.isnan(res_zero['spectral_entropy'])
        assert math.isnan(res_zero['captured_energy_fraction'])

    def test_builtin_encoders_and_normalize_and_temporal(self) -> None:
        xyz = get_model('xyz', device='cpu')
        sincos = get_model('sincos', device='cpu')
        sh40 = get_model('sh40', device='cpu')

        res_xyz = spherical_harmonic_power_spectrum(xyz, lmax=8)
        assert res_xyz['l_90'] == 1
        assert res_xyz['l_95'] == 1
        assert res_xyz['l_99'] == 1
        assert res_xyz['nyquist_km_95'] == pytest.approx(math.pi * EARTH_RADIUS_KM)

        res_sincos = spherical_harmonic_power_spectrum(sincos, lmax=16)
        res_sh40 = spherical_harmonic_power_spectrum(sh40, lmax=16)
        assert res_sh40['l_95'] > res_sincos['l_95']
        assert res_sh40['nyquist_km_95'] < res_sincos['nyquist_km_95']
        assert res_sh40['spectral_entropy'] > res_sincos['spectral_entropy']
        assert res_sincos['spectral_decay_slope'] > res_sh40['spectral_decay_slope']

        # normalize=True removes amplitude modulation and restores pure l=1 xyz spectrum.
        scaled = _ScaledXYZEncoder()
        res_raw = spherical_harmonic_power_spectrum(scaled, lmax=10, normalize=False)
        res_norm = spherical_harmonic_power_spectrum(scaled, lmax=10, normalize=True)
        assert res_raw['l_95'] > 1
        assert res_norm['l_95'] == 1

        # Temporal scalar arguments broadcast cleanly.
        rec = _RecordingMLPEncoder()
        res_rec = spherical_harmonic_power_spectrum(rec, lmax=6, year=2022, month=7)
        assert rec.saw_year
        assert rec.saw_month
        assert res_rec['l_95'] >= 1

    def test_validation_errors(self) -> None:
        xyz = get_model('xyz', device='cpu')
        with pytest.raises(ValueError, match='lmax must be an integer >= 1'):
            spherical_harmonic_power_spectrum(xyz, lmax=0)
        with pytest.raises(ValueError, match='oversample must be an integer >= 1'):
            spherical_harmonic_power_spectrum(xyz, lmax=4, oversample=0)
        with pytest.raises(ValueError, match='quadrature points'):
            spherical_harmonic_power_spectrum(
                cast(LocationEncoder, _BadRowCountEncoder()), lmax=4
            )
        with pytest.raises(ValueError, match='finite values'):
            spherical_harmonic_power_spectrum(_ConstantEncoder(float('nan')), lmax=2)


class TestAlphaReQ:
    def test_exact_power_law_tall_wide_and_tensor(self) -> None:
        ranks = np.arange(1, 13, dtype=np.float64)
        eigvals = 5.0 * (ranks ** (-2.25))

        x_tall = _make_spectrum_matrix(eigvals, n_samples=64, n_features=12, seed=0)
        assert alpha_req(x_tall) == pytest.approx(2.25, rel=1e-10)
        # Scale (including extreme scales) and rotation invariance.
        q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((12, 12)))
        assert alpha_req(3.7 * x_tall @ q) == pytest.approx(2.25, rel=1e-10)
        assert alpha_req(1e200 * x_tall) == pytest.approx(2.25, rel=1e-10)
        assert alpha_req(1e-200 * x_tall) == pytest.approx(2.25, rel=1e-10)

        # Wide matrix (N < D) with zero null dimensions embedded in higher D.
        x_wide = _make_spectrum_matrix(eigvals[:6], n_samples=10, n_features=20, seed=2)
        assert alpha_req(x_wide) == pytest.approx(2.25, rel=1e-10)

        # PyTorch tensor input (float32).
        t_tall = torch.from_numpy(x_tall.astype(np.float32))
        assert alpha_req(t_tall) == pytest.approx(2.25, rel=1e-4)

        # Rank-bottleneck noise tail (12 signal ranks + 20 float32-noise ranks):
        # default variance_threshold=0.999 ignores the cliff, while None includes it.
        signal = np.arange(1, 13, dtype=np.float64) ** (-1.0)
        noise = np.full(20, 1e-10, dtype=np.float64)
        x_cliff = _make_spectrum_matrix(
            np.concatenate([signal, noise]), n_samples=64, n_features=32, seed=4
        )
        assert alpha_req(x_cliff) == pytest.approx(1.0, rel=1e-8)
        assert alpha_req(x_cliff, variance_threshold=None) > 5.0

    def test_min_rank_and_max_rank_slicing(self) -> None:
        # Piecewise power law: ranks 1..4 decay with alpha=1.0, ranks 5..10 with alpha=3.0.
        r1 = np.arange(1, 5, dtype=np.float64)
        r2 = np.arange(5, 11, dtype=np.float64)
        ev1 = r1 ** (-1.0)
        ev2 = (4.0 ** (-1.0)) * ((r2 / 4.0) ** (-3.0))
        eigvals = np.concatenate([ev1, ev2])
        x = _make_spectrum_matrix(eigvals, n_samples=64, n_features=12, seed=3)

        assert alpha_req(x, min_rank=1, max_rank=4) == pytest.approx(1.0, rel=1e-10)
        assert alpha_req(x, min_rank=5, max_rank=10) == pytest.approx(3.0, rel=1e-10)

    def test_degenerate_and_validation_errors(self) -> None:
        assert math.isnan(alpha_req(np.ones((10, 4))))
        assert math.isnan(alpha_req(np.full((10, 4), 0.3)))
        assert math.isnan(alpha_req(np.zeros((10, 4))))

        # Rank-1 matrix has only 1 positive eigenvalue -> nan.
        rank1 = np.outer(np.arange(10, dtype=np.float64), np.array([1.0, 2.0, -1.0]))
        assert math.isnan(alpha_req(rank1))

        # Rank range beyond available positive eigenvalues -> nan.
        x2 = _make_spectrum_matrix(np.array([4.0, 1.0]), n_samples=16, n_features=4)
        assert math.isnan(alpha_req(x2, min_rank=2))

        with pytest.raises(ValueError, match='min_rank'):
            alpha_req(x2, min_rank=0)
        with pytest.raises(ValueError, match='max_rank'):
            alpha_req(x2, min_rank=3, max_rank=2)
        with pytest.raises(ValueError, match='variance_threshold'):
            alpha_req(x2, variance_threshold=1.5)
        with pytest.raises(ValueError, match='variance_threshold'):
            alpha_req(x2, variance_threshold=cast(Any, True))
        with pytest.raises(ValueError, match='2D array'):
            alpha_req(np.ones(5))
        with pytest.raises(ValueError, match='at least 2 samples'):
            alpha_req(np.ones((1, 4)))
        with pytest.raises(ValueError, match='finite values'):
            alpha_req(np.array([[1.0, float('nan')], [2.0, 3.0]]))
        with pytest.raises(ValueError, match='real numeric'):
            alpha_req(cast(Any, np.ones((4, 2), dtype=np.bool_)))
        with pytest.raises(ValueError, match='real numeric'):
            alpha_req(torch.ones((4, 2), dtype=torch.bool))


class TestEffectiveRank:
    def test_exact_isotropic_and_renyi_inequality(self) -> None:
        # 4 equal eigenvalues -> exact effective_rank == 4.0.
        x_iso = _make_spectrum_matrix(np.ones(4), n_samples=20, n_features=10, seed=0)
        assert effective_rank(x_iso) == pytest.approx(4.0, rel=1e-10)
        assert effective_rank(
            torch.from_numpy(x_iso.astype(np.float32))
        ) == pytest.approx(4.0, rel=1e-5)

        # Anisotropic spectrum: 1 <= PR < effective_rank < rank.
        eigvals = np.array([10.0, 3.0, 1.0, 0.5])
        x_aniso = _make_spectrum_matrix(eigvals, n_samples=20, n_features=8, seed=1)
        pr = participation_ratio(x_aniso)
        er = effective_rank(x_aniso)
        probs = eigvals / np.sum(eigvals)
        expected_er = float(np.exp(-np.sum(probs * np.log(probs))))
        assert er == pytest.approx(expected_er, rel=1e-10)
        assert 1.0 < pr < er < 4.0

    def test_standardize_and_degenerate_cases(self) -> None:
        x = np.array(
            [
                [-1.0, -100.0, 5.0],
                [-1.0, 100.0, 5.0],
                [1.0, -100.0, 5.0],
                [1.0, 100.0, 5.0],
            ]
        )
        assert effective_rank(x, standardize=False) < 1.02
        assert effective_rank(x, standardize=True) == pytest.approx(2.0, rel=1e-10)
        # Scale invariance even below 1e-8.
        assert effective_rank(x * 1e-12, standardize=True) == pytest.approx(
            2.0, rel=1e-10
        )

        const = np.full((6, 3), 0.3)
        assert math.isnan(effective_rank(const, standardize=False))
        assert math.isnan(effective_rank(const, standardize=True))


class TestWeightStableRank:
    def test_exact_matrix_stable_ranks_and_filtering(self) -> None:
        class _WeightBox(nn.Module):
            def __init__(self, tensor: Tensor, *, param_name: str = 'weight') -> None:
                super().__init__()
                self.register_parameter(param_name, nn.Parameter(tensor))

        class _MixedModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((6, 6)))
                self.ortho = _WeightBox(torch.from_numpy(q.astype(np.float32)))
                u = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32)
                v = torch.tensor([[4.0, -1.0, 2.0]], dtype=torch.float32)
                self.rank1 = _WeightBox(u @ v, param_name='in_proj_weight')
                self.diag = _WeightBox(torch.diag(torch.tensor([2.0, 1.0, 1.0])))
                self.zeros = _WeightBox(torch.zeros((3, 3)))
                # Tall (20x3) and wide (3x20) matrices hit the fast Gram eigvalsh path.
                q_tall, _ = np.linalg.qr(
                    np.random.default_rng(1).standard_normal((20, 3))
                )
                self.tall = _WeightBox(torch.from_numpy(q_tall.astype(np.float32)))
                self.wide = _WeightBox(torch.from_numpy(q_tall.T.astype(np.float32)))
                # Tied weight reference must be deduplicated cleanly.
                self.tied_alias = _WeightBox(torch.zeros((2, 2)))
                self.tied_alias.weight = self.diag.weight
                # Excluded: empty, 1D, 3D, non-weight 2D params, Embedding, ParameterList.
                self.empty = _WeightBox(torch.empty((0, 4)))
                self.bias_1d = nn.Parameter(torch.ones(5))
                self.conv_3d = nn.Parameter(torch.ones((2, 3, 4)))
                self.rff_b = nn.Parameter(torch.randn(16, 2), requires_grad=False)
                self.emb = nn.Embedding(32, 4)
                self.tables = nn.ParameterList([nn.Parameter(torch.randn(32, 2))])

        mod = _MixedModule()
        res = weight_stable_rank(mod)
        assert res['n_weight_matrices'] == 6
        assert set(res['per_layer'].keys()) == {
            'ortho.weight',
            'rank1.in_proj_weight',
            'diag.weight',
            'zeros.weight',
            'tall.weight',
            'wide.weight',
        }
        assert res['per_layer']['ortho.weight'] == pytest.approx(6.0, rel=1e-5)
        assert res['per_layer']['rank1.in_proj_weight'] == pytest.approx(1.0, rel=1e-5)
        assert res['per_layer']['diag.weight'] == pytest.approx(1.5, rel=1e-5)
        assert res['per_layer']['zeros.weight'] == 0.0
        assert res['per_layer']['tall.weight'] == pytest.approx(3.0, rel=1e-5)
        assert res['per_layer']['wide.weight'] == pytest.approx(3.0, rel=1e-5)
        assert res['min_stable_rank'] == 0.0
        assert res['max_stable_rank'] == pytest.approx(6.0, rel=1e-5)
        assert res['mean_stable_rank'] == pytest.approx(
            (6.0 + 1.0 + 1.5 + 0.0 + 3.0 + 3.0) / 6.0, rel=1e-5
        )

        # Extreme float64 scales (1e200 and 1e-200) must not overflow/underflow to nan.
        class _ScaledRootWeight(nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.eye(4, dtype=torch.float64) * scale)

        assert weight_stable_rank(_ScaledRootWeight(1e200))['per_layer'][
            'weight'
        ] == pytest.approx(4.0, rel=1e-12)
        assert weight_stable_rank(_ScaledRootWeight(1e-200))['per_layer'][
            'weight'
        ] == pytest.approx(4.0, rel=1e-12)

    def test_no_2d_matrices_and_type_error(self) -> None:
        xyz = get_model('xyz', device='cpu')
        res = weight_stable_rank(xyz)
        assert res['n_weight_matrices'] == 0
        assert res['per_layer'] == {}
        assert math.isnan(res['mean_stable_rank'])
        assert math.isnan(res['min_stable_rank'])
        assert math.isnan(res['max_stable_rank'])

        with pytest.raises(TypeError, match=r'Expected an nn\.Module'):
            weight_stable_rank(cast(nn.Module, object()))

        bad = nn.Linear(3, 3)
        with torch.no_grad():
            bad.weight[0, 0] = float('nan')
        with pytest.raises(ValueError, match='non-finite'):
            weight_stable_rank(bad)


class TestHypersphericalUniformity:
    def test_analytical_oracles_and_subsampling(self) -> None:
        # Constant and all-zero embeddings collapse to 0.0.
        assert hyperspherical_uniformity(np.ones((10, 4))) == pytest.approx(
            0.0, abs=1e-12
        )
        assert hyperspherical_uniformity(np.zeros((10, 4))) == pytest.approx(
            0.0, abs=1e-12
        )

        # Antipodal pair: ||z_1 - z_2||^2 = 4 -> log(exp(-4t)) = -4t.
        antipodal = np.array([[3.0, 0.0], [-5.0, 0.0]])
        assert hyperspherical_uniformity(antipodal, t=2.0) == pytest.approx(
            -8.0, rel=1e-12
        )
        assert hyperspherical_uniformity(antipodal, t=500.0) == pytest.approx(
            -2000.0, rel=1e-12
        )

        # Orthonormal basis: every distinct pair has ||z_i - z_j||^2 = 2 -> -2t.
        basis = np.eye(8, dtype=np.float64)
        assert hyperspherical_uniformity(basis, t=1.5) == pytest.approx(-3.0, rel=1e-12)

        # Uniform sphere points approach closed-form log((1 - exp(-4t)) / (4t)) on S^2.
        lon, lat = sample_sphere_points(1200, seed=7)
        xyz_emb = get_model('xyz', device='cpu').encode(lon, lat)
        u_sphere = hyperspherical_uniformity(xyz_emb, t=2.0, max_samples=600, seed=11)
        u_sphere_2 = hyperspherical_uniformity(
            torch.from_numpy(xyz_emb), t=2.0, max_samples=600, seed=11
        )
        assert u_sphere == pytest.approx(u_sphere_2, rel=1e-12)
        expected_s2 = math.log((1.0 - math.exp(-8.0)) / 8.0)
        assert u_sphere == pytest.approx(expected_s2, abs=0.1)

        # Clustered points are much less uniform (closer to 0) than uniform S^2.
        rng = np.random.default_rng(0)
        clustered = np.array([1.0, 0.0, 0.0]) + 0.05 * rng.standard_normal((200, 3))
        assert hyperspherical_uniformity(clustered, t=2.0) > u_sphere + 1.5

    def test_validation_errors(self) -> None:
        emb = np.eye(4)
        with pytest.raises(ValueError, match='t must be finite and positive'):
            hyperspherical_uniformity(emb, t=0.0)
        with pytest.raises(ValueError, match='t must be finite and positive'):
            hyperspherical_uniformity(emb, t=float('nan'))
        with pytest.raises(ValueError, match='max_samples'):
            hyperspherical_uniformity(emb, max_samples=1)


class TestSpatialLocalityMetrics:
    def test_distance_preserving_vs_periodic_collision_exact_and_sampled(self) -> None:
        # Build 30 points in small dense clusters separated by > 4000 km so both
        # local (<= 500 km) and far (> 2000 km) pairs are well represented.
        rng = np.random.default_rng(42)
        centers = [(0.0, 0.0), (90.0, 0.0), (-90.0, 0.0), (180.0, 45.0), (0.0, -50.0)]
        lons: list[NDArray[np.float64]] = []
        lats: list[NDArray[np.float64]] = []
        for clon, clat in centers:
            lons.append(
                (clon + rng.uniform(-1.0, 1.0, size=12) + 180.0) % 360.0 - 180.0
            )
            lats.append(clat + rng.uniform(-1.0, 1.0, size=12))
        lon = np.concatenate(lons)
        lat = np.concatenate(lats)  # N = 60, n_total_pairs = 1770

        xyz_emb = get_model('xyz', device='cpu').encode(lon, lat)
        # Exact all-pairs branch (1770 <= 4096).
        res_xyz = spatial_locality_metrics(
            lon, lat, xyz_emb, k=5, local_km=500.0, far_km=2000.0, max_pairs=4096
        )
        assert res_xyz['geo_knn_recall'] == pytest.approx(1.0)
        assert res_xyz['knn_geo_purity'] == pytest.approx(1.0)
        assert res_xyz['far_neighbor_rate'] == pytest.approx(0.0)
        assert res_xyz['distance_spearman_local'] == pytest.approx(1.0, abs=1e-5)
        assert res_xyz['distance_spearman_global'] == pytest.approx(1.0, abs=1e-5)
        assert res_xyz['local_to_global_kernel_ratio'] > 1.0
        assert (
            -1.0
            <= res_xyz['far_field_sidelobe_p99']
            <= res_xyz['far_field_sidelobe_max']
            <= 1.0
        )

        # Periodic collision encoder: identical embeddings across distant clusters!
        colliding = np.tile(
            np.arange(12, dtype=np.float64)[:, None] * np.array([[1.0, 0.5]])
            + np.array([[1.0, 2.0]]),
            (5, 1),
        )
        res_col = spatial_locality_metrics(
            lon,
            lat,
            torch.from_numpy(colliding),
            k=4,
            local_km=500.0,
            far_km=2000.0,
            max_pairs=4096,
        )
        assert res_col['far_field_sidelobe_max'] == pytest.approx(1.0, abs=1e-6)
        assert res_col['far_neighbor_rate'] > 0.5
        assert res_col['knn_geo_purity'] < res_xyz['knn_geo_purity']
        assert res_col['geo_knn_recall'] < res_xyz['geo_knn_recall']

        # Subsampled global + separate KDTree near/local queries prevent local_cos
        # starvation even when local_km << far_km and near_pairs >> max_pairs.
        res_sub_small = spatial_locality_metrics(
            lon, lat, xyz_emb, k=5, local_km=500.0, far_km=2000.0, max_pairs=200, seed=0
        )
        assert res_sub_small['distance_spearman_local'] == pytest.approx(1.0, abs=1e-5)
        assert res_sub_small['distance_spearman_global'] == pytest.approx(1.0, abs=1e-5)
        assert math.isfinite(res_sub_small['local_to_global_kernel_ratio'])

        res_sub_mid = spatial_locality_metrics(
            lon, lat, xyz_emb, k=5, local_km=500.0, far_km=2000.0, max_pairs=500, seed=0
        )
        assert res_sub_mid['distance_spearman_local'] == pytest.approx(1.0, abs=1e-5)
        assert math.isfinite(res_sub_mid['far_field_sidelobe_p99'])

        # Multi-chunk k-NN (> 512 points) verifies scale-free geo_knn_recall == 1.0,
        # separate local_pairs query with small local_km, and exact far_field_sidelobe_max.
        lon_big, lat_big = sample_sphere_points(530, seed=5)
        xyz_big = get_model('xyz', device='cpu').encode(lon_big, lat_big)
        res_big = spatial_locality_metrics(
            lon_big,
            lat_big,
            xyz_big,
            k=5,
            local_km=500.0,
            far_km=5000.0,
            max_pairs=500,
            seed=5,
        )
        assert res_big['geo_knn_recall'] == pytest.approx(1.0, abs=1e-6)
        assert res_big['distance_spearman_local'] == pytest.approx(1.0, abs=1e-5)
        assert res_big['distance_spearman_global'] == pytest.approx(1.0, abs=1e-5)
        assert math.isfinite(res_big['local_to_global_kernel_ratio'])
        assert 0.0 <= res_big['knn_geo_purity'] <= 1.0
        assert 0.0 <= res_big['far_neighbor_rate'] <= 1.0

        # Exact far_field_sidelobe_max detects a single antipodal collision under tiny max_pairs.
        emb_spike = xyz_big.copy()
        antipodal_idx = int(np.argmax(np.linalg.norm(xyz_big - xyz_big[0], axis=1)))
        emb_spike[antipodal_idx] = emb_spike[0]
        res_spike = spatial_locality_metrics(
            lon_big, lat_big, emb_spike, k=5, max_pairs=256, seed=0
        )
        assert res_spike['far_field_sidelobe_max'] == pytest.approx(1.0, abs=1e-6)

    def test_empty_regimes_and_constant_embeddings_without_warnings(self) -> None:
        # All points tightly clustered (< 100 km) -> 0 far pairs.
        lon_close = np.linspace(0.0, 0.5, 10)
        lat_close = np.linspace(0.0, 0.5, 10)
        emb_close = get_model('xyz', device='cpu').encode(lon_close, lat_close)
        res_no_far = spatial_locality_metrics(
            lon_close, lat_close, emb_close, k=3, local_km=500.0, far_km=2000.0
        )
        assert math.isnan(res_no_far['far_field_sidelobe_p99'])
        assert math.isnan(res_no_far['far_field_sidelobe_max'])
        assert math.isnan(res_no_far['local_to_global_kernel_ratio'])
        assert res_no_far['distance_spearman_local'] == pytest.approx(1.0, abs=1e-5)
        assert res_no_far['knn_geo_purity'] == pytest.approx(1.0)
        assert res_no_far['far_neighbor_rate'] == pytest.approx(0.0)

        # All points widely separated (> 5000 km) -> 0 local/near pairs.
        lon_far = np.array([0.0, 90.0, 180.0, -90.0, 0.0, 0.0])
        lat_far = np.array([0.0, 0.0, 0.0, 0.0, 80.0, -80.0])
        emb_far = get_model('xyz', device='cpu').encode(lon_far, lat_far)
        res_no_loc = spatial_locality_metrics(
            lon_far, lat_far, emb_far, k=2, local_km=500.0, far_km=2000.0
        )
        assert math.isnan(res_no_loc['distance_spearman_local'])
        assert math.isnan(res_no_loc['local_to_global_kernel_ratio'])
        assert math.isfinite(res_no_loc['far_field_sidelobe_p99'])
        assert math.isfinite(res_no_loc['far_field_sidelobe_max'])

        # Constant embeddings produce nan Spearman & zero warnings.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res_const = spatial_locality_metrics(
                lon_far, lat_far, np.ones((6, 4)), k=2, local_km=500.0, far_km=2000.0
            )
        assert not caught
        assert math.isnan(res_const['distance_spearman_global'])

        # Orthogonal far pairs (zero mean |cos_sim|) -> nan kernel ratio.
        lon_orth = np.array([0.0, 0.1, 180.0, 179.9])
        lat_orth = np.array([0.0, 0.0, 0.0, 0.0])
        emb_orth = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        res_orth = spatial_locality_metrics(
            lon_orth, lat_orth, emb_orth, k=1, local_km=500.0, far_km=2000.0
        )
        assert math.isnan(res_orth['local_to_global_kernel_ratio'])

    def test_validation_errors(self) -> None:
        lon = np.array([0.0, 10.0, 20.0])
        lat = np.array([0.0, 10.0, 20.0])
        emb = np.eye(3)
        with pytest.raises(ValueError, match='1D arrays'):
            spatial_locality_metrics(np.array([0.0, 10.0]), lat, emb)
        with pytest.raises(ValueError, match='finite values'):
            spatial_locality_metrics(np.array([0.0, float('nan'), 20.0]), lat, emb)
        with pytest.raises(ValueError, match=r'\[-90, 90\]'):
            spatial_locality_metrics(lon, np.array([0.0, 95.0, 20.0]), emb)
        with pytest.raises(ValueError, match='row count'):
            spatial_locality_metrics(lon, lat, np.eye(4))
        with pytest.raises(ValueError, match='k must be an integer >= 1'):
            spatial_locality_metrics(lon, lat, emb, k=0)
        with pytest.raises(ValueError, match='1 <= k <'):
            spatial_locality_metrics(lon, lat, emb, k=3)
        with pytest.raises(ValueError, match='local_km must be finite and positive'):
            spatial_locality_metrics(lon, lat, emb, k=1, local_km=0.0, far_km=100.0)
        with pytest.raises(ValueError, match='local_km < far_km'):
            spatial_locality_metrics(lon, lat, emb, k=1, local_km=500.0, far_km=500.0)
        with pytest.raises(ValueError, match='max_pairs'):
            spatial_locality_metrics(lon, lat, emb, k=1, max_pairs=0)


class TestAnalyzeSpectralAndLocality:
    def test_end_to_end_mlp_parameter_free_and_duck_typed(self) -> None:
        expected_keys = {
            'l_90',
            'l_95',
            'l_99',
            'nyquist_km_95',
            'spectral_decay_slope',
            'spectral_entropy',
            'captured_energy_fraction',
            'alpha_req',
            'effective_rank',
            'hyperspherical_uniformity',
            'mean_stable_rank',
            'min_stable_rank',
            'max_stable_rank',
            'n_weight_matrices',
            'far_field_sidelobe_p99',
            'far_field_sidelobe_max',
            'geo_knn_recall',
            'knn_geo_purity',
            'far_neighbor_rate',
            'distance_spearman_local',
            'distance_spearman_global',
            'local_to_global_kernel_ratio',
            'n_points',
            'embed_dim',
        }

        mlp = _RecordingMLPEncoder()
        res_mlp = analyze_spectral_and_locality(
            mlp, lmax=8, n_points=128, k=5, year=2023.0, month=4.0, seed=0
        )
        assert set(res_mlp.keys()) == expected_keys
        assert all(isinstance(v, float) for v in res_mlp.values())
        assert mlp.saw_year
        assert mlp.saw_month
        assert res_mlp['n_weight_matrices'] == 2.0
        assert res_mlp['mean_stable_rank'] >= 1.0
        assert res_mlp['min_stable_rank'] <= res_mlp['mean_stable_rank']
        assert res_mlp['mean_stable_rank'] <= res_mlp['max_stable_rank']
        assert res_mlp['n_points'] == 128.0
        assert res_mlp['embed_dim'] == 8.0
        assert math.isfinite(res_mlp['effective_rank'])
        assert math.isfinite(res_mlp['hyperspherical_uniformity'])

        # Parameter-free nn.Module (xyz) has 0 2D weight matrices.
        xyz = get_model('xyz', device='cpu')
        res_xyz = analyze_spectral_and_locality(xyz, lmax=6, n_points=64, k=4, seed=1)
        assert res_xyz['l_95'] == 1.0
        assert res_xyz['n_weight_matrices'] == 0.0
        assert math.isnan(res_xyz['mean_stable_rank'])
        assert res_xyz['geo_knn_recall'] == pytest.approx(1.0)
        assert res_xyz['distance_spearman_global'] == pytest.approx(1.0, abs=1e-5)

        # Non-nn.Module duck-typed encoder also returns flat numeric summary.
        res_duck = analyze_spectral_and_locality(
            cast(LocationEncoder, _DuckTypedEncoder()), lmax=6, n_points=64, k=4, seed=1
        )
        assert set(res_duck.keys()) == expected_keys
        assert res_duck['n_weight_matrices'] == 0.0
        assert math.isnan(res_duck['mean_stable_rank'])
        assert res_duck['l_95'] == 1.0

    def test_validation_errors(self) -> None:
        xyz = get_model('xyz', device='cpu')
        with pytest.raises(ValueError, match='n_points must be an integer >= 2'):
            analyze_spectral_and_locality(xyz, lmax=4, n_points=1, k=1)
        with pytest.raises(ValueError, match='1 <= k <'):
            analyze_spectral_and_locality(xyz, lmax=4, n_points=10, k=10)
        with pytest.raises(ValueError, match='local_km < far_km'):
            analyze_spectral_and_locality(
                xyz, lmax=4, n_points=10, k=2, local_km=500.0, far_km=500.0
            )

    def test_land_only_and_skip_sht(self) -> None:
        xyz = get_model('xyz', device='cpu')
        res = analyze_spectral_and_locality(
            xyz,
            n_points=64,
            k=4,
            land_only=True,
            include_antarctica=False,
            include_sht=False,
            seed=0,
        )
        assert math.isnan(res['l_95'])
        assert math.isnan(res['spectral_entropy'])
        assert math.isnan(res['captured_energy_fraction'])
        assert res['geo_knn_recall'] == pytest.approx(1.0)
        assert res['effective_rank'] > 2.0


def test_top_level_exports() -> None:
    import neuralftw.analysis as analysis_mod
    import neuralftw.analysis.spectral as spectral_mod

    for name in spectral_mod.__all__:
        assert name in analysis_mod.__all__
        assert getattr(analysis_mod, name) is getattr(spectral_mod, name)
