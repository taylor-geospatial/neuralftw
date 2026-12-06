# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import math
from typing import Any, cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from neuralftw.analysis.geometry import (
    ad_fd_jacobian_discrepancy,
    analyze_geometry,
    antimeridian_seam_discontinuity,
    directional_isotropy_ratio,
    multiscale_roughness,
    polar_pinching_ratio,
    pullback_metric_stats,
    tangent_jacobian_autograd,
    tangent_jacobian_fd,
)
from neuralftw.analysis.variogram import EARTH_RADIUS_KM, sample_sphere_points
from neuralftw.models import LocationEncoder, get_model
from neuralftw.models.galileo import GalileoLocationEncoder


class _RecordingEncoder(LocationEncoder):
    name = 'recording'
    embed_dim = 4

    def __init__(self, *, batch_size: int = 256) -> None:
        super().__init__(device='cpu', batch_size=batch_size)
        self.saw_year = False
        self.saw_month = False

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        if year is not None:
            self.saw_year = True
        if month is not None:
            self.saw_month = True
        rad = torch.deg2rad(coords)
        return torch.cat((torch.sin(rad), torch.cos(rad)), dim=-1)


class _PlanarLonLatEncoder(LocationEncoder):
    name = 'planar-lonlat'
    embed_dim = 2

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return torch.stack((coords[:, 0] / 180.0, coords[:, 1] / 90.0), dim=-1).to(
            dtype=torch.float32
        )


class _NonDiffEncoder(LocationEncoder):
    name = 'non-diff'
    embed_dim = 2

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        arr = coords.detach().cpu().numpy() / 180.0
        return torch.from_numpy(arr.astype(np.float32)).to(device=coords.device)


class _DiscreteParamEncoder(LocationEncoder):
    name = 'discrete-param'
    embed_dim = 3

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)
        self.bias = nn.Parameter(torch.ones(3, dtype=torch.float32))

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        # Output requires grad through self.bias, while coords is detached via indexing.
        idx = torch.floor(coords[:, 0]).long()
        return self.bias.unsqueeze(0).expand(idx.shape[0], -1) + 0.0


class _TokenizedParamEncoder(LocationEncoder):
    name = 'tokenized-param'
    embed_dim = 4

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)
        self.table = nn.Embedding(32, 4)
        self.proj = nn.Linear(4, 4)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        # Output requires grad through table/proj weights, while coords is
        # disconnected via discrete rounding and integer token lookup.
        idx = torch.remainder(coords.round().long().sum(dim=-1), 32)
        return self.proj(self.table(idx))


class _NonDoubleDiffFn(torch.autograd.Function):
    """Autograd op whose backward detaches so vjp exists but requires_grad=False."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        return x * 2.0

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Tensor:
        return torch.ones_like(grad_outputs[0])


class _NonDoubleDiffEncoder(LocationEncoder):
    name = 'non-double-diff'
    embed_dim = 2

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        out = _NonDoubleDiffFn.apply(coords)
        assert isinstance(out, Tensor)
        return out


class _TrainModeBNEncoder(LocationEncoder):
    """Differentiable encoder with BatchNorm1d and Dropout to test eval switching."""

    name = 'train-mode-bn'
    embed_dim = 4

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)
        torch.manual_seed(0)
        self.fc = nn.Linear(2, 4)
        self.bn = nn.BatchNorm1d(4)
        self.drop = nn.Dropout(p=0.5)
        with torch.no_grad():
            assert self.bn.running_mean is not None
            assert self.bn.running_var is not None
            self.bn.running_mean.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
            self.bn.running_var.copy_(torch.tensor([1.5, 0.8, 2.0, 1.2]))

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return self.drop(self.bn(self.fc(coords)))


class _ConstantEncoder(LocationEncoder):
    name = 'constant'
    embed_dim = 3

    def __init__(self, value: float = 0.0) -> None:
        super().__init__(device='cpu', batch_size=256)
        self.value = value

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return torch.full(
            (coords.shape[0], self.embed_dim), self.value, dtype=torch.float32
        )


class _StepSeamEncoder(LocationEncoder):
    """Piecewise constant encoder with a jump only across the ±180° seam."""

    name = 'step-seam'
    embed_dim = 2

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        sign = torch.where(coords[:, 0] >= 0.0, 1.0, -1.0)
        return torch.stack((sign, torch.zeros_like(sign)), dim=-1).to(
            dtype=torch.float32
        )


class _LandAdaptiveEncoder(LocationEncoder):
    name = 'land-adaptive'
    embed_dim = 3

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=256)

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
        # Higher spatial sensitivity in the northern hemisphere (proxy mask).
        scale = torch.where(coords[:, 1] >= 0.0, 5.0, 1.0).unsqueeze(-1)
        return (xyz * scale).to(dtype=torch.float32)


class TestTangentJacobians:
    def test_fd_and_autograd_match_analytical_xyz(self) -> None:
        enc = get_model('xyz', device='cpu')
        lon = np.array([0.0, 45.0, -120.0, 179.9, -179.9, 30.0])
        lat = np.array([0.0, 35.0, -45.0, 60.0, -60.0, 80.0])

        j_fd = tangent_jacobian_fd(enc, lon, lat, eps_km=1.0)
        j_ad = tangent_jacobian_autograd(enc, lon, lat)

        assert j_fd.shape == (6, 3, 2)
        assert j_ad.shape == (6, 3, 2)
        assert j_fd.dtype == np.float64
        assert j_ad.dtype == np.float64

        expected_norm = 1.0 / EARTH_RADIUS_KM
        for jac in (j_fd, j_ad):
            east_norm = np.linalg.norm(jac[:, :, 0], axis=1)
            north_norm = np.linalg.norm(jac[:, :, 1], axis=1)
            dot_en = np.sum(jac[:, :, 0] * jac[:, :, 1], axis=1)
            np.testing.assert_allclose(east_norm, expected_norm, rtol=2e-3)
            np.testing.assert_allclose(north_norm, expected_norm, rtol=2e-3)
            np.testing.assert_allclose(dot_en, 0.0, atol=1e-6)

        np.testing.assert_allclose(j_fd, j_ad, rtol=2e-3, atol=1e-7)

        # Exact 3D tangent frame keeps FD Jacobians exact right on the poles.
        pole_lon = np.array([0.0, 135.0, -45.0, 180.0])
        pole_lat = np.array([90.0, 90.0, -90.0, -90.0])
        j_poles = tangent_jacobian_fd(enc, pole_lon, pole_lat, eps_km=10.0)
        pole_stats = pullback_metric_stats(j_poles)
        assert pole_stats['local_lipschitz_median'] == pytest.approx(
            expected_norm, rel=1e-3
        )
        assert pole_stats['anisotropy_median'] == pytest.approx(1.0, rel=1e-3)
        np.testing.assert_allclose(
            np.sum(j_poles[:, :, 0] * j_poles[:, :, 1], axis=1), 0.0, atol=1e-9
        )

    def test_autograd_batching_no_grad_poles_and_temporal(self) -> None:
        enc = _RecordingEncoder(batch_size=3)
        lon = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        lat = np.array([-90.0, -45.0, 0.0, 45.0, 89.9, 90.0, 15.0])

        with torch.no_grad():
            j_ad = tangent_jacobian_autograd(enc, lon, lat, year=2020.0, month=6.0)
        assert enc.saw_year
        assert enc.saw_month
        assert j_ad.shape == (7, 4, 2)
        assert np.all(np.isfinite(j_ad))

        # Works inside torch.inference_mode() as well as torch.no_grad().
        with torch.inference_mode():
            j_inf = tangent_jacobian_autograd(enc, lon, lat, year=2020.0, month=6.0)
        np.testing.assert_allclose(j_inf, j_ad, rtol=1e-6, atol=1e-8)

        # Temporarily switches BatchNorm/Dropout to eval() and restores train().
        bn_enc = _TrainModeBNEncoder()
        bn_enc.eval()
        j_eval = tangent_jacobian_autograd(bn_enc, lon[:4], lat[:4])
        bn_enc.train()
        assert bn_enc.bn.running_mean is not None
        orig_mean = bn_enc.bn.running_mean.clone()
        j_from_train = tangent_jacobian_autograd(bn_enc, lon[:4], lat[:4])
        assert bn_enc.training
        assert bn_enc.bn.training
        assert bn_enc.drop.training
        np.testing.assert_allclose(j_from_train, j_eval, rtol=1e-6, atol=1e-8)
        assert torch.equal(bn_enc.bn.running_mean, orig_mean)

        enc_arr = _RecordingEncoder(batch_size=3)
        years = np.full(7, 2021.0)
        months = np.full(7, 8.0)
        j_fd = tangent_jacobian_fd(
            enc_arr, lon, lat, eps_km=5.0, year=years, month=months
        )
        assert enc_arr.saw_year
        assert enc_arr.saw_month
        assert j_fd.shape == (7, 4, 2)
        assert np.all(np.isfinite(j_fd))

    def test_autograd_discrete_unused_and_nondiff_and_sdpa(self) -> None:
        lon = np.array([10.5, -25.2, 42.7])
        lat = np.array([15.0, -30.0, 50.0])

        discrete = _DiscreteParamEncoder()
        with pytest.raises(RuntimeError, match='not differentiable'):
            tangent_jacobian_autograd(discrete, lon, lat)

        non_double = _NonDoubleDiffEncoder()
        with pytest.raises(RuntimeError, match='not differentiable'):
            tangent_jacobian_autograd(non_double, lon, lat)

        tokenized = _TokenizedParamEncoder()
        assert any(p.requires_grad for p in tokenized.parameters())
        with pytest.raises(RuntimeError, match='not differentiable'):
            tangent_jacobian_autograd(tokenized, lon, lat)
        with pytest.raises(RuntimeError, match='not differentiable'):
            ad_fd_jacobian_discrepancy(tokenized, lon, lat, eps_km_list=(10.0,))
        with pytest.raises(RuntimeError, match='not differentiable'):
            analyze_geometry(
                tokenized, n_points=8, include_autograd=True, land_mask=False
            )

        non_diff = _NonDiffEncoder()
        with pytest.raises(RuntimeError, match='not differentiable'):
            tangent_jacobian_autograd(non_diff, lon, lat)

        # SDPA-backed transformer model works via MATH backend.
        galileo = GalileoLocationEncoder(weights=None, device='cpu')
        galileo.eval()
        j_gal = tangent_jacobian_autograd(galileo, lon[:2], lat[:2])
        assert j_gal.shape == (2, galileo.embed_dim, 2)
        assert np.all(np.isfinite(j_gal))

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')
    def test_autograd_mps_matches_cpu(self) -> None:
        lon = np.array([0.0, 45.0, -120.0, 60.0])
        lat = np.array([0.0, 30.0, -45.0, 65.0])
        cpu_enc = get_model('xyz', device='cpu')
        mps_enc = get_model('xyz', device='mps')
        j_cpu = tangent_jacobian_autograd(cpu_enc, lon, lat)
        j_mps = tangent_jacobian_autograd(mps_enc, lon, lat)
        np.testing.assert_allclose(j_mps, j_cpu, rtol=1e-4, atol=1e-7)

    def test_validation_errors(self) -> None:
        enc = get_model('xyz', device='cpu')
        lon = np.array([0.0, 10.0])
        lat = np.array([0.0, 10.0])
        with pytest.raises(ValueError, match='1D arrays'):
            tangent_jacobian_fd(enc, np.array([0.0]), lat)
        with pytest.raises(ValueError, match='non-empty'):
            tangent_jacobian_fd(enc, np.array([]), np.array([]))
        with pytest.raises(ValueError, match='finite values'):
            tangent_jacobian_fd(enc, np.array([0.0, float('nan')]), lat)
        with pytest.raises(ValueError, match=r'\[-90, 90\]'):
            tangent_jacobian_fd(enc, lon, np.array([0.0, 95.0]))
        with pytest.raises(ValueError, match='eps_km'):
            tangent_jacobian_fd(enc, lon, lat, eps_km=0.0)
        with pytest.raises(ValueError, match='eps_km'):
            tangent_jacobian_fd(enc, lon, lat, eps_km=cast(Any, True))
        with pytest.raises(ValueError, match='eps_km'):
            tangent_jacobian_fd(enc, lon, lat, eps_km=float('nan'))
        with pytest.raises(ValueError, match='year'):
            tangent_jacobian_fd(enc, lon, lat, year=np.array([2020.0]))
        with pytest.raises(ValueError, match='month'):
            tangent_jacobian_autograd(enc, lon, lat, month=np.ones((2, 1)))


class TestPullbackMetricStats:
    def test_exact_isotropic_anisotropic_and_1d_jacobians(self) -> None:
        # N=4, D=3 isotropic with sigma_1 = sigma_2 = 2.0
        j_iso = np.zeros((4, 3, 2), dtype=np.float64)
        j_iso[:, 0, 0] = 2.0
        j_iso[:, 1, 1] = 2.0
        stats = pullback_metric_stats(j_iso)
        assert stats['local_lipschitz_median'] == pytest.approx(2.0)
        assert stats['local_lipschitz_p95'] == pytest.approx(2.0)
        assert stats['local_lipschitz_max'] == pytest.approx(2.0)
        assert stats['anisotropy_median'] == pytest.approx(1.0)
        assert stats['anisotropy_p95'] == pytest.approx(1.0)
        assert stats['area_distortion_median'] == pytest.approx(4.0)
        assert stats['dirichlet_energy'] == pytest.approx(8.0)
        assert 'land_lipschitz_median' not in stats

        # Scale invariance: tiny isotropic Jacobian (1e-14) still has anisotropy == 1.0.
        stats_tiny = pullback_metric_stats(j_iso * 0.5e-14)
        assert stats_tiny['anisotropy_median'] == pytest.approx(1.0)
        assert stats_tiny['anisotropy_p95'] == pytest.approx(1.0)

        # Anisotropic with sigma_1 = 6, sigma_2 = 2
        j_aniso = np.zeros((3, 2, 2), dtype=np.float64)
        j_aniso[:, 0, 0] = 6.0
        j_aniso[:, 1, 1] = 2.0
        stats_a = pullback_metric_stats(j_aniso)
        assert stats_a['local_lipschitz_median'] == pytest.approx(6.0)
        assert stats_a['anisotropy_median'] == pytest.approx(3.0)
        assert stats_a['area_distortion_median'] == pytest.approx(12.0)
        assert stats_a['dirichlet_energy'] == pytest.approx(40.0)

        # D=1 scalar field -> sigma_2 = 0 -> infinite anisotropy.
        j_1d = np.array([[[3.0, 4.0]], [[0.0, 5.0]]], dtype=np.float64)
        stats_1d = pullback_metric_stats(j_1d)
        assert stats_1d['local_lipschitz_median'] == pytest.approx(5.0)
        assert stats_1d['area_distortion_median'] == pytest.approx(0.0)
        assert math.isinf(stats_1d['anisotropy_median'])
        assert math.isinf(stats_1d['anisotropy_p95'])
        assert stats_1d['dirichlet_energy'] == pytest.approx(25.0)

        # All-zero Jacobian yields nan anisotropy; mixed flat/full-rank/rank-1 preserves
        # finite median and inf p95 without warnings.
        stats_zero = pullback_metric_stats(np.zeros((4, 3, 2), dtype=np.float64))
        assert math.isnan(stats_zero['anisotropy_median'])
        assert math.isnan(stats_zero['anisotropy_p95'])

        j_mixed = np.zeros((6, 2, 2), dtype=np.float64)
        j_mixed[0] = np.diag([2.0, 2.0])  # aniso=1
        j_mixed[1] = np.diag([4.0, 2.0])  # aniso=2
        j_mixed[2] = np.diag([6.0, 2.0])  # aniso=3
        j_mixed[3] = np.diag([8.0, 2.0])  # aniso=4
        j_mixed[4] = np.array([[5.0, 0.0], [0.0, 0.0]])  # rank-1 -> inf
        # j_mixed[5] stays all zeros -> flat -> nan (ignored in anisotropy quantiles)
        stats_mixed = pullback_metric_stats(j_mixed)
        assert stats_mixed['anisotropy_median'] == pytest.approx(3.0)
        assert math.isinf(stats_mixed['anisotropy_p95'])

        # Zero-ocean mask produces inf SAI; all-zero produces nan SAI.
        j_ocean_zero = np.zeros((4, 2, 2), dtype=np.float64)
        j_ocean_zero[:2, 0, 0] = 3.0
        mask_half = np.array([True, True, False, False])
        stats_oz = pullback_metric_stats(j_ocean_zero, land_mask=mask_half)
        assert math.isinf(stats_oz['spatial_adaptivity_index'])
        stats_zz = pullback_metric_stats(
            np.zeros((4, 2, 2), dtype=np.float64), land_mask=mask_half
        )
        assert math.isnan(stats_zz['spatial_adaptivity_index'])

    def test_land_mask_spatial_adaptivity_and_degenerate_masks(self) -> None:
        enc = _LandAdaptiveEncoder()
        lon = np.array([0.0, 30.0, -60.0, 90.0, -120.0, 150.0])
        lat = np.array([20.0, 40.0, 60.0, -20.0, -40.0, -60.0])
        jac = tangent_jacobian_fd(enc, lon, lat, eps_km=10.0)
        mask: NDArray[np.bool_] = lat >= 0.0

        stats = pullback_metric_stats(jac, land_mask=mask)
        assert stats['land_lipschitz_median'] == pytest.approx(
            5.0 / EARTH_RADIUS_KM, rel=1e-2
        )
        assert stats['ocean_lipschitz_median'] == pytest.approx(
            1.0 / EARTH_RADIUS_KM, rel=1e-2
        )
        assert stats['spatial_adaptivity_index'] == pytest.approx(5.0, rel=1e-2)

        # Single-class masks omit land/ocean keys cleanly.
        all_true = pullback_metric_stats(jac, land_mask=np.ones(6, dtype=np.bool_))
        all_false = pullback_metric_stats(jac, land_mask=np.zeros(6, dtype=np.bool_))
        for res in (all_true, all_false):
            assert 'land_lipschitz_median' not in res
            assert 'ocean_lipschitz_median' not in res
            assert 'spatial_adaptivity_index' not in res

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match='shape'):
            pullback_metric_stats(np.ones((4, 3)))
        with pytest.raises(ValueError, match='shape'):
            pullback_metric_stats(np.ones((4, 3, 3)))
        bad_jac = np.ones((2, 3, 2))
        bad_jac[0, 0, 0] = float('nan')
        with pytest.raises(ValueError, match='finite values'):
            pullback_metric_stats(bad_jac)
        with pytest.raises(ValueError, match='land_mask'):
            pullback_metric_stats(
                np.ones((4, 3, 2)), land_mask=np.ones(3, dtype=np.bool_)
            )


class TestSphericalTopologyAndIsotropy:
    def test_antimeridian_seam_continuous_vs_planar(self) -> None:
        xyz = get_model('xyz', device='cpu')
        planar = _PlanarLonLatEncoder()

        res_xyz = antimeridian_seam_discontinuity(xyz, eps_deg=0.05, n_lats=32, seed=0)
        res_planar = antimeridian_seam_discontinuity(
            planar, eps_deg=0.05, n_lats=32, seed=0
        )

        assert res_xyz['seam_jump_ratio'] == pytest.approx(1.0, rel=1e-2)
        assert res_planar['seam_jump_ratio'] > 1000.0
        assert res_planar['seam_l2_median'] > 1.9

        # Single latitude evaluates at the equator (lat = 0).
        res_one = antimeridian_seam_discontinuity(xyz, eps_deg=0.05, n_lats=1)
        assert res_one['seam_jump_ratio'] == pytest.approx(1.0, rel=1e-3)

        # Zero baseline with seam jump returns inf; constant encoder returns nan.
        res_step = antimeridian_seam_discontinuity(_StepSeamEncoder(), n_lats=8)
        assert math.isinf(res_step['seam_jump_ratio'])
        res_const = antimeridian_seam_discontinuity(_ConstantEncoder(1.0), n_lats=8)
        assert math.isnan(res_const['seam_jump_ratio'])

        rec = _RecordingEncoder()
        res_rec = antimeridian_seam_discontinuity(
            rec, n_lats=16, year=2020.0, month=3.0, seed=1
        )
        assert rec.saw_year
        assert rec.saw_month
        assert res_rec['seam_jump_ratio'] == pytest.approx(1.0, rel=1e-2)

    def test_antimeridian_validation_errors(self) -> None:
        enc = get_model('xyz', device='cpu')
        with pytest.raises(ValueError, match='eps_deg'):
            antimeridian_seam_discontinuity(enc, eps_deg=0.0)
        with pytest.raises(ValueError, match='eps_deg'):
            antimeridian_seam_discontinuity(enc, eps_deg=60.0)
        with pytest.raises(ValueError, match='n_lats'):
            antimeridian_seam_discontinuity(enc, n_lats=0)
        with pytest.raises(ValueError, match='n_lats'):
            antimeridian_seam_discontinuity(enc, n_lats=cast(Any, True))
        with pytest.raises(ValueError, match='lat_max'):
            antimeridian_seam_discontinuity(enc, lat_max=90.0)

    def test_polar_pinching_spherical_vs_sincos(self) -> None:
        xyz = get_model('xyz', device='cpu')
        sincos = get_model('sincos', device='cpu')

        res_xyz = polar_pinching_ratio(xyz, eps_km=10.0, n_points=64, seed=0)
        res_sc = polar_pinching_ratio(sincos, eps_km=10.0, n_points=64, seed=0)

        assert res_xyz['polar_magnification_ratio'] == pytest.approx(1.0, rel=1e-2)
        assert res_xyz['polar_anisotropy_ratio'] == pytest.approx(1.0, rel=1e-2)
        assert res_sc['polar_magnification_ratio'] > 3.0
        assert res_sc['polar_anisotropy_ratio'] > 3.0
        assert res_sc['polar_lipschitz_median'] > res_sc['equator_lipschitz_median']
        assert res_sc['polar_anisotropy_median'] > res_sc['equator_anisotropy_median']

    def test_polar_pinching_validation_errors(self) -> None:
        enc = get_model('xyz', device='cpu')
        with pytest.raises(ValueError, match='eps_km'):
            polar_pinching_ratio(enc, eps_km=-1.0)
        with pytest.raises(ValueError, match='n_points'):
            polar_pinching_ratio(enc, n_points=0)
        with pytest.raises(ValueError, match='equator_max_lat'):
            polar_pinching_ratio(enc, polar_min_lat=40.0, equator_max_lat=50.0)
        with pytest.raises(ValueError, match='equator_max_lat'):
            polar_pinching_ratio(enc, polar_min_lat=90.0, equator_max_lat=30.0)

    def test_directional_isotropy_ratio(self) -> None:
        jac = np.zeros((5, 2, 2), dtype=np.float64)
        jac[:, 0, 0] = 4.0
        jac[:, 1, 1] = 2.0
        res = directional_isotropy_ratio(jac)
        assert res['east_norm_median'] == pytest.approx(4.0)
        assert res['north_norm_median'] == pytest.approx(2.0)
        assert res['ew_ns_ratio'] == pytest.approx(2.0)

        with pytest.raises(ValueError, match='shape'):
            directional_isotropy_ratio(np.ones((2, 2)))


class TestHigherOrderSmoothness:
    def test_ad_fd_discrepancy_smooth_vs_high_frequency(self) -> None:
        lon, lat = sample_sphere_points(32, seed=0)
        xyz = get_model('xyz', device='cpu')
        nerf = get_model('nerf', device='cpu')

        res_xyz = ad_fd_jacobian_discrepancy(xyz, lon, lat)
        res_nerf = ad_fd_jacobian_discrepancy(nerf, lon, lat)

        assert set(res_xyz['discrepancy_by_eps_km'].keys()) == {1.0, 10.0}
        assert res_xyz['mean_discrepancy'] < 0.005
        assert res_nerf['mean_discrepancy'] > 0.5

        rec = _RecordingEncoder()
        res_rec = ad_fd_jacobian_discrepancy(
            rec, lon[:8], lat[:8], eps_km_list=(5.0,), year=2020.0, month=4.0
        )
        assert rec.saw_year
        assert rec.saw_month
        assert res_rec['mean_discrepancy'] < 0.01

    def test_ad_fd_discrepancy_validation_errors(self) -> None:
        enc = get_model('xyz', device='cpu')
        lon = np.array([0.0, 10.0])
        lat = np.array([0.0, 10.0])
        with pytest.raises(ValueError, match='non-empty'):
            ad_fd_jacobian_discrepancy(enc, lon, lat, eps_km_list=())
        with pytest.raises(ValueError, match='eps_km'):
            ad_fd_jacobian_discrepancy(enc, lon, lat, eps_km_list=(1.0, -2.0))

    def test_multiscale_roughness_analytical_and_ordering(self) -> None:
        lon, lat = sample_sphere_points(32, seed=2)
        xyz = get_model('xyz', device='cpu')
        sh40 = get_model('sh40', device='cpu')
        nerf = get_model('nerf', device='cpu')

        # Analytical Laplace-Beltrami oracle for degree-1 harmonic xyz across ring sizes
        # (n_ring=3 odd, n_ring=4 mult-of-4, n_ring=6 even) and directly on exact poles.
        r_km = 100.0
        for n_ring in (3, 4, 6):
            res_xyz_100 = multiscale_roughness(
                xyz, lon, lat, radius_km=r_km, n_ring=n_ring
            )
            assert res_xyz_100['local_roughness_ratio'] == pytest.approx(
                1.0 - math.cos(r_km / EARTH_RADIUS_KM), rel=2e-2
            )
            assert res_xyz_100['laplacian_norm_median'] == pytest.approx(
                2.0 / (EARTH_RADIUS_KM * EARTH_RADIUS_KM), rel=2e-2
            )
            assert res_xyz_100['curvature_to_gradient_ratio'] == pytest.approx(
                math.sqrt(2.0) / EARTH_RADIUS_KM, rel=2e-2
            )

        res_poles = multiscale_roughness(
            xyz,
            np.array([0.0, 90.0]),
            np.array([90.0, -90.0]),
            radius_km=10.0,
            n_ring=6,
        )
        assert res_poles['laplacian_norm_median'] == pytest.approx(
            2.0 / (EARTH_RADIUS_KM * EARTH_RADIUS_KM), rel=5e-2
        )
        assert res_poles['curvature_to_gradient_ratio'] == pytest.approx(
            math.sqrt(2.0) / EARTH_RADIUS_KM, rel=5e-2
        )

        # Zero encoder returns nan roughness and curvature-to-gradient ratio.
        res_zero = multiscale_roughness(_ConstantEncoder(0.0), lon[:4], lat[:4])
        assert math.isnan(res_zero['local_roughness_ratio'])
        assert res_zero['laplacian_norm_median'] == pytest.approx(0.0)
        assert math.isnan(res_zero['curvature_to_gradient_ratio'])

        # Frequency ordering at r=10 km: xyz < sh40 < nerf.
        res_xyz = multiscale_roughness(xyz, lon, lat, radius_km=10.0)
        res_sh40 = multiscale_roughness(sh40, lon, lat, radius_km=10.0)
        res_nerf = multiscale_roughness(nerf, lon, lat, radius_km=10.0)
        assert res_xyz['local_roughness_ratio'] < res_sh40['local_roughness_ratio']
        assert res_sh40['local_roughness_ratio'] < res_nerf['local_roughness_ratio']
        assert (
            res_xyz['curvature_to_gradient_ratio']
            < res_sh40['curvature_to_gradient_ratio']
            < res_nerf['curvature_to_gradient_ratio']
        )

        # Temporal forwarding.
        rec = _RecordingEncoder()
        res_rec = multiscale_roughness(
            rec, lon[:8], lat[:8], radius_km=10.0, year=2020.0, month=7.0
        )
        assert rec.saw_year
        assert rec.saw_month
        assert all(math.isfinite(v) for v in res_rec.values())

    def test_multiscale_roughness_validation_errors(self) -> None:
        enc = get_model('xyz', device='cpu')
        lon = np.array([0.0, 10.0])
        lat = np.array([0.0, 10.0])
        with pytest.raises(ValueError, match='radius_km'):
            multiscale_roughness(enc, lon, lat, radius_km=0.0)
        with pytest.raises(ValueError, match='n_ring'):
            multiscale_roughness(enc, lon, lat, n_ring=2)
        with pytest.raises(ValueError, match='n_ring'):
            multiscale_roughness(enc, lon, lat, n_ring=cast(Any, True))


class TestAnalyzeGeometry:
    def test_default_and_autograd_modes(self) -> None:
        xyz = get_model('xyz', device='cpu')
        res = analyze_geometry(
            xyz,
            n_points=64,
            eps_km=10.0,
            roughness_radius_km=10.0,
            include_autograd=False,
            land_mask=True,
            seed=0,
        )
        expected_base_keys = {
            'local_lipschitz_median',
            'local_lipschitz_p95',
            'local_lipschitz_max',
            'anisotropy_median',
            'anisotropy_p95',
            'area_distortion_median',
            'dirichlet_energy',
            'land_lipschitz_median',
            'ocean_lipschitz_median',
            'spatial_adaptivity_index',
            'east_norm_median',
            'north_norm_median',
            'ew_ns_ratio',
            'seam_l2_median',
            'baseline_l2_median',
            'seam_jump_ratio',
            'polar_lipschitz_median',
            'equator_lipschitz_median',
            'polar_magnification_ratio',
            'polar_anisotropy_median',
            'equator_anisotropy_median',
            'polar_anisotropy_ratio',
            'local_roughness_ratio',
            'laplacian_norm_median',
            'curvature_to_gradient_ratio',
        }
        assert set(res.keys()) == expected_base_keys
        assert all(math.isfinite(v) for v in res.values())
        assert res['anisotropy_median'] == pytest.approx(1.0, rel=1e-2)
        assert res['ew_ns_ratio'] == pytest.approx(1.0, rel=1e-2)
        assert res['seam_jump_ratio'] == pytest.approx(1.0, rel=1e-2)
        assert res['polar_magnification_ratio'] == pytest.approx(1.0, rel=1e-2)
        assert res['spatial_adaptivity_index'] == pytest.approx(1.0, rel=1e-2)

        rec = _RecordingEncoder()
        res_ad = analyze_geometry(
            rec,
            n_points=16,
            eps_km=10.0,
            roughness_radius_km=10.0,
            include_autograd=True,
            land_mask=False,
            year=2020.0,
            month=5.0,
            seed=0,
        )
        assert rec.saw_year
        assert rec.saw_month
        assert 'ad_fd_discrepancy' in res_ad
        assert 'land_lipschitz_median' not in res_ad
        assert res_ad['ad_fd_discrepancy'] < 0.01

    def test_validation_errors(self) -> None:
        enc = get_model('xyz', device='cpu')
        with pytest.raises(ValueError, match='n_points'):
            analyze_geometry(enc, n_points=0)
        with pytest.raises(ValueError, match='eps_km'):
            analyze_geometry(enc, eps_km=0.0)
        with pytest.raises(ValueError, match='roughness_radius_km'):
            analyze_geometry(enc, roughness_radius_km=-5.0)

    def test_land_only_geometry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from neuralftw.analysis.geometry import _sample_band_land_points
        from neuralftw.viz import make_land_mask

        xyz = get_model('xyz', device='cpu')
        res = analyze_geometry(
            xyz,
            n_points=16,
            eps_km=10.0,
            roughness_radius_km=10.0,
            land_only=True,
            include_antarctica=False,
            seed=0,
        )
        assert 'spatial_adaptivity_index' not in res
        assert res['seam_jump_ratio'] == pytest.approx(1.0, abs=0.05)
        assert res['polar_magnification_ratio'] == pytest.approx(1.0, abs=0.05)

        # Subsampling branch (n_lats < available) AND full-keep branch (n_lats >= available).
        seam_sub = antimeridian_seam_discontinuity(
            xyz, n_lats=5, land_only=True, include_antarctica=False
        )
        assert seam_sub['seam_jump_ratio'] == pytest.approx(1.0, abs=0.05)
        seam_all = antimeridian_seam_discontinuity(
            xyz, n_lats=200, land_only=True, include_antarctica=False
        )
        assert seam_all['seam_jump_ratio'] == pytest.approx(1.0, abs=0.05)

        with pytest.raises(TypeError, match='land_only must be a bool'):
            analyze_geometry(xyz, land_only=cast(Any, 1))

        # Polar and equatorial land sampling strictly returns land points.
        lo_p, la_p = _sample_band_land_points(
            8,
            lat_min=75.0,
            lat_max=90.0,
            symmetric_poles=True,
            include_antarctica=False,
            seed=0,
        )
        assert bool(np.all(make_land_mask(lo_p, la_p, include_antarctica=False)))
        assert bool(np.all(np.abs(la_p) >= 75.0))

        # No land crosses +-180 deg inside [-10, 10] without Antarctica.
        with pytest.raises(ValueError, match='No land latitudes cross'):
            antimeridian_seam_discontinuity(
                xyz, lat_max=10.0, land_only=True, include_antarctica=False
            )

        # Partial-then-complete accumulation path in _sample_band_land_points.
        band_calls = 0

        def _partial_band_mask(
            lon: np.ndarray, lat: np.ndarray, *, include_antarctica: bool = True
        ) -> np.ndarray:
            nonlocal band_calls
            band_calls += 1
            out = np.zeros(np.shape(lon), dtype=bool)
            if band_calls == 1:
                out[0] = True
            else:
                out[:] = True
            return out

        monkeypatch.setattr(
            'neuralftw.analysis.geometry.make_land_mask', _partial_band_mask
        )
        lo_acc, la_acc = _sample_band_land_points(
            4,
            lat_min=75.0,
            lat_max=90.0,
            symmetric_poles=True,
            include_antarctica=False,
            seed=0,
        )
        assert lo_acc.shape == (4,)
        assert la_acc.shape == (4,)

        # Exhausted land band sampler raises ValueError cleanly.
        monkeypatch.setattr(
            'neuralftw.analysis.geometry.make_land_mask',
            lambda lon, lat, include_antarctica=True: np.zeros(
                np.shape(lon), dtype=bool
            ),
        )
        with pytest.raises(ValueError, match='Unable to sample'):
            _sample_band_land_points(
                4,
                lat_min=75.0,
                lat_max=90.0,
                symmetric_poles=True,
                include_antarctica=False,
                seed=0,
            )


def test_top_level_exports() -> None:
    import neuralftw.analysis as analysis_mod
    import neuralftw.analysis.geometry as geom_mod

    for name in geom_mod.__all__:
        assert name in analysis_mod.__all__
        assert getattr(analysis_mod, name) is getattr(geom_mod, name)
