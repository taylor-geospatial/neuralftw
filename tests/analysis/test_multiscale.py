# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import math
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch import Tensor

from neuralftw.analysis import (
    analyze_multiscale,
    multiscale_dimensionality,
    pointwise_local_intrinsic_dim,
    spatial_lid_heterogeneity,
)
from neuralftw.models import LocationEncoder, get_model


class _ConstantEncoder(LocationEncoder):
    """Encoder emitting identical features everywhere."""

    name = 'constant'
    embed_dim = 4

    def __init__(self, fill: float = 1.0) -> None:
        super().__init__(device='cpu', batch_size=4096)
        self.fill = fill

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        return torch.full(
            (coords.shape[0], self.embed_dim), self.fill, dtype=torch.float32
        )


class _ScaledXYZDuckEncoder:
    """Float64 duck-typed XYZ encoder for testing extreme 1e±308/1e±200 invariance."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def encode(self, lon: Any, lat: Any, **kwargs: Any) -> Any:
        lon_r = np.radians(np.asarray(lon, dtype=np.float64))
        lat_r = np.radians(np.asarray(lat, dtype=np.float64))
        cos_lat = np.cos(lat_r)
        xyz = np.column_stack(
            (cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r))
        )
        return xyz * self.scale


class _QuantizedGridEncoder(LocationEncoder):
    """Piecewise-constant coarse grid encoder creating constant local disks."""

    name = 'quantized_grid'
    embed_dim = 3

    def __init__(self, step_deg: float = 15.0) -> None:
        super().__init__(device='cpu', batch_size=4096)
        self.step_deg = step_deg

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        q = torch.floor(coords / self.step_deg) * self.step_deg
        lon_r = torch.deg2rad(q[:, 0])
        lat_r = torch.deg2rad(q[:, 1])
        return torch.stack(
            (
                torch.cos(lat_r) * torch.cos(lon_r),
                torch.cos(lat_r) * torch.sin(lon_r),
                torch.sin(lat_r),
            ),
            dim=1,
        )


class _HemisphereStepEncoder:
    """Two-value step encoder producing all-constant tiny disks while globally non-constant."""

    def encode(self, lon: Any, lat: Any, **kwargs: Any) -> Any:
        lat_arr = np.asarray(lat, dtype=np.float64)
        vals = np.where(lat_arr >= 0.0, 1.0, -1.0)
        return np.column_stack((vals, np.zeros_like(vals)))


class _BimodalAmplitudeEncoder:
    """Northern hemisphere ~1e8 + xyz, southern ~1e-10 * xyz (tests cancellation safety)."""

    def encode(self, lon: Any, lat: Any, **kwargs: Any) -> Any:
        lon_r = np.radians(np.asarray(lon, dtype=np.float64))
        lat_r = np.radians(np.asarray(lat, dtype=np.float64))
        cos_lat = np.cos(lat_r)
        xyz = np.column_stack(
            (cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r))
        )
        north = (np.asarray(lat, dtype=np.float64) > 0.0)[:, None]
        return np.where(north, 1e8 + xyz, 1e-10 * xyz)


class _WhiteNoiseDuckEncoder:
    """Deterministic coordinate-hashed i.i.d. spatial white noise encoder."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, lon: Any, lat: Any, **kwargs: Any) -> Any:
        lon_arr = np.asarray(lon, dtype=np.float64)
        lat_arr = np.asarray(lat, dtype=np.float64)
        seed_int = (
            int(abs(round(float(lon_arr[0] * 1e6 + lat_arr[0] * 1e4)))) + lon_arr.size
        )
        rng = np.random.default_rng(seed_int)
        return rng.standard_normal((lon_arr.size, self.dim))


class _WideSmoothEncoder:
    """High-dimensional smooth encoder (D > n_samples_per_disk) testing q <= D Gram branch."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        rng = np.random.default_rng(123)
        self.proj = rng.standard_normal((3, dim))

    def encode(self, lon: Any, lat: Any, **kwargs: Any) -> Any:
        lon_r = np.radians(np.asarray(lon, dtype=np.float64))
        lat_r = np.radians(np.asarray(lat, dtype=np.float64))
        cos_lat = np.cos(lat_r)
        xyz = np.column_stack(
            (cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r))
        )
        return xyz @ self.proj


class TestPointwiseLID:
    """Tests for Levina-Bickel pointwise LID and spatial_lid_heterogeneity."""

    def test_recovers_known_manifold_dimensions(self) -> None:
        rng = np.random.default_rng(0)
        x1 = rng.uniform(0.0, 1.0, size=(300, 1)) @ rng.normal(size=(1, 5))
        r1 = pointwise_local_intrinsic_dim(x1, k=15, metric='euclidean')
        assert 0.8 <= r1['lid_median'] <= 1.25
        assert r1['zero_distance_fraction'] == 0.0

        x4 = rng.uniform(0.0, 1.0, size=(400, 4)) @ rng.normal(size=(4, 12))
        r4 = pointwise_local_intrinsic_dim(x4, k=20, metric='euclidean')
        assert 3.0 <= r4['lid_median'] <= 4.8
        assert r4['lid_p90_p10_ratio'] >= 1.0

    def test_scale_invariance_1e308_cosine_and_tensor_input(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, 6))
        r_base = pointwise_local_intrinsic_dim(x, k=10, metric='euclidean')
        r_huge = pointwise_local_intrinsic_dim(x * 1e200, k=10, metric='euclidean')
        r_tiny = pointwise_local_intrinsic_dim(x * 1e-200, k=10, metric='euclidean')
        assert r_huge['lid_median'] == pytest.approx(r_base['lid_median'], rel=1e-10)
        assert r_tiny['lid_median'] == pytest.approx(r_base['lid_median'], rel=1e-10)

        # Regression: ±1e308 inputs must not overflow or produce NaN.
        ext = np.array(
            [
                [-1e308, 0.0],
                [1e308, 0.0],
                [0.0, 1e308],
                [0.0, -1e308],
                [0.5e308, 0.5e308],
                [-0.5e308, 0.25e308],
            ]
        )
        r_ext = pointwise_local_intrinsic_dim(ext, k=3, metric='euclidean')
        assert math.isfinite(r_ext['lid_median'])
        assert r_ext['zero_distance_fraction'] == 0.0

        r_cos = pointwise_local_intrinsic_dim(
            torch.from_numpy(x.astype(np.float32)), k=10, metric='cosine'
        )
        assert math.isfinite(r_cos['lid_median'])
        assert r_cos['lid_median'] > 0.0

    def test_constant_and_duplicate_points_handled_cleanly(self) -> None:
        const = np.ones((20, 4), dtype=np.float64)
        res = pointwise_local_intrinsic_dim(const, k=5)
        assert res['zero_distance_fraction'] == 1.0
        assert math.isnan(res['lid_median'])
        assert math.isnan(res['lid_p90_p10_ratio'])

        rng = np.random.default_rng(2)
        x = rng.normal(size=(30, 3))
        x[0] = x[1]
        res_dup = pointwise_local_intrinsic_dim(x, k=5)
        assert 0.0 < res_dup['zero_distance_fraction'] < 0.5
        assert math.isfinite(res_dup['lid_median'])

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match='at least 3 samples'):
            pointwise_local_intrinsic_dim(np.ones((2, 3)), k=2)
        with pytest.raises(ValueError, match='integer >= 2'):
            pointwise_local_intrinsic_dim(np.ones((10, 3)), k=1)
        with pytest.raises(ValueError, match='<= 9'):
            pointwise_local_intrinsic_dim(np.ones((10, 3)), k=10)
        with pytest.raises(ValueError, match="metric must be 'cosine'"):
            pointwise_local_intrinsic_dim(
                np.ones((10, 3)), k=3, metric=cast(Any, 'manhattan')
            )

    def test_spatial_lid_heterogeneity_on_xyz_and_bool_validation(self) -> None:
        xyz = get_model('xyz', device='cpu')
        res = spatial_lid_heterogeneity(xyz, n_points=256, k=15, seed=0)
        assert 1.6 <= res['lid_median'] <= 2.6
        assert 0.75 <= res['lid_land_ocean_ratio'] <= 1.35
        assert res['n_land'] + res['n_ocean'] == 256
        assert res['n_points'] == 256

        with pytest.raises(TypeError, match='include_antarctica must be a bool'):
            spatial_lid_heterogeneity(
                xyz, n_points=32, k=5, include_antarctica=cast(Any, 'false')
            )


class TestMultiscaleDimensionality:
    """Tests and bug regressions for multiscale_dimensionality and analyze_multiscale."""

    def test_xyz_exact_2d_local_extreme_scales_and_order_independence(self) -> None:
        base = multiscale_dimensionality(
            cast(Any, _ScaledXYZDuckEncoder(1.0)),
            radii_km=(10.0, 500.0, 2000.0),
            n_centers=32,
            n_samples_per_disk=12,
            n_global=256,
            seed=0,
        )
        # Reversed radii order + ndarray input must yield bit-identical results.
        reversed_out = multiscale_dimensionality(
            cast(Any, _ScaledXYZDuckEncoder(1.0)),
            radii_km=np.array([2000.0, 10.0, 500.0]),
            n_centers=32,
            n_samples_per_disk=12,
            n_global=256,
            seed=0,
        )
        assert reversed_out['radii_km'] == [10.0, 500.0, 2000.0]
        for rad in (10.0, 500.0, 2000.0):
            assert reversed_out['per_scale'][rad] == pytest.approx(
                base['per_scale'][rad]
            )

        # Extreme scales including ±1e308 and 1e-200 must remain exact without overflow/underflow.
        for scale in (1e308, 1e200, 1e-200):
            scaled = multiscale_dimensionality(
                cast(Any, _ScaledXYZDuckEncoder(scale)),
                radii_km=(10.0, 500.0, 2000.0),
                n_centers=32,
                n_samples_per_disk=12,
                n_global=256,
                seed=0,
            )
            assert scaled['per_scale'][10.0][
                'within_variance_fraction'
            ] == pytest.approx(
                base['per_scale'][10.0]['within_variance_fraction'], rel=1e-10
            )
            assert scaled['per_scale'][10.0][
                'local_effective_rank_median'
            ] == pytest.approx(
                base['per_scale'][10.0]['local_effective_rank_median'], rel=1e-10
            )

        s10 = base['per_scale'][10.0]
        s2000 = base['per_scale'][2000.0]
        assert s10['within_variance_fraction'] < s2000['within_variance_fraction']
        assert 1.5 <= s10['local_effective_rank_median'] <= 2.2
        assert s10['constant_disk_fraction'] == 0.0

    def test_unbiased_ddof1_white_noise_and_bimodal_cancellation_regressions(
        self,
    ) -> None:
        # Regression: unbiased ddof=1 within_variance_fraction ~ 1.0 even at q=2 on white noise.
        res_noise = multiscale_dimensionality(
            cast(Any, _WhiteNoiseDuckEncoder(dim=16)),
            radii_km=(100.0,),
            n_centers=128,
            n_samples_per_disk=2,
            n_global=512,
            seed=0,
        )
        assert 0.85 <= res_noise['per_scale'][100.0]['within_variance_fraction'] <= 1.15

        # Regression: bimodal 1e8 vs 1e-10 hemispheres must not cancel southern disks to 0.
        res_bimodal = multiscale_dimensionality(
            cast(Any, _BimodalAmplitudeEncoder()),
            radii_km=(10.0,),
            n_centers=32,
            n_samples_per_disk=8,
            n_global=128,
            seed=0,
        )
        assert res_bimodal['per_scale'][10.0]['constant_disk_fraction'] == 0.0
        assert (
            1.5 <= res_bimodal['per_scale'][10.0]['local_effective_rank_median'] <= 2.2
        )

    def test_constant_quantized_all_constant_disks_and_wide_encoders(self) -> None:
        res_const = multiscale_dimensionality(
            _ConstantEncoder(),
            radii_km=(10.0,),
            n_centers=8,
            n_samples_per_disk=4,
            n_global=32,
        )
        assert res_const['per_scale'][10.0]['constant_disk_fraction'] == 1.0
        assert math.isnan(res_const['per_scale'][10.0]['within_variance_fraction'])
        assert res_const['per_scale'][10.0]['local_effective_rank_median'] == 0.0

        # Non-constant globally, yet every tiny 0.01 km disk stays in one hemisphere.
        res_hemi = multiscale_dimensionality(
            cast(Any, _HemisphereStepEncoder()),
            radii_km=(0.01,),
            n_centers=4,
            n_samples_per_disk=4,
            n_global=32,
            seed=0,
        )
        assert res_hemi['per_scale'][0.01]['constant_disk_fraction'] == 1.0
        assert res_hemi['per_scale'][0.01]['local_effective_rank_median'] == 0.0

        # Coarse quantized grid yields high constant_disk_fraction at 10 km.
        res_grid = multiscale_dimensionality(
            _QuantizedGridEncoder(step_deg=15.0),
            radii_km=(10.0, 2000.0),
            n_centers=24,
            n_samples_per_disk=8,
            n_global=128,
            seed=0,
        )
        assert res_grid['per_scale'][10.0]['constant_disk_fraction'] > 0.5
        assert (
            res_grid['per_scale'][10.0]['local_effective_rank_median']
            < res_grid['per_scale'][2000.0]['local_effective_rank_median']
        )

        # Wide smooth encoder (D=32 >= q=8) covers the q <= dim Gram branch.
        res_wide = multiscale_dimensionality(
            cast(Any, _WideSmoothEncoder(dim=32)),
            radii_km=(100.0,),
            n_centers=16,
            n_samples_per_disk=8,
            n_global=64,
            seed=0,
        )
        assert 1.5 <= res_wide['per_scale'][100.0]['local_effective_rank_median'] <= 2.2

    def test_analyze_multiscale_wrapper_and_validation(self) -> None:
        xyz = get_model('xyz', device='cpu')
        res = analyze_multiscale(
            xyz,
            radii_km=(500.0, 50.0),
            n_centers=16,
            n_samples_per_disk=8,
            n_points=64,
            lid_k=10,
            seed=0,
        )
        assert res['radii_km'] == [50.0, 500.0]
        assert 'lid' in res
        assert 'per_scale' in res
        assert res['lid']['n_points'] == 64

        with pytest.raises(ValueError, match='non-empty 1D sequence'):
            multiscale_dimensionality(xyz, radii_km=())
        with pytest.raises(TypeError, match='non-empty 1D sequence'):
            multiscale_dimensionality(xyz, radii_km=cast(Any, '10'))
        with pytest.raises(ValueError, match='non-empty 1D sequence'):
            multiscale_dimensionality(xyz, radii_km=cast(Any, np.ones((2, 2))))
        with pytest.raises(TypeError, match='non-empty 1D sequence'):
            multiscale_dimensionality(xyz, radii_km=cast(Any, {10.0, 100.0}))
        with pytest.raises(ValueError, match='finite and positive'):
            multiscale_dimensionality(xyz, radii_km=(0.0,))
        with pytest.raises(ValueError, match='finite and positive'):
            multiscale_dimensionality(xyz, radii_km=(cast(Any, True),))
        with pytest.raises(ValueError, match='finite and positive'):
            multiscale_dimensionality(xyz, radii_km=(cast(Any, '10.0'),))
        with pytest.raises(ValueError, match='pi \\* R'):
            multiscale_dimensionality(xyz, radii_km=(25000.0,))
        with pytest.raises(ValueError, match='duplicate'):
            multiscale_dimensionality(xyz, radii_km=(10.0, 10.0))
        with pytest.raises(TypeError, match='include_antarctica must be a bool'):
            multiscale_dimensionality(xyz, include_antarctica=cast(Any, 'false'))
        with pytest.raises(TypeError, match='land_only must be a bool'):
            multiscale_dimensionality(xyz, land_only=cast(Any, 1))
        with pytest.raises(TypeError, match='land_only must be a bool'):
            spatial_lid_heterogeneity(xyz, land_only=cast(Any, 1))
        with pytest.raises(TypeError, match='land_only must be a bool'):
            analyze_multiscale(xyz, land_only=cast(Any, 1))

    def test_land_only_multiscale_and_lid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """land_only=True restricts all coordinates to land and handles island fallbacks."""
        from neuralftw.analysis.multiscale import _sample_land_disks
        from neuralftw.viz import make_land_mask

        seen_coords: list[tuple[np.ndarray, np.ndarray]] = []
        xyz = get_model('xyz', device='cpu')

        class _CheckingEncoder:
            def encode(
                self,
                lon: np.ndarray,
                lat: np.ndarray,
                year: np.ndarray | None = None,
                month: np.ndarray | None = None,
            ) -> np.ndarray:
                seen_coords.append((np.asarray(lon), np.asarray(lat)))
                return xyz.encode(lon, lat)

        enc = cast(Any, _CheckingEncoder())
        lid_res = spatial_lid_heterogeneity(
            enc, n_points=32, k=8, land_only=True, include_antarctica=False, seed=0
        )
        assert lid_res['land_only'] is True
        assert lid_res['n_land'] == 32
        assert lid_res['n_ocean'] == 0
        assert lid_res['lid_land_median'] == lid_res['lid_median']
        assert math.isnan(lid_res['lid_ocean_median'])
        assert math.isnan(lid_res['lid_land_ocean_ratio'])

        ms_res = multiscale_dimensionality(
            enc,
            radii_km=(10.0, 200.0),
            n_centers=8,
            n_samples_per_disk=6,
            n_global=32,
            land_only=True,
            include_antarctica=False,
            seed=0,
        )
        assert ms_res['land_only'] is True
        for rad in (10.0, 200.0):
            s = ms_res['per_scale'][rad]
            assert math.isnan(s['local_effective_rank_ocean'])
            assert math.isnan(s['local_effective_rank_land_ocean_ratio'])
            assert s['local_effective_rank_land'] == s['local_effective_rank_median']

        am_res = analyze_multiscale(
            enc,
            radii_km=(10.0,),
            n_centers=6,
            n_samples_per_disk=6,
            n_points=32,
            lid_k=8,
            land_only=True,
            include_antarctica=False,
            seed=0,
        )
        assert am_res['land_only'] is True
        assert am_res['lid']['land_only'] is True
        for lo, la in seen_coords:
            assert bool(np.all(make_land_mask(lo, la, include_antarctica=False)))

        # Constant encoder with land_only=True hits constant-disk branch cleanly.
        const_res = multiscale_dimensionality(
            _ConstantEncoder(),
            radii_km=(10.0,),
            n_centers=4,
            n_samples_per_disk=4,
            n_global=16,
            land_only=True,
            include_antarctica=False,
            seed=0,
        )
        assert const_res['land_only'] is True
        assert math.isnan(const_res['per_scale'][10.0]['local_effective_rank_ocean'])
        assert const_res['per_scale'][10.0]['constant_disk_fraction'] == 1.0

        # Tiny-island fallback branches in _sample_land_disks: 1) partial hits, 2) zero hits.
        call_count = 0

        def _sparse_mask(
            lon: np.ndarray, lat: np.ndarray, *, include_antarctica: bool = True
        ) -> np.ndarray:
            nonlocal call_count
            call_count += 1
            out = np.zeros(lon.shape, dtype=bool)
            if call_count == 1:
                out[0, 0] = True
            return out

        monkeypatch.setattr(
            'neuralftw.analysis.multiscale.make_land_mask', _sparse_mask
        )
        dlon, dlat = _sample_land_disks(
            np.array([10.0, 20.0]),
            np.array([50.0, 45.0]),
            100.0,
            4,
            include_antarctica=False,
            seed=0,
        )
        assert dlon.shape == (2, 4)
        assert np.all(dlon[1] == 20.0)
        assert np.all(dlat[1] == 45.0)
        assert np.all(dlon[0] == dlon[0, 0])
