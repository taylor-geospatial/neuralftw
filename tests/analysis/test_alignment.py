# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import math
from typing import Any, cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from neuralftw.analysis import (
    analyze_alignment,
    cross_model_alignment,
    geo_information_imbalance,
    information_imbalance,
    linear_cka,
    mutual_knn_alignment,
)
from neuralftw.analysis.alignment import _sample_equal_area_points, _sample_land_points
from neuralftw.analysis.spectral import _lonlat_to_unit_xyz
from neuralftw.models import LocationEncoder, get_model


class _ConstantEncoder(LocationEncoder):
    """Encoder emitting a constant embedding vector everywhere."""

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


class _LatOnlyEncoder(LocationEncoder):
    """Many-to-one climate-like encoder depending solely on latitude."""

    name = 'lat_only'
    embed_dim = 3

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=4096)

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        lat_r = torch.deg2rad(coords[:, 1].to(dtype=torch.float64))
        feat = torch.stack(
            (torch.sin(lat_r), torch.cos(lat_r), torch.sin(2.0 * lat_r)), dim=1
        )
        return feat.to(dtype=torch.float32)


class _TemporalSubmoduleEncoder(LocationEncoder):
    """Encoder with mixed submodule train/eval modes recording temporal args."""

    name = 'temporal_check'
    embed_dim = 4

    def __init__(self) -> None:
        super().__init__(device='cpu', batch_size=4096)
        self.sub_train = nn.Linear(2, 2)
        self.sub_eval = nn.Linear(2, 2)
        self.seen_years: list[float] = []
        self.seen_months: list[float] = []
        self.saw_sub_training: list[bool] = []
        self.saw_inference_mode: list[bool] = []

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        self.saw_sub_training.append(self.sub_train.training)
        self.saw_inference_mode.append(torch.is_inference_mode_enabled())
        lon_r = torch.deg2rad(coords[:, 0])
        lat_r = torch.deg2rad(coords[:, 1])
        y_shift = 0.0
        m_shift = 0.0
        if year is not None:
            self.seen_years.append(float(year[0].item()))
            y_shift = float(year[0].item()) * 1e-4
        if month is not None:
            self.seen_months.append(float(month[0].item()))
            m_shift = float(month[0].item()) * 1e-2
        return torch.stack(
            (
                torch.cos(lat_r) * torch.cos(lon_r) + y_shift,
                torch.cos(lat_r) * torch.sin(lon_r) + m_shift,
                torch.sin(lat_r),
                torch.cos(2.0 * lat_r),
            ),
            dim=1,
        )


class _BadCountDuckEncoder:
    """Duck-typed encoder returning the wrong number of rows."""

    def encode(
        self, lon: NDArray[np.float64], lat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.ones((lon.shape[0] + 1, 3), dtype=np.float64)


class _ValidDuckEncoder:
    """Minimal non-nn.Module duck-typed encoder (mirrors ONNXLocationEncoder)."""

    def encode(
        self, lon: NDArray[np.float64], lat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return _lonlat_to_unit_xyz(lon, lat)


class TestMutualKNNAndInfoImbalance:
    """Mathematical invariants and hardened regression tests for Tier 1."""

    def test_identical_and_orthogonal_invariance(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(64, 8))
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        y = x @ q

        for metric in ('cosine', 'euclidean'):
            m_val = cast(Any, metric)
            assert mutual_knn_alignment(x, y, k=5, metric=m_val) == pytest.approx(1.0)
            imb_xy = information_imbalance(x, y, k=1, metric=m_val)
            imb_yx = information_imbalance(y, x, k=1, metric=m_val)
            assert imb_xy == pytest.approx(2.0 / 64.0)
            assert imb_yx == pytest.approx(2.0 / 64.0)

    def test_tensor_inputs_extreme_scales_and_1e308_overflow_safety(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(40, 6))
        x_t = torch.from_numpy(x.astype(np.float32))
        x_huge = x * 1e200
        x_tiny = x * 1e-200

        for metric in ('cosine', 'euclidean'):
            m_val = cast(Any, metric)
            assert mutual_knn_alignment(x, x_huge, k=4, metric=m_val) == pytest.approx(
                1.0
            )
            assert mutual_knn_alignment(x, x_tiny, k=4, metric=m_val) == pytest.approx(
                1.0
            )
            assert information_imbalance(
                x_huge, x_tiny, k=2, metric=m_val
            ) == pytest.approx(3.0 / 40.0)
        assert mutual_knn_alignment(
            x_t, x_t, k=cast(Any, np.int64(4))
        ) == pytest.approx(1.0)

        # Regression: ±1e308 finite inputs must not overflow to inf/NaN/ZeroDivisionError.
        ext = np.array([[-1e308, 0.0], [1e308, 0.0], [0.0, 1e308], [0.0, -1e308]])
        unit_sq = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        for metric in ('cosine', 'euclidean'):
            m_val = cast(Any, metric)
            assert mutual_knn_alignment(
                ext, unit_sq, k=1, metric=m_val
            ) == pytest.approx(
                mutual_knn_alignment(unit_sq, unit_sq, k=1, metric=m_val)
            )
            assert information_imbalance(
                ext, unit_sq, k=1, metric=m_val
            ) == pytest.approx(
                information_imbalance(unit_sq, unit_sq, k=1, metric=m_val)
            )

    def test_collinear_rays_poles_and_symmetric_geometries_exact_ties(self) -> None:
        # Regression: collinear positive rays are identical in cosine space (1-ULP noise
        # must not break exact tie-averaging).
        rng = np.random.default_rng(11)
        ray = rng.uniform(0.5, 5.0, size=(30, 1)) * np.array(
            [[1.0, 2.0, 3.0, 5.0, 7.0]]
        )
        rand = rng.normal(size=(30, 5))
        assert mutual_knn_alignment(ray, ray, k=5, metric='cosine') == pytest.approx(
            5.0 / 29.0
        )
        assert information_imbalance(ray, ray, k=1, metric='cosine') == pytest.approx(
            1.0
        )
        assert information_imbalance(rand, ray, k=1, metric='cosine') == pytest.approx(
            1.0
        )

        # Regression: 32-gon circle and 6x6 grid stay bit-exact under row permutation
        # and orthogonal rotation.
        theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        circ = np.column_stack((np.cos(theta), np.sin(theta)))
        q2, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        perm = rng.permutation(32)
        y32 = rng.normal(size=(32, 3))
        assert mutual_knn_alignment(
            circ, circ, k=1, metric='euclidean'
        ) == pytest.approx(0.5)
        assert mutual_knn_alignment(
            circ, circ @ q2, k=1, metric='euclidean'
        ) == pytest.approx(0.5)
        assert mutual_knn_alignment(
            circ, y32, k=1, metric='euclidean'
        ) == pytest.approx(
            mutual_knn_alignment(circ[perm], y32[perm], k=1, metric='euclidean')
        )
        assert information_imbalance(
            circ, y32, k=1, metric='euclidean'
        ) == pytest.approx(
            information_imbalance(circ[perm], y32[perm], k=1, metric='euclidean')
        )

        # Regression: equatorial 8-point octagon exact analytical self-imbalance = 3/8.
        lons = np.array([0.0, 180.0, 90.0, -90.0, 45.0, -135.0, 135.0, -45.0])
        lats = np.zeros(8, dtype=np.float64)
        res_oct = geo_information_imbalance(
            _lonlat_to_unit_xyz(lons, lats), lons, lats, k=1
        )
        assert res_oct['imbalance_emb_to_geo'] == pytest.approx(0.375)
        assert res_oct['imbalance_geo_to_emb'] == pytest.approx(0.375)

        # Regression: duplicate North Pole points (lat=90, varying lon) collapse exactly.
        # 6 poles tie at rank avg 3.0; 4 equatorial 90-deg points each tie 8 neighbors at sqrt(2) (avg 4.5)
        # -> exact analytical imbalance = (2 / 10) * (6*3.0 + 4*4.5) / 10 = 0.72.
        lon_p = np.array(
            [0.0, 60.0, 120.0, 180.0, -120.0, -60.0, 0.0, 90.0, 180.0, -90.0]
        )
        lat_p = np.array([90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 0.0, 0.0, 0.0, 0.0])
        exact_pole_emb = np.vstack(
            (
                np.tile([0.0, 0.0, 1.0], (6, 1)),
                np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                    ]
                ),
            )
        )
        res_pole = geo_information_imbalance(exact_pole_emb, lon_p, lat_p, k=1)
        assert res_pole['imbalance_emb_to_geo'] == pytest.approx(0.72)
        assert res_pole['imbalance_geo_to_emb'] == pytest.approx(0.72)

    def test_directional_asymmetry_subsumption(self) -> None:
        rng = np.random.default_rng(2)
        u = rng.uniform(-1.0, 1.0, size=(200, 1))
        v = rng.uniform(-1.0, 1.0, size=(200, 1))
        full = np.hstack([u, v])

        d_full_to_proj = information_imbalance(full, u, k=1, metric='euclidean')
        d_proj_to_full = information_imbalance(u, full, k=1, metric='euclidean')
        assert d_full_to_proj < 0.15
        assert d_proj_to_full > 0.50
        assert d_proj_to_full - d_full_to_proj > 0.35

    def test_constant_near_parallel_and_zero_norm_rows(self) -> None:
        rng = np.random.default_rng(3)
        n = 30
        k = 5
        x = rng.normal(size=(n, 4))
        const = np.ones((n, 4), dtype=np.float64)

        for metric in ('cosine', 'euclidean'):
            m_val = cast(Any, metric)
            assert mutual_knn_alignment(const, x, k=k, metric=m_val) == pytest.approx(
                k / (n - 1)
            )
            assert mutual_knn_alignment(
                const, const, k=k, metric=m_val
            ) == pytest.approx(k / (n - 1))
            assert information_imbalance(const, x, k=1, metric=m_val) == pytest.approx(
                1.0
            )
            assert information_imbalance(x, const, k=1, metric=m_val) == pytest.approx(
                1.0
            )

        # Single near-parallel pair exercises the selective cosine chord refinement branch.
        x_near = x.copy()
        x_near[1] = x_near[0] + 1e-6 * rng.normal(size=4)
        assert mutual_knn_alignment(
            x_near, x_near, k=3, metric='cosine'
        ) == pytest.approx(1.0)

        # Zero-norm rows in cosine metric stay finite and consistent.
        x_zero = rng.normal(size=(24, 5))
        x_zero[0] = 0.0
        x_zero[1] = 0.0
        mk = mutual_knn_alignment(x_zero, x_zero, k=3, metric='cosine')
        imb = information_imbalance(x_zero, x_zero, k=1, metric='cosine')
        assert math.isfinite(mk)
        assert 0.9 <= mk <= 1.0
        assert math.isfinite(imb)
        assert imb < 0.2

    def test_validation_errors(self) -> None:
        x = np.ones((10, 3), dtype=np.float64)
        y = np.ones((10, 3), dtype=np.float64)

        with pytest.raises(ValueError, match='real numeric'):
            mutual_knn_alignment(np.ones((10, 3), dtype=bool), y)
        with pytest.raises(ValueError, match='real numeric'):
            mutual_knn_alignment(torch.ones((10, 3), dtype=torch.bool), y)
        with pytest.raises(ValueError, match='real numeric'):
            mutual_knn_alignment(cast(Any, x.astype(np.complex128)), y)
        with pytest.raises(ValueError, match='real numeric'):
            mutual_knn_alignment(torch.ones((10, 3), dtype=torch.complex64), y)
        with pytest.raises(ValueError, match='real numeric'):
            mutual_knn_alignment(cast(Any, np.full((10, 3), '1.0')), y)
        with pytest.raises(ValueError, match='2D array'):
            mutual_knn_alignment(np.ones((10,)), y)
        with pytest.raises(ValueError, match='2D array'):
            mutual_knn_alignment(np.ones((1, 3)), np.ones((1, 3)))
        bad = x.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match='finite'):
            mutual_knn_alignment(bad, y)
        with pytest.raises(ValueError, match='same number of samples'):
            mutual_knn_alignment(x, np.ones((8, 3)))
        with pytest.raises(ValueError, match='same number of samples'):
            information_imbalance(x, np.ones((8, 3)))
        with pytest.raises(ValueError, match='integer >= 1'):
            mutual_knn_alignment(x, y, k=0)
        with pytest.raises(ValueError, match='integer >= 1'):
            mutual_knn_alignment(x, y, k=cast(Any, True))
        with pytest.raises(ValueError, match='integer >= 1'):
            mutual_knn_alignment(x, y, k=cast(Any, 1.5))
        with pytest.raises(ValueError, match='<= 9'):
            mutual_knn_alignment(x, y, k=10)
        with pytest.raises(ValueError, match="metric must be 'cosine'"):
            mutual_knn_alignment(x, y, k=2, metric=cast(Any, 'l1'))


class TestGeoAndCrossModelAlignment:
    """Tests for geo_information_imbalance, cross_model_alignment, and analyze_alignment."""

    def test_geo_imbalance_bijective_vs_semantic_aliasing(self) -> None:
        lon, lat = _sample_equal_area_points(128, jitter_fraction=0.5, seed=0)
        xyz = _lonlat_to_unit_xyz(lon, lat)

        res_xyz = geo_information_imbalance(xyz, lon, lat, k=1)
        assert set(res_xyz.keys()) == {
            'imbalance_emb_to_geo',
            'imbalance_geo_to_emb',
            'imbalance_asymmetry',
        }
        assert res_xyz['imbalance_emb_to_geo'] == pytest.approx(2.0 / 128.0)
        assert res_xyz['imbalance_geo_to_emb'] == pytest.approx(2.0 / 128.0)
        assert res_xyz['imbalance_asymmetry'] == pytest.approx(0.0)

        lat_emb = _LatOnlyEncoder().encode(lon, lat)
        res_lat = geo_information_imbalance(lat_emb, lon, lat, k=1)
        assert res_lat['imbalance_emb_to_geo'] > 0.45
        assert res_lat['imbalance_geo_to_emb'] < 0.25
        assert res_lat['imbalance_asymmetry'] > 0.25

        with pytest.raises(ValueError, match='same length'):
            geo_information_imbalance(xyz[:10], lon, lat)
        with pytest.raises(ValueError, match='real numeric 1D arrays'):
            geo_information_imbalance(
                xyz[:4], cast(Any, np.ones(4, dtype=bool)), lat[:4]
            )

    def test_cross_model_alignment_matches_pairwise_for_all_width_combinations(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        n = 24
        # Includes both narrow-first and wide-first ordering + wide-wide + constant
        # to cover all 4 CKA Gram-vs-primal multiplication branches.
        embs = {
            'wide_a': rng.normal(size=(n, 48)),
            'low_a': rng.normal(size=(n, 4)),
            'wide_b': rng.normal(size=(n, 64)),
            'low_b': rng.normal(size=(n, 6)),
            'const': np.ones((n, 5), dtype=np.float64),
        }
        res = cross_model_alignment(embs, k_knn=5, k_imbalance=2, metric='cosine')
        assert res['model_names'] == ['wide_a', 'low_a', 'wide_b', 'low_b', 'const']

        cka = res['linear_cka']
        mknn = res['mutual_knn']
        imb = res['information_imbalance']
        np.testing.assert_allclose(cka[:4, :4], cka[:4, :4].T, atol=1e-12)
        np.testing.assert_allclose(mknn, mknn.T, atol=1e-12)
        assert np.all(np.isnan(cka[4, :]))
        assert np.all(np.isnan(cka[:, 4]))
        for i, ni in enumerate(res['model_names']):
            for j, nj in enumerate(res['model_names']):
                expected_cka = linear_cka(embs[ni], embs[nj])
                if math.isnan(expected_cka):
                    assert math.isnan(cka[i, j])
                else:
                    assert cka[i, j] == pytest.approx(expected_cka, abs=1e-12)
                assert mknn[i, j] == pytest.approx(
                    mutual_knn_alignment(embs[ni], embs[nj], k=5, metric='cosine'),
                    abs=1e-12,
                )
                assert imb[i, j] == pytest.approx(
                    information_imbalance(embs[ni], embs[nj], k=2, metric='cosine'),
                    abs=1e-12,
                )

        # k_knn == k_imbalance reuse branch.
        res_eq = cross_model_alignment(
            {'a': embs['low_a'], 'b': embs['wide_a']}, k_knn=4, k_imbalance=4
        )
        assert res_eq['mutual_knn'][0, 1] == pytest.approx(
            mutual_knn_alignment(embs['low_a'], embs['wide_a'], k=4), abs=1e-12
        )

        with pytest.raises(ValueError, match='non-empty mapping'):
            cross_model_alignment({})
        with pytest.raises(ValueError, match='non-empty mapping'):
            cross_model_alignment(cast(Any, [('a', embs['low_a'])]))
        with pytest.raises(ValueError, match='same sample count'):
            cross_model_alignment({'a': np.ones((10, 2)), 'b': np.ones((12, 2))})

    def test_analyze_alignment_global_land_submodules_and_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        xyz_enc = get_model('xyz', device='cpu')
        lat_enc = _LatOnlyEncoder()
        temp_enc = _TemporalSubmoduleEncoder()
        const_enc = _ConstantEncoder()
        duck_enc = _ValidDuckEncoder()

        # Mixed submodule train/eval state: parent eval, one child train, one child eval.
        temp_enc.eval()
        temp_enc.sub_train.train()
        temp_enc.sub_eval.eval()

        out = analyze_alignment(
            {
                'xyz': xyz_enc,
                'lat': lat_enc,
                'temp': temp_enc,
                'const': const_enc,
                'duck': cast(Any, duck_enc),
            },
            n_points=48,
            k_knn=5,
            k_imbalance=1,
            land_only=False,
            temporal_kwargs={'temp': {'year': 2020.0, 'month': 6.0}},
            seed=0,
        )
        assert out['n_points'] == 48
        assert out['land_only'] is False
        assert out['lon'].shape == (48,)
        assert out['lat'].shape == (48,)
        assert temp_enc.seen_years == [2020.0]
        assert temp_enc.seen_months == [6.0]
        # Submodule was switched to eval + inference_mode during encode and restored after.
        assert temp_enc.saw_sub_training == [False]
        assert temp_enc.saw_inference_mode == [True]
        assert temp_enc.training is False
        assert temp_enc.sub_train.training is True
        assert temp_enc.sub_eval.training is False
        assert out['geo_imbalance']['xyz']['imbalance_asymmetry'] == pytest.approx(0.0)
        assert out['geo_imbalance']['lat']['imbalance_asymmetry'] > 0.1
        assert out['linear_cka'][0, 4] == pytest.approx(1.0)

        # Land-only sweep.
        out_land = analyze_alignment(
            {'xyz': xyz_enc, 'lat': lat_enc},
            n_points=32,
            k_knn=4,
            k_imbalance=1,
            land_only=True,
            include_antarctica=False,
            seed=1,
        )
        assert out_land['land_only'] is True
        assert out_land['lon'].shape == (32,)

        # Unjittered Fibonacci helper + land retry loop + max_attempts cap.
        lon0, lat0 = _sample_equal_area_points(16, jitter_fraction=0.0, seed=0)
        assert lon0.shape == (16,)
        assert lat0.shape == (16,)

        calls = {'count': 0}
        real_mask = __import__(
            'neuralftw.analysis.alignment', fromlist=['make_land_mask']
        ).make_land_mask

        def _flaky_mask(
            lo: NDArray[np.float64], la: NDArray[np.float64], **kw: Any
        ) -> NDArray[np.bool_]:
            calls['count'] += 1
            if calls['count'] == 1:
                return np.zeros(lo.shape[0], dtype=bool)
            return real_mask(lo, la, **kw)

        monkeypatch.setattr('neuralftw.analysis.alignment.make_land_mask', _flaky_mask)
        lo_r, la_r = _sample_land_points(8, include_antarctica=True, seed=0)
        assert calls['count'] == 2
        assert lo_r.shape == (8,)
        assert la_r.shape == (8,)

        monkeypatch.setattr(
            'neuralftw.analysis.alignment.make_land_mask',
            lambda lo, la, **kw: np.zeros(lo.shape[0], dtype=bool),
        )
        monkeypatch.setattr('neuralftw.analysis.alignment._MAX_LAND_ATTEMPTS', 2)
        with pytest.raises(RuntimeError, match='Unable to sample'):
            _sample_land_points(8, include_antarctica=True, seed=0)

        # Strict validation errors.
        with pytest.raises(ValueError, match='non-empty mapping'):
            analyze_alignment({})
        with pytest.raises(ValueError, match='non-empty mapping'):
            analyze_alignment(cast(Any, [xyz_enc]))
        with pytest.raises(TypeError, match='land_only must be a bool'):
            analyze_alignment(
                {'xyz': xyz_enc}, n_points=10, k_knn=2, land_only=cast(Any, 'false')
            )
        with pytest.raises(TypeError, match='include_antarctica must be a bool'):
            analyze_alignment(
                {'xyz': xyz_enc},
                n_points=10,
                k_knn=2,
                include_antarctica=cast(Any, 'no'),
            )
        with pytest.raises(TypeError, match='temporal_kwargs must be a mapping'):
            analyze_alignment(
                {'xyz': xyz_enc}, n_points=10, k_knn=2, temporal_kwargs=cast(Any, [])
            )
        with pytest.raises(ValueError, match='unknown encoder name'):
            analyze_alignment(
                {'xyz': xyz_enc},
                n_points=10,
                k_knn=2,
                temporal_kwargs={'typo': {'year': 2020.0}},
            )
        with pytest.raises(TypeError, match='must be a mapping'):
            analyze_alignment(
                {'xyz': xyz_enc},
                n_points=10,
                k_knn=2,
                temporal_kwargs=cast(Any, {'xyz': 2020.0}),
            )
        with pytest.raises(ValueError, match='unsupported keys'):
            analyze_alignment(
                {'xyz': xyz_enc},
                n_points=10,
                k_knn=2,
                temporal_kwargs={'xyz': {'day': 15.0}},
            )
        with pytest.raises(ValueError, match='finite float'):
            analyze_alignment(
                {'temp': temp_enc},
                n_points=10,
                k_knn=2,
                temporal_kwargs={'temp': {'year': cast(Any, True)}},
            )
        with pytest.raises(ValueError, match='finite float'):
            analyze_alignment(
                {'temp': temp_enc},
                n_points=10,
                k_knn=2,
                temporal_kwargs={'temp': {'year': cast(Any, '2020')}},
            )
        with pytest.raises(ValueError, match='finite float'):
            analyze_alignment(
                {'temp': temp_enc},
                n_points=10,
                k_knn=2,
                temporal_kwargs={'temp': {'year': float('nan')}},
            )
        with pytest.raises(ValueError, match='returned 11 embeddings'):
            analyze_alignment(
                {'bad': cast(Any, _BadCountDuckEncoder())}, n_points=10, k_knn=2
            )
