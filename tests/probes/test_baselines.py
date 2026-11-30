# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Unit tests for Spherical Matern Nystrom, rotated-coord GBM, and RFSI probes."""

import numpy as np
import pytest
import torch

from neuralftw.probes import gbm_probe_score, matern_probe_score, rfsi_probe_score
from neuralftw.probes.baselines import _float64_device
from neuralftw.probes.splits import spatial_fold_ids


def _make_smooth_geo_dataset(
    n: int = 80, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lat = rng.uniform(-50.0, 50.0, size=n)
    lon = rng.uniform(-120.0, 120.0, size=n)
    y_reg = np.cos(np.radians(lat)) * 20.0 + 5.0 * np.sin(np.radians(lon))
    y_cls = (y_reg > np.median(y_reg)).astype(np.int64)
    return lat, lon, y_reg, y_cls


class TestMaternProbeScore:
    def test_regression_cv_and_reg_metrics(self) -> None:
        lat, lon, y_reg, _ = _make_smooth_geo_dataset(n=70, seed=1)
        reg_metrics: list[dict[str, float]] = []
        mean_r2, fold_scores = matern_probe_score(
            lat,
            lon,
            y_reg,
            task_type='regression',
            n_landmarks=32,
            lengthscales_km=(500.0, 3000.0),
            nus=(0.5, 1.5, 2.5),
            alphas=(1e-2, 1.0),
            folds=3,
            seed=0,
            reg_metrics=reg_metrics,
        )
        assert len(fold_scores) == 3
        assert mean_r2 > 0.90
        assert len(reg_metrics) == 3
        assert all(
            np.isfinite(m['spearman_r']) and m['nmae'] >= 0.0 for m in reg_metrics
        )

    def test_classification_spatial_folds_and_confusions(self) -> None:
        lat, lon, _, y_cls = _make_smooth_geo_dataset(n=80, seed=2)
        fids = spatial_fold_ids(lat, lon, folds=3, cell_deg=25.0, seed=0)
        confusions: list[np.ndarray] = []
        mean_acc, fold_scores = matern_probe_score(
            lat,
            lon,
            y_cls,
            task_type='classification',
            n_landmarks=32,
            lengthscales_km=(1000.0, 4000.0),
            nus=(0.5,),
            alphas=(1e-2, 1.0),
            folds=3,
            seed=0,
            fold_assign=fids,
            confusions=confusions,
        )
        assert len(fold_scores) == len(confusions)
        assert 0.0 <= mean_acc <= 1.0
        assert all(cm.shape == (2, 2) for cm in confusions)

    def test_validation_errors(self) -> None:
        lat, lon, y_reg, _ = _make_smooth_geo_dataset(n=20, seed=3)
        with pytest.raises(ValueError, match='n_landmarks'):
            matern_probe_score(lat, lon, y_reg, n_landmarks=0)
        with pytest.raises(ValueError, match='lengthscales_km'):
            matern_probe_score(lat, lon, y_reg, lengthscales_km=(0.0,))
        with pytest.raises(ValueError, match='nus'):
            matern_probe_score(lat, lon, y_reg, nus=(1.0,))
        with pytest.raises(ValueError, match='alphas'):
            matern_probe_score(lat, lon, y_reg, alphas=(-1.0,))
        with pytest.raises(ValueError, match='Need at least 2 valid samples'):
            matern_probe_score(
                np.array([0.0]), np.array([0.0]), np.array([1.0]), n_landmarks=1
            )
        assert _float64_device(torch.device('mps')) == torch.device('cpu')
        assert _float64_device(torch.device('cpu')) == torch.device('cpu')


class TestGBMProbeScore:
    def test_regression_and_classification(self) -> None:
        lat, lon, y_reg, y_cls = _make_smooth_geo_dataset(n=80, seed=4)
        reg_metrics: list[dict[str, float]] = []
        mean_r2, fold_scores = gbm_probe_score(
            lat,
            lon,
            y_reg,
            task_type='regression',
            n_axes=8,
            max_iter=60,
            learning_rate=0.1,
            folds=3,
            seed=0,
            reg_metrics=reg_metrics,
        )
        assert len(fold_scores) == 3
        assert mean_r2 > 0.70
        assert len(reg_metrics) == 3

        confusions: list[np.ndarray] = []
        mean_acc, cls_scores = gbm_probe_score(
            lat,
            lon,
            y_cls,
            task_type='classification',
            n_axes=8,
            max_iter=30,
            folds=3,
            seed=0,
            confusions=confusions,
        )
        assert len(cls_scores) == 3
        assert mean_acc > 0.70
        assert len(confusions) == 3

    def test_single_class_train_fold_and_small_fold(self) -> None:
        lat = np.linspace(-10.0, 10.0, 12)
        lon = np.linspace(-10.0, 10.0, 12)
        y_cls = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        test_mask = np.array([False] * 8 + [True] * 4)
        acc, scores = gbm_probe_score(
            lat,
            lon,
            y_cls,
            task_type='classification',
            n_axes=4,
            max_iter=10,
            test_mask=test_mask,
        )
        assert scores == [0.0]
        assert acc == 0.0

        # Small non-single-class fold where early_stopping is False
        test_mask_mix = np.array(
            [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                True,
            ]
        )
        acc2, scores2 = gbm_probe_score(
            lat,
            lon,
            y_cls,
            task_type='classification',
            n_axes=4,
            max_iter=10,
            test_mask=test_mask_mix,
        )
        assert len(scores2) == 1
        assert 0.0 <= acc2 <= 1.0

    def test_validation_errors(self) -> None:
        lat, lon, y_reg, _ = _make_smooth_geo_dataset(n=20, seed=5)
        with pytest.raises(ValueError, match='n_axes'):
            gbm_probe_score(lat, lon, y_reg, n_axes=0)
        with pytest.raises(ValueError, match='learning_rate'):
            gbm_probe_score(lat, lon, y_reg, learning_rate=0.0)
        with pytest.raises(ValueError, match='Need at least 2 valid samples'):
            gbm_probe_score(np.array([0.0]), np.array([0.0]), np.array([1.0]))


class TestRFSIProbeScore:
    def test_regression_and_classification(self) -> None:
        lat, lon, y_reg, y_cls = _make_smooth_geo_dataset(n=70, seed=6)
        reg_metrics: list[dict[str, float]] = []
        mean_r2, fold_scores = rfsi_probe_score(
            lat,
            lon,
            y_reg,
            task_type='regression',
            k=8,
            n_axes=8,
            n_estimators=20,
            folds=3,
            seed=0,
            reg_metrics=reg_metrics,
        )
        assert len(fold_scores) == 3
        assert mean_r2 > 0.85
        assert len(reg_metrics) == 3

        confusions: list[np.ndarray] = []
        mean_acc, cls_scores = rfsi_probe_score(
            lat,
            lon,
            y_cls,
            task_type='classification',
            k=8,
            n_axes=8,
            n_estimators=20,
            folds=3,
            seed=0,
            confusions=confusions,
        )
        assert len(cls_scores) == 3
        assert mean_acc > 0.75
        assert len(confusions) == 3

    def test_k_equals_one_and_validation_errors(self) -> None:
        lat, lon, y_reg, _ = _make_smooth_geo_dataset(n=12, seed=7)
        mean_r2, fold_scores = rfsi_probe_score(
            lat,
            lon,
            y_reg,
            task_type='regression',
            k=1,
            n_axes=4,
            n_estimators=10,
            folds=2,
            seed=0,
        )
        assert len(fold_scores) == 2
        assert np.isfinite(mean_r2)

        with pytest.raises(ValueError, match='n_estimators'):
            rfsi_probe_score(lat, lon, y_reg, k=0)
        with pytest.raises(ValueError, match='Need at least 3 valid samples'):
            rfsi_probe_score(
                np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 2.0])
            )
