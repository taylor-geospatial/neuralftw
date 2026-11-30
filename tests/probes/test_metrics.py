# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import pathlib

import numpy as np
import pytest
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

from neuralftw.probes.metrics import (
    classification_metrics_from_cm,
    confusion_matrix,
    load_sparse_cm,
    mean_average_precision,
    regression_metrics,
    save_sparse_cm,
)


class TestConfusionMatrix:
    def test_numpy_and_torch_inputs(self) -> None:
        y_true = np.array([0, 0, 1, 2, 2, 2])
        y_pred = np.array([0, 1, 1, 2, 0, 2])
        cm_np = confusion_matrix(y_true, y_pred, n_classes=4)
        cm_pt = confusion_matrix(
            torch.as_tensor(y_true), torch.as_tensor(y_pred), n_classes=4
        )
        expected = np.array(
            [[1, 1, 0, 0], [0, 1, 0, 0], [1, 0, 2, 0], [0, 0, 0, 0]], dtype=np.int64
        )
        np.testing.assert_array_equal(cm_np, expected)
        np.testing.assert_array_equal(cm_pt, expected)

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match='positive'):
            confusion_matrix(np.array([0]), np.array([0]), n_classes=0)
        with pytest.raises(ValueError, match='does not match'):
            confusion_matrix(np.array([0, 1]), np.array([0]), n_classes=2)


class TestClassificationMetricsFromCM:
    def test_matches_sklearn_including_unseen_and_predicted_only_classes(self) -> None:
        # Class 3 is unseen in truth & pred; class 2 is predicted only
        y_true = np.array([0, 0, 0, 1, 1, 1, 1, 0])
        y_pred = np.array([0, 0, 1, 1, 1, 2, 0, 0])
        cm = confusion_matrix(y_true, y_pred, n_classes=4)
        got = classification_metrics_from_cm(cm)

        assert got['accuracy'] == pytest.approx(accuracy_score(y_true, y_pred))
        assert got['macro_f1'] == pytest.approx(
            f1_score(y_true, y_pred, average='macro')
        )
        assert got['balanced_accuracy'] == pytest.approx(
            balanced_accuracy_score(y_true, y_pred)
        )
        assert got['cohen_kappa'] == pytest.approx(cohen_kappa_score(y_true, y_pred))

    def test_degenerate_single_class_and_empty_cm(self) -> None:
        cm_single = np.array([[5, 0], [0, 0]], dtype=np.int64)
        got_single = classification_metrics_from_cm(cm_single)
        assert got_single['accuracy'] == 1.0
        assert got_single['cohen_kappa'] == 0.0

        cm_zero = np.zeros((3, 3), dtype=np.int64)
        got_zero = classification_metrics_from_cm(cm_zero)
        assert got_zero == {
            'accuracy': 0.0,
            'macro_f1': 0.0,
            'balanced_accuracy': 0.0,
            'cohen_kappa': 0.0,
        }

    def test_invalid_cm_raises(self) -> None:
        with pytest.raises(ValueError, match='square 2D'):
            classification_metrics_from_cm(np.zeros((2, 3), dtype=np.int64))
        with pytest.raises(ValueError, match='square 2D'):
            classification_metrics_from_cm(np.zeros((0, 0), dtype=np.int64))
        with pytest.raises(ValueError, match='square 2D'):
            classification_metrics_from_cm(np.zeros(4, dtype=np.int64))


class TestSparseCMIO:
    def test_roundtrip_multiple_and_empty_matrices(
        self, tmp_path: pathlib.Path
    ) -> None:
        m0 = np.array([[4, 1], [0, 3]], dtype=np.int64)
        m1 = np.zeros((3, 3), dtype=np.int64)
        m2 = np.array([[0, 0, 2], [1, 0, 0], [0, 0, 5]], dtype=np.int64)
        path = tmp_path / 'cms.npz'
        save_sparse_cm(path, [m0, m1, m2])
        loaded = load_sparse_cm(path)
        assert len(loaded) == 3
        np.testing.assert_array_equal(loaded[0], m0)
        np.testing.assert_array_equal(loaded[1], m1)
        np.testing.assert_array_equal(loaded[2], m2)

        empty_path = tmp_path / 'empty.npz'
        save_sparse_cm(empty_path, [])
        assert load_sparse_cm(empty_path) == []


class TestRegressionMetrics:
    def test_matches_scipy_and_numpy_for_arrays_and_tensors(self) -> None:
        y_true = np.array([1.0, 2.0, 2.0, 4.5, 8.0], dtype=np.float64)
        y_pred = np.array([1.2, 1.8, 2.5, 4.0, 7.1], dtype=np.float64)
        got_np = regression_metrics(y_true, y_pred)
        got_pt = regression_metrics(torch.as_tensor(y_true), torch.as_tensor(y_pred))

        expected_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        expected_mae = float(np.mean(np.abs(y_true - y_pred)))
        expected_nmae = float(expected_mae / np.std(y_true))
        expected_p = float(pearsonr(y_true, y_pred).statistic)
        expected_s = float(spearmanr(y_true, y_pred).statistic)

        for got in (got_np, got_pt):
            assert got['rmse'] == pytest.approx(expected_rmse)
            assert got['mae'] == pytest.approx(expected_mae)
            assert got['nmae'] == pytest.approx(expected_nmae)
            assert got['pearson_r'] == pytest.approx(expected_p)
            assert got['spearman_r'] == pytest.approx(expected_s)

    def test_degenerate_empty_constant_and_shape_mismatch(self) -> None:
        assert regression_metrics(np.array([]), np.array([])) == {
            'rmse': 0.0,
            'mae': 0.0,
            'nmae': 0.0,
            'pearson_r': 0.0,
            'spearman_r': 0.0,
        }
        const = regression_metrics(np.array([3.0, 3.0, 3.0]), np.array([3.0, 4.0, 5.0]))
        assert const['nmae'] == 0.0
        assert const['pearson_r'] == 0.0
        assert const['spearman_r'] == 0.0
        assert const['mae'] == pytest.approx(1.0)

        with pytest.raises(ValueError, match='does not match'):
            regression_metrics(np.array([1.0, 2.0]), np.array([1.0]))


class TestMeanAveragePrecision:
    def test_matches_sklearn_with_and_without_ties(self) -> None:
        rng = np.random.default_rng(0)
        y = np.zeros((40, 4), dtype=np.float32)
        y[:10, 0] = 1.0  # tie-free eligible
        y[:8, 1] = 1.0  # tied scores eligible
        y[:2, 2] = 1.0  # too few positives -> skipped
        y[:, 3] = 1.0  # all positive -> skipped

        scores = rng.standard_normal((40, 4))
        scores[:, 1] = np.round(scores[:, 1], 0)  # force ties

        expected = float(
            np.mean(
                [
                    average_precision_score(y[:, 0], scores[:, 0]),
                    average_precision_score(y[:, 1], scores[:, 1]),
                ]
            )
        )
        assert mean_average_precision(y, scores) == pytest.approx(expected)
        assert mean_average_precision(
            torch.as_tensor(y), torch.as_tensor(scores)
        ) == pytest.approx(expected)
        # Tie-free integer labels path
        y_int = y[:, :1].astype(np.int8)
        assert mean_average_precision(y_int, scores[:, :1]) == pytest.approx(
            average_precision_score(y_int[:, 0], scores[:, 0])
        )

    def test_no_eligible_columns_and_validation(self) -> None:
        y_zero = np.zeros((10, 2), dtype=np.int8)
        scores = np.ones((10, 2), dtype=np.float64)
        assert np.isnan(mean_average_precision(y_zero, scores, min_positives=5))

        y_nan = np.zeros((10, 2), dtype=np.float32)
        y_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match='finite values'):
            mean_average_precision(y_nan, scores)

        with pytest.raises(ValueError, match='min_positives'):
            mean_average_precision(y_zero, scores, min_positives=0)
        with pytest.raises(ValueError, match='matching 2D'):
            mean_average_precision(np.zeros(10), np.zeros(10))
        with pytest.raises(ValueError, match='matching 2D'):
            mean_average_precision(y_zero, np.zeros((10, 3)))
