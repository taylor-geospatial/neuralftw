# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Classification confusion matrices, metrics, and compact sparse storage."""

import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from torch import Tensor

from .._types import Path


def _pearson_1d(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Compute Pearson correlation between two 1D float64 arrays, returning 0.0 if constant."""
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom == 0.0:
        return 0.0
    return float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def regression_metrics(
    y_true: NDArray[np.floating[Any]] | Tensor,
    y_pred: NDArray[np.floating[Any]] | Tensor,
) -> dict[str, float]:
    """Compute secondary regression metrics from ground-truth and predicted arrays.

    Returns five scalar metrics:

    - ``rmse``: root mean squared error in native target units.
    - ``mae``: mean absolute error in native target units.
    - ``nmae``: ``mae / std(y_true)`` (dimensionless L1 error; ``0.0`` when constant).
    - ``pearson_r``: Pearson linear correlation in ``[-1, 1]`` (``0.0`` when constant).
    - ``spearman_r``: Spearman rank correlation in ``[-1, 1]`` (``0.0`` when constant).

    Args:
        y_true: Ground-truth continuous target values.
        y_pred: Predicted continuous target values with matching shape.

    Returns:
        Dictionary mapping metric names to scalar float values.

    Raises:
        ValueError: If *y_true* and *y_pred* shapes do not match.
    """
    t = (
        y_true.detach().cpu().numpy().astype(np.float64)
        if isinstance(y_true, torch.Tensor)
        else np.asarray(y_true, dtype=np.float64)
    )
    p = (
        y_pred.detach().cpu().numpy().astype(np.float64)
        if isinstance(y_pred, torch.Tensor)
        else np.asarray(y_pred, dtype=np.float64)
    )
    if t.shape != p.shape:
        raise ValueError(
            f'y_true shape {t.shape} does not match y_pred shape {p.shape}.'
        )
    t_flat = t.ravel()
    p_flat = p.ravel()
    if t_flat.size == 0:
        return {
            'rmse': 0.0,
            'mae': 0.0,
            'nmae': 0.0,
            'pearson_r': 0.0,
            'spearman_r': 0.0,
        }
    err = t_flat - p_flat
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    sd = float(np.std(t_flat))
    nmae = float(mae / sd) if sd > 0.0 else 0.0
    pearson_r = _pearson_1d(t_flat, p_flat)
    spearman_r = _pearson_1d(
        np.asarray(rankdata(t_flat), dtype=np.float64),
        np.asarray(rankdata(p_flat), dtype=np.float64),
    )
    return {
        'rmse': rmse,
        'mae': mae,
        'nmae': nmae,
        'pearson_r': pearson_r,
        'spearman_r': spearman_r,
    }


def confusion_matrix(
    y_true: NDArray[np.integer[Any]] | Tensor,
    y_pred: NDArray[np.integer[Any]] | Tensor,
    n_classes: int,
) -> NDArray[np.int64]:
    """Compute a ``[n_classes, n_classes]`` confusion matrix of counts.

    Rows index the true class and columns index the predicted class.

    Args:
        y_true: Ground-truth integer class indices in ``[0, n_classes - 1]``.
        y_pred: Predicted integer class indices in ``[0, n_classes - 1]``.
        n_classes: Total number of classes (must be positive).

    Returns:
        Two-dimensional ``int64`` array of shape ``(n_classes, n_classes)``.

    Raises:
        ValueError: If *n_classes* < 1 or *y_true*/*y_pred* shapes mismatch.
    """
    if n_classes < 1:
        raise ValueError(f'n_classes must be positive, got {n_classes}.')
    t = (
        y_true.detach().cpu().numpy().astype(np.int64)
        if isinstance(y_true, torch.Tensor)
        else np.asarray(y_true, dtype=np.int64)
    )
    p = (
        y_pred.detach().cpu().numpy().astype(np.int64)
        if isinstance(y_pred, torch.Tensor)
        else np.asarray(y_pred, dtype=np.int64)
    )
    if t.shape != p.shape:
        raise ValueError(
            f'y_true shape {t.shape} does not match y_pred shape {p.shape}.'
        )
    flat = t.ravel() * n_classes + p.ravel()
    return (
        np.bincount(flat, minlength=n_classes * n_classes)
        .reshape(n_classes, n_classes)
        .astype(np.int64)
    )


def classification_metrics_from_cm(cm: NDArray[np.integer[Any]]) -> dict[str, float]:
    """Compute standard classification metrics from a confusion matrix.

    Follows scikit-learn's convention for class inclusion:

    - ``accuracy``: overall fraction of correct predictions.
    - ``macro_f1``: unweighted mean F1 over classes present in true or predicted labels.
    - ``balanced_accuracy``: mean recall over classes with positive true support.
    - ``cohen_kappa``: chance-corrected agreement between true and predicted marginals.

    Args:
        cm: Square integer confusion matrix with shape ``(C, C)``.

    Returns:
        Dictionary mapping metric names to scalar float values.

    Raises:
        ValueError: If *cm* is not a non-empty square 2D matrix.
    """
    mat = np.asarray(cm, dtype=np.int64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise ValueError('cm must be a non-empty square 2D array.')
    total = int(mat.sum())
    if total == 0:
        return {
            'accuracy': 0.0,
            'macro_f1': 0.0,
            'balanced_accuracy': 0.0,
            'cohen_kappa': 0.0,
        }
    tp = np.diag(mat).astype(np.float64)
    support = mat.sum(axis=1)
    predicted = mat.sum(axis=0)

    acc = float(tp.sum() / total)
    present = (support + predicted) > 0
    macro_f1 = float(np.mean(2.0 * tp[present] / (support + predicted)[present]))
    seen = support > 0
    bal_acc = float(np.mean(tp[seen] / support[seen]))
    pe = float((predicted * support).sum()) / float(total * total)
    kappa = float((acc - pe) / (1.0 - pe)) if pe < 1.0 else 0.0
    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'balanced_accuracy': bal_acc,
        'cohen_kappa': kappa,
    }


def save_sparse_cm(path: Path, matrices: Sequence[NDArray[np.integer[Any]]]) -> None:
    """Save a sequence of square confusion matrices as COO triplets in one ``.npz``.

    Args:
        path: Output ``.npz`` file path.
        matrices: Sequence of square count matrices.
    """
    ids: list[NDArray[np.int32]] = []
    rows: list[NDArray[np.int32]] = []
    cols: list[NDArray[np.int32]] = []
    vals: list[NDArray[np.int64]] = []
    sizes: list[int] = []
    for i, cm in enumerate(matrices):
        mat = np.asarray(cm, dtype=np.int64)
        r, c = np.nonzero(mat)
        ids.append(np.full(len(r), i, dtype=np.int32))
        rows.append(r.astype(np.int32))
        cols.append(c.astype(np.int32))
        vals.append(mat[r, c].astype(np.int64))
        sizes.append(int(mat.shape[0]))
    empty32 = np.zeros(0, dtype=np.int32)
    empty64 = np.zeros(0, dtype=np.int64)
    np.savez_compressed(
        os.fspath(path),
        matrix=np.concatenate(ids) if ids else empty32,
        true=np.concatenate(rows) if rows else empty32,
        pred=np.concatenate(cols) if cols else empty32,
        count=np.concatenate(vals) if vals else empty64,
        n_classes=np.asarray(sizes, dtype=np.int32),
    )


def load_sparse_cm(path: Path) -> list[NDArray[np.int64]]:
    """Load confusion matrices previously stored with :func:`save_sparse_cm`.

    Args:
        path: Input ``.npz`` file path.

    Returns:
        List of dense ``[C, C]`` ``int64`` confusion matrices.
    """
    with np.load(os.fspath(path)) as z:
        ids = z['matrix']
        true_idx = z['true']
        pred_idx = z['pred']
        counts = z['count']
        sizes = z['n_classes']
    bounds = np.searchsorted(ids, np.arange(len(sizes) + 1))
    out: list[NDArray[np.int64]] = []
    for i, k in enumerate(sizes):
        sl = slice(int(bounds[i]), int(bounds[i + 1]))
        cm = np.zeros((int(k), int(k)), dtype=np.int64)
        cm[true_idx[sl], pred_idx[sl]] = counts[sl]
        out.append(cm)
    return out


def per_label_average_precision(
    y_true: NDArray[np.floating[Any]] | NDArray[np.integer[Any]] | Tensor,
    y_score: NDArray[np.floating[Any]] | Tensor,
    *,
    min_positives: int = 5,
) -> NDArray[np.float64]:
    """Compute per-column Average Precision across binary label columns.

    Matches ``sklearn.metrics.average_precision_score`` for every eligible column
    while vectorizing tie-free columns in PyTorch for speed on large multi-label
    species matrices. Columns with fewer than *min_positives* positive labels or
    all positive labels receive ``np.nan``.

    Args:
        y_true: Two-dimensional finite binary ground-truth array of shape ``(N, T)``
            (values ``> 0`` are treated as positive).
        y_score: Two-dimensional predicted score array of shape ``(N, T)``.
        min_positives: Minimum positive count required to score a column.

    Returns:
        One-dimensional ``float64`` array of shape ``(T,)`` containing per-column
        Average Precision (``np.nan`` for ineligible columns).

    Raises:
        ValueError: If inputs are not matching 2D arrays, *y_true* contains non-finite
            values, or *min_positives* < 1.
    """
    if min_positives < 1:
        raise ValueError(f'min_positives must be at least 1, got {min_positives}.')
    t = (
        y_true.detach()
        if isinstance(y_true, torch.Tensor)
        else torch.as_tensor(np.asarray(y_true))
    )
    p = (
        y_score.detach().to(dtype=torch.float64)
        if isinstance(y_score, torch.Tensor)
        else torch.as_tensor(np.asarray(y_score, dtype=np.float64))
    )
    if t.ndim != 2 or t.shape != p.shape:
        raise ValueError(
            f'y_true shape {tuple(t.shape)} and y_score shape {tuple(p.shape)} '
            'must be matching 2D arrays.'
        )
    t_dev = t.to(device=p.device)
    if t_dev.is_floating_point() and not bool(torch.isfinite(t_dev).all()):
        raise ValueError('y_true must contain only finite values.')
    y_bin = t_dev > 0
    n_samples, n_labels = int(y_bin.shape[0]), int(y_bin.shape[1])
    out = np.full(n_labels, np.nan, dtype=np.float64)
    pos = y_bin.sum(dim=0)
    valid = torch.nonzero(
        (pos >= min_positives) & (pos < n_samples), as_tuple=False
    ).flatten()
    if valid.numel() == 0:
        return out

    ranks = torch.arange(1, n_samples + 1, dtype=torch.float64, device=p.device)[
        :, None
    ]
    chunk = 256
    for i in range(0, int(valid.numel()), chunk):
        cols = valid[i : i + chunk]
        sc = p[:, cols]
        yc = y_bin[:, cols]
        order = torch.argsort(sc, dim=0, descending=True)
        sc_sorted = torch.gather(sc, 0, order)
        has_ties = (sc_sorted[:-1] == sc_sorted[1:]).any(dim=0)
        yc_sorted = torch.gather(yc, 0, order)
        tp = yc_sorted.to(torch.float64).cumsum(dim=0)
        ap_fast = ((tp / ranks) * yc_sorted).sum(dim=0) / pos[cols].to(torch.float64)
        ap_np = ap_fast.cpu().numpy()
        if bool(has_ties.any()):
            tied_idx = torch.nonzero(has_ties, as_tuple=False).flatten().cpu().numpy()
            sc_np = sc.cpu().numpy()
            yc_np = yc.cpu().numpy()
            for ti in tied_idx:
                ap_np[ti] = average_precision_score(yc_np[:, ti], sc_np[:, ti])
        out[cols.cpu().numpy()] = ap_np
    return out


def mean_average_precision(
    y_true: NDArray[np.floating[Any]] | NDArray[np.integer[Any]] | Tensor,
    y_score: NDArray[np.floating[Any]] | Tensor,
    *,
    min_positives: int = 5,
) -> float:
    """Compute unweighted mean Average Precision (mAP) across binary label columns.

    Args:
        y_true: Two-dimensional finite binary ground-truth array of shape ``(N, T)``
            (values ``> 0`` are treated as positive).
        y_score: Two-dimensional predicted score array of shape ``(N, T)``.
        min_positives: Minimum positive count required to score a column.

    Returns:
        Scalar mean Average Precision across eligible columns (``NaN`` if none).

    Raises:
        ValueError: If inputs are not matching 2D arrays, *y_true* contains non-finite
            values, or *min_positives* < 1.
    """
    aps = per_label_average_precision(y_true, y_score, min_positives=min_positives)
    finite = np.isfinite(aps)
    return float(np.mean(aps[finite])) if bool(finite.any()) else float('nan')


__all__ = (
    'classification_metrics_from_cm',
    'confusion_matrix',
    'load_sparse_cm',
    'mean_average_precision',
    'per_label_average_precision',
    'regression_metrics',
    'save_sparse_cm',
)
