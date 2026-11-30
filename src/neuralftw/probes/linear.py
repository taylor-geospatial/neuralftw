# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Closed-form ridge and Chunked Penalty linear probes with unpenalized intercepts."""

import warnings
from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .._utils import float64_device, resolve_device
from .metrics import confusion_matrix, per_label_average_precision, regression_metrics
from .splits import random_fold_ids

RIDGE_ALPHAS: tuple[float, ...] = tuple(
    float(a) for a in 10.0 ** np.arange(-4.0, 6.5, 0.5)
)
MRL_BOUNDARIES: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)
CHUNK_GAMMAS: tuple[float, ...] = (1.0, 3.0, 10.0, 100.0, 1000.0)
_ALPHA_BATCH_ELEMS: int = 8 * 1024 * 1024
_GRAM_CHUNK_ELEMS: int = 16 * 1024 * 1024


def chunked_penalty_weights(
    dim: int, gamma: float, boundaries: tuple[int, ...] = MRL_BOUNDARIES
) -> NDArray[np.float64]:
    """Compute geometric Chunked Penalty multipliers per embedding dimension.

    Chunk ``j`` starts at ``boundaries[j - 1]`` (with chunk 0 starting at 0) and
    receives penalty multiplier ``gamma ** j``. Setting ``gamma=1.0`` produces
    uniform ridge weights.

    Args:
        dim: Embedding dimensionality (must be positive).
        gamma: Per-chunk geometric growth factor (must be finite and >= 1.0).
        boundaries: Strictly increasing positive integer chunk boundaries.

    Returns:
        Float64 vector of shape ``(dim,)`` with penalty multipliers.

    Raises:
        ValueError: If *dim*, *gamma*, or *boundaries* are invalid.
    """
    if dim < 1:
        raise ValueError(f'dim must be positive, got {dim}.')
    if not np.isfinite(gamma) or gamma < 1.0:
        raise ValueError(f'gamma must be finite and at least 1.0, got {gamma}.')
    stops = np.asarray(boundaries)
    if stops.ndim != 1 or (
        stops.size > 0
        and (
            not np.issubdtype(stops.dtype, np.integer)
            or bool(np.any(stops <= 0))
            or bool(np.any(np.diff(stops) <= 0))
        )
    ):
        raise ValueError('boundaries must be increasing positive integers.')
    chunk = np.searchsorted(stops, np.arange(dim), side='right')
    return np.asarray(float(gamma) ** chunk.astype(np.float64), dtype=np.float64)


def power_penalty_weights(dim: int, power: float) -> NDArray[np.float64]:
    """Compute smooth power-law Tikhonov penalty weights ``(i + 1) ** power``.

    Args:
        dim: Embedding dimensionality (must be positive).
        power: Non-negative finite exponent.

    Returns:
        Float64 vector of shape ``(dim,)`` with penalty multipliers.

    Raises:
        ValueError: If *dim* < 1 or *power* is negative or non-finite.
    """
    if dim < 1:
        raise ValueError(f'dim must be positive, got {dim}.')
    if not np.isfinite(power) or power < 0.0:
        raise ValueError(f'power must be finite and non-negative, got {power}.')
    return np.asarray(
        (np.arange(dim, dtype=np.float64) + 1.0) ** float(power), dtype=np.float64
    )


class RidgeCP:
    """Fitted Chunked Penalty ridge probe returned by :func:`fit_ridge_cp`."""

    def __init__(
        self,
        mean: NDArray[np.float64],
        scale: NDArray[np.float64],
        coef: NDArray[np.float64],
        intercept: float | NDArray[np.float64],
        standardize: bool = True,
    ) -> None:
        """Initialize a fitted Chunked Penalty ridge probe.

        Args:
            mean: Training-set per-channel mean of shape ``(D,)``.
            scale: Training-set per-channel sample std of shape ``(D,)``.
            coef: Learned linear weights on standardized (or raw) features.
            intercept: Unpenalized intercept scalar or vector.
            standardize: Whether input features are standardized prior to projection.
        """
        self.mean_ = mean
        self.scale_ = scale
        self.coef_ = coef
        self.intercept_ = intercept
        self.standardize = standardize

    def predict(self, features: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """Predict targets from embeddings using training-set normalization.

        Args:
            features: Two-dimensional array of embeddings with shape ``(N, D)``.

        Returns:
            Float64 predictions with shape ``(N,)`` or ``(N, T)``.

        Raises:
            ValueError: If feature dimensionality does not match the fitted probe.
        """
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0 or not np.isfinite(x).all():
            raise ValueError('features must be a non-empty finite 2D array.')
        if x.shape[1] != self.mean_.size:
            raise ValueError(
                f'Expected {self.mean_.size} embedding dimensions, got {x.shape[1]}.'
            )
        if self.standardize:
            x = (x - self.mean_) / self.scale_
        return np.asarray(x @ self.coef_.T + self.intercept_, dtype=np.float64)

    def __repr__(self) -> str:
        """Return a concise string representation of the fitted probe."""
        return (
            f'RidgeCP(dim={self.mean_.size}, standardize={self.standardize}, '
            f'coef_shape={self.coef_.shape})'
        )


def fit_ridge_cp(
    x: NDArray[np.floating[Any]],
    y: NDArray[np.floating[Any]],
    alpha: float = 1.0,
    gamma: float = 1.0,
    boundaries: tuple[int, ...] = MRL_BOUNDARIES,
    standardize: bool = True,
) -> RidgeCP:
    """Fit a Chunked Penalty generalized ridge probe with an unpenalized intercept.

    Solves ``min_w ||X w + b - y||_2^2 + alpha * w^T diag(g) w`` where ``g_i =
    gamma ** chunk(i)`` by rescaling features with ``g ** (-1/2)`` and fitting
    standard ridge regression. Matches ``sklearn.linear_model.Ridge(fit_intercept=True)``.

    Args:
        x: Training embeddings of shape ``(N, D)``.
        y: Regression targets of shape ``(N,)`` or ``(N, T)``.
        alpha: Base L2 penalty (must be finite and positive).
        gamma: Per-chunk geometric penalty multiplier (must be finite and >= 1.0).
        boundaries: Strictly increasing positive chunk start indices.
        standardize: Whether to z-score features with training mean and sample std
            floored at ``1e-6``.

    Returns:
        Fitted :class:`RidgeCP` predictor.

    Raises:
        ValueError: If *alpha*, *gamma*, or *boundaries* are invalid.
    """
    features = np.asarray(x, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] < 2 or not np.isfinite(features).all():
        raise ValueError('x must be a finite 2D array with at least 2 samples.')
    targets = np.asarray(y, dtype=np.float64)
    if (
        targets.ndim not in (1, 2)
        or targets.shape[0] != features.shape[0]
        or not np.isfinite(targets).all()
    ):
        raise ValueError(
            'y must be a finite 1D or 2D array with the same number of rows as x.'
        )
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f'alpha must be finite and positive, got {alpha}.')
    weights = chunked_penalty_weights(features.shape[1], gamma, boundaries)
    if standardize:
        mean = features.mean(axis=0)
        scale = features.std(axis=0, ddof=1).clip(min=1e-6)
        z = (features - mean) / scale
    else:
        mean = np.zeros(features.shape[1], dtype=np.float64)
        scale = np.ones(features.shape[1], dtype=np.float64)
        z = features
    rescale = weights**-0.5
    z_scaled = z * rescale
    x_mean = z_scaled.mean(axis=0)
    y_mean = targets.mean(axis=0)
    xc = z_scaled - x_mean
    yc = targets - y_mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    shrink = s / (s * s + alpha)
    if targets.ndim == 1:
        w = vt.T @ (shrink * (u.T @ yc))
        intercept: float | NDArray[np.float64] = float(y_mean - x_mean @ w)
        coef = np.asarray(w * rescale, dtype=np.float64)
    else:
        w = vt.T @ (shrink[:, None] * (u.T @ yc))
        intercept = np.asarray(y_mean - x_mean @ w, dtype=np.float64)
        coef = np.asarray(w.T * rescale, dtype=np.float64)
    return RidgeCP(
        mean=mean, scale=scale, coef=coef, intercept=intercept, standardize=standardize
    )


def _valid_feature_label_mask(
    features: NDArray[np.floating[Any]], labels: NDArray[Any], task_type: str
) -> NDArray[np.bool_]:
    """Return boolean mask of rows with finite features and valid labels."""
    if task_type not in ('regression', 'classification', 'multilabel'):
        raise ValueError(
            "task_type must be 'regression', 'classification', or 'multilabel', "
            f'got {task_type!r}.'
        )
    feat_arr = np.asarray(features)
    if feat_arr.ndim != 2:
        raise ValueError(f'features must be 2D, got shape {feat_arr.shape}.')
    lab_arr = np.asarray(labels)
    if lab_arr.shape[0] != feat_arr.shape[0]:
        raise ValueError(
            f'features ({feat_arr.shape[0]}) and labels ({lab_arr.shape[0]}) '
            'must have the same number of rows.'
        )
    if task_type == 'regression':
        lab_f = lab_arr.astype(np.float64)
        valid_y = (
            np.isfinite(lab_f).all(axis=1) if lab_f.ndim == 2 else np.isfinite(lab_f)
        )
    elif task_type == 'multilabel':
        if lab_arr.ndim != 2 or lab_arr.shape[1] < 1:
            raise ValueError(
                f'multilabel labels must be non-empty 2D, got shape {lab_arr.shape}.'
            )
        valid_y = np.ones(lab_arr.shape[0], dtype=np.bool_)
    else:
        valid_y = np.array(
            [v is not None and (isinstance(v, str) or np.isfinite(v)) for v in lab_arr],
            dtype=np.bool_,
        )
    valid_x = np.isfinite(feat_arr).all(axis=1)
    return np.asarray(valid_y & valid_x, dtype=np.bool_)


def _resolve_outer_splits(
    n_valid: int,
    valid_mask: NDArray[np.bool_],
    folds: int,
    seed: int,
    test_mask: NDArray[np.bool_] | None,
    fold_assign: NDArray[np.integer[Any]] | None,
) -> tuple[
    list[tuple[NDArray[np.int64], NDArray[np.int64]]], list[NDArray[np.int64]] | None
]:
    """Build outer ``(train_idx, test_idx)`` splits and optional spatial groups."""
    all_idx = np.arange(n_valid, dtype=np.int64)
    if test_mask is not None:
        is_test = np.asarray(test_mask, dtype=np.bool_)[valid_mask]
        tr = all_idx[~is_test]
        te = all_idx[is_test]
        if tr.size == 0 or te.size == 0:
            raise ValueError('test_mask must have both training and test samples.')
        return [(tr, te)], None
    if fold_assign is not None:
        fa = np.asarray(fold_assign, dtype=np.int64)[valid_mask]
        groups = [all_idx[fa == f] for f in np.unique(fa)]
        if len(groups) < 2:
            raise ValueError('fold_assign must contain at least 2 nonempty folds.')
        splits = [
            (
                np.sort(
                    np.concatenate([groups[j] for j in range(len(groups)) if j != f])
                ),
                te,
            )
            for f, te in enumerate(groups)
        ]
        return splits, groups
    fa = random_fold_ids(n_valid, folds=folds, seed=seed)
    groups = [all_idx[fa == f] for f in range(folds) if np.any(fa == f)]
    splits = [
        (np.sort(np.concatenate([groups[j] for j in range(len(groups)) if j != f])), te)
        for f, te in enumerate(groups)
    ]
    return splits, None


def _inner_splits(
    train_idx: NDArray[np.int64],
    outer_groups: list[NDArray[np.int64]] | None,
    outer_fold_pos: int,
    folds: int,
    seed: int,
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Build nested inner CV ``(in_tr, in_val)`` splits strictly inside *train_idx*."""
    if outer_groups is not None and len(outer_groups) >= 3:
        inner_groups = [
            outer_groups[j] for j in range(len(outer_groups)) if j != outer_fold_pos
        ]
        return [
            (
                np.sort(
                    np.concatenate(
                        [inner_groups[k] for k in range(len(inner_groups)) if k != i]
                    )
                ),
                val,
            )
            for i, val in enumerate(inner_groups)
        ]
    n_inner = min(folds, int(train_idx.size))
    fa = random_fold_ids(int(train_idx.size), folds=n_inner, seed=seed)
    inner_groups = [train_idx[fa == f] for f in range(n_inner) if np.any(fa == f)]
    return [
        (
            np.sort(
                np.concatenate(
                    [inner_groups[k] for k in range(len(inner_groups)) if k != i]
                )
            ),
            val,
        )
        for i, val in enumerate(inner_groups)
    ]


def _score_predictions(
    pred: Tensor, targets_te: Tensor, class_idx_te: Tensor | None, task_type: str
) -> NDArray[np.float64]:
    """Score predictions as R^2 ``(T,)``, accuracy ``(1,)``, or mAP ``(1,)``."""
    if task_type == 'regression':
        y_te = targets_te.double()
        ss_res = ((y_te - pred) ** 2).sum(dim=0)
        ss_tot = (
            ((y_te - y_te.mean(dim=0, keepdim=True)) ** 2).sum(dim=0).clamp_min(1e-12)
        )
        return (1.0 - ss_res / ss_tot).cpu().numpy().astype(np.float64)
    if task_type == 'multilabel':
        return per_label_average_precision(targets_te, pred)
    assert class_idx_te is not None
    acc = float((pred.argmax(dim=1) == class_idx_te).float().mean())
    return np.array([acc], dtype=np.float64)


def _fold_standardize_stats(
    feats: Tensor, train_idx: Tensor, standardize: bool, chunk_rows: int
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor]:
    """Compute training-fold standardization stats and float64 mean in bounded memory."""
    n_tr = int(train_idx.shape[0])
    d = int(feats.shape[1])
    dev = feats.device
    sum64 = torch.zeros((1, d), dtype=torch.float64, device=dev)
    for s in range(0, n_tr, chunk_rows):
        sum64.add_(feats[train_idx[s : s + chunk_rows]].double().sum(0, keepdim=True))
    mean64 = sum64 / float(n_tr)
    if not standardize:
        return None, None, None, mean64

    mean32 = mean64.float()
    sq64 = torch.zeros((1, d), dtype=torch.float64, device=dev)
    for s in range(0, n_tr, chunk_rows):
        diff = feats[train_idx[s : s + chunk_rows]] - mean32
        sq64.add_(diff.double().square_().sum(0, keepdim=True))
    std32 = (sq64 / float(max(1, n_tr - 1))).sqrt().float()
    keep = std32 > 1e-4
    sd32 = torch.where(keep, std32, torch.ones_like(std32))
    return mean32, sd32, keep, mean64


def _transform_chunk(
    xb: Tensor,
    mean32: Tensor | None,
    sd32: Tensor | None,
    keep: Tensor | None,
    x_mean: Tensor,
) -> Tensor:
    """Apply optional float32 standardization and in-place float64 centering."""
    if mean32 is not None:
        assert sd32 is not None
        assert keep is not None
        xb = ((xb - mean32) / sd32) * keep
    xb_d = xb.double()
    xb_d.sub_(x_mean)
    return xb_d


def _prepare_fold_split(
    feats: Tensor, targets: Tensor, train_idx: Tensor, standardize: bool
) -> tuple[
    tuple[Tensor | None, Tensor | None, Tensor | None, Tensor],
    Tensor,
    tuple[Tensor, Tensor] | None,
    tuple[Tensor, Tensor] | None,
    int,
]:
    """Build either chunked primal ``(gram, rhs)`` (``N >= D``) or dual ``(xc, yc)``."""
    n_tr = int(train_idx.shape[0])
    d = int(feats.shape[1])
    t_cols = int(targets.shape[1])
    dev = feats.device
    chunk_rows = max(1, _GRAM_CHUNK_ELEMS // max(1, d, t_cols))
    mean32, sd32, keep, x_mean = _fold_standardize_stats(
        feats, train_idx, standardize, chunk_rows
    )
    y_sum = torch.zeros((1, t_cols), dtype=torch.float64, device=dev)
    for s in range(0, n_tr, chunk_rows):
        y_sum.add_(targets[train_idx[s : s + chunk_rows]].double().sum(0, keepdim=True))
    y_mean = y_sum / float(n_tr)

    if n_tr >= d:
        gram = torch.zeros((d, d), dtype=torch.float64, device=dev)
        rhs = torch.zeros((d, t_cols), dtype=torch.float64, device=dev)
        if mean32 is not None:
            assert sd32 is not None
            assert keep is not None
            z_sum = torch.zeros((1, d), dtype=torch.float64, device=dev)
            for s in range(0, n_tr, chunk_rows):
                idx_b = train_idx[s : s + chunk_rows]
                zb = (((feats[idx_b] - mean32) / sd32) * keep).double()
                z_sum.add_(zb.sum(0, keepdim=True))
                yb_c = targets[idx_b].double()
                yb_c.sub_(y_mean)
                gram.addmm_(zb.T, zb)
                rhs.addmm_(zb.T, yb_c)
            x_mean = z_sum / float(n_tr)
            gram.addmm_(x_mean.T, x_mean, beta=1.0, alpha=-float(n_tr))
        else:
            for s in range(0, n_tr, chunk_rows):
                idx_b = train_idx[s : s + chunk_rows]
                xb_c = feats[idx_b].double()
                xb_c.sub_(x_mean)
                yb_c = targets[idx_b].double()
                yb_c.sub_(y_mean)
                gram.addmm_(xb_c.T, xb_c)
                rhs.addmm_(xb_c.T, yb_c)
        return (mean32, sd32, keep, x_mean), y_mean, (gram, rhs), None, chunk_rows

    x_tr = feats[train_idx]
    if mean32 is not None:
        assert sd32 is not None
        assert keep is not None
        x_tr = ((x_tr - mean32) / sd32) * keep
    xc = x_tr.double()
    x_mean = xc.mean(0, keepdim=True)
    xc.sub_(x_mean)
    yc = targets[train_idx].double()
    yc.sub_(y_mean)
    return (mean32, sd32, keep, x_mean), y_mean, None, (xc, yc), chunk_rows


def _project_test_primal(
    feats: Tensor,
    test_idx: Tensor,
    stats: tuple[Tensor | None, Tensor | None, Tensor | None, Tensor],
    proj_mat: Tensor,
    chunk_rows: int,
) -> Tensor:
    """Project centered test features onto ``proj_mat`` in bounded memory."""
    mean32, sd32, keep, x_mean = stats
    n_te = int(test_idx.shape[0])
    out = torch.empty(
        (n_te, proj_mat.shape[1]), dtype=torch.float64, device=feats.device
    )
    for s in range(0, n_te, chunk_rows):
        e = min(s + chunk_rows, n_te)
        xb_c = _transform_chunk(feats[test_idx[s:e]], mean32, sd32, keep, x_mean)
        torch.mm(xb_c, proj_mat, out=out[s:e])
    return out


def _spectral_factors(
    feats: Tensor,
    test_idx: Tensor,
    stats: tuple[Tensor | None, Tensor | None, Tensor | None, Tensor],
    scale: Tensor | None,
    chunk_rows: int,
    primal_gram: tuple[Tensor, Tensor] | None = None,
    dual_xy: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(evals, proj, xte_v)`` via primal (``N >= D``) or dual (``N < D``) Gram."""
    if primal_gram is not None:
        gram, rhs = primal_gram
        if scale is None:
            g_p, rhs_p = gram, rhs
        else:
            g_p = scale[:, None] * gram * scale[None, :]
            rhs_p = scale[:, None] * rhs
        evals, evecs = torch.linalg.eigh(g_p)
        evals = evals.clamp_min(0.0)
        proj_mat = evecs if scale is None else scale[:, None] * evecs
        xte_v = _project_test_primal(feats, test_idx, stats, proj_mat, chunk_rows)
        return evals, evecs.T @ rhs_p, xte_v
    assert dual_xy is not None
    xc, yc = dual_xy
    mean32, sd32, keep, x_mean = stats
    xte_c = _transform_chunk(feats[test_idx], mean32, sd32, keep, x_mean)
    if scale is None:
        x_s, xte_s = xc, xte_c
    else:
        x_s = xc * scale[None, :]
        xte_s = xte_c * scale[None, :]
    evals, evecs = torch.linalg.eigh(x_s @ x_s.T)
    evals = evals.clamp_min(0.0)
    return evals, evecs.T @ yc, (xte_s @ x_s.T) @ evecs


def _eval_profiles_alpha_path(
    feats: Tensor,
    targets: Tensor,
    class_idx: Tensor | None,
    train_idx: Tensor,
    test_idx: Tensor,
    alphas: tuple[float, ...],
    scales: list[Tensor | None],
    task_type: str,
    standardize: bool,
) -> NDArray[np.float64]:
    """Score all ``(profile, alpha)`` pairs on-device from one centered float64 split."""
    stats, y_mean, primal_gram, dual_xy, chunk_rows = _prepare_fold_split(
        feats, targets, train_idx, standardize
    )

    n_alphas = len(alphas)
    n_te = int(test_idx.shape[0])
    t_cols = int(targets.shape[1])
    n_targets = t_cols if task_type == 'regression' else 1
    alphas_t = torch.tensor(alphas, dtype=torch.float64, device=feats.device)
    scores_t = torch.empty(
        (len(scales), n_alphas, n_targets), dtype=torch.float64, device=feats.device
    )
    y_te_d = targets[test_idx].double() if task_type == 'regression' else None
    ss_tot = (
        ((y_te_d - y_te_d.mean(dim=0, keepdim=True)) ** 2).sum(dim=0).clamp_min(1e-12)
        if y_te_d is not None
        else None
    )
    c_te = class_idx[test_idx] if class_idx is not None else None
    # Spectrum size: D on the primal path, N_tr on the dual path. The batched
    # ``weights`` (rank, T * n_b) can outgrow ``pred`` (n_te, T, n_b), so budget both.
    rank = int(feats.shape[1] if primal_gram is not None else train_idx.shape[0])
    step = max(1, min(n_alphas, _ALPHA_BATCH_ELEMS // max(1, max(n_te, rank) * t_cols)))

    for pi, scale in enumerate(scales):
        evals, proj, xte_v = _spectral_factors(
            feats, test_idx, stats, scale, chunk_rows, primal_gram, dual_xy
        )
        if task_type == 'multilabel':
            ptp = xte_v.T @ xte_v
            ptr = torch.zeros((rank, t_cols), dtype=torch.float64, device=feats.device)
            rr = 0.0
            val_chunk = max(1, _GRAM_CHUNK_ELEMS // max(1, t_cols))
            for s in range(0, n_te, val_chunk):
                e = min(s + val_chunk, n_te)
                rb = targets[test_idx[s:e]].double() - y_mean
                ptr.addmm_(xte_v[s:e].T, rb)
                rr += float((rb * rb).sum().item())
            denom = float(n_te * t_cols)
            for ai, alpha in enumerate(alphas):
                c = proj / (evals + alpha)[:, None]
                mse = (
                    float(((ptp @ c) * c).sum().item())
                    - 2.0 * float((ptr * c).sum().item())
                    + rr
                ) / denom
                scores_t[pi, ai, 0] = -mse
            continue
        for a0 in range(0, n_alphas, step):
            a1 = min(a0 + step, n_alphas)
            n_b = a1 - a0
            inv = 1.0 / (evals[:, None] + alphas_t[None, a0:a1])
            weights = (proj[:, :, None] * inv[:, None, :]).reshape(rank, t_cols * n_b)
            pred = (xte_v @ weights).reshape(n_te, t_cols, n_b) + y_mean[:, :, None]
            if task_type == 'regression':
                assert y_te_d is not None
                assert ss_tot is not None
                ss_res = ((y_te_d[:, :, None] - pred) ** 2).sum(dim=0)
                scores_t[pi, a0:a1] = (1.0 - ss_res / ss_tot[:, None]).T
            else:
                assert c_te is not None
                acc = (pred.argmax(dim=1) == c_te[:, None]).float().mean(dim=0)
                scores_t[pi, a0:a1, 0] = acc.double()
    return scores_t.cpu().numpy()


def _predict_selected(
    feats: Tensor,
    targets: Tensor,
    train_idx: Tensor,
    test_idx: Tensor,
    alphas: tuple[float, ...],
    scales: list[Tensor | None],
    chosen_pi: NDArray[np.int64],
    chosen_ai: NDArray[np.int64],
    task_type: str,
    standardize: bool,
) -> Tensor:
    """Refit on ``train_idx`` for each selected ``(profile, alpha)`` and predict ``test_idx``."""
    stats, y_mean, primal_gram, dual_xy, chunk_rows = _prepare_fold_split(
        feats, targets, train_idx, standardize
    )
    n_test = int(test_idx.shape[0])
    if task_type in ('classification', 'multilabel'):
        pi = int(chosen_pi[0])
        ai = int(chosen_ai[0])
        evals, proj, xte_v = _spectral_factors(
            feats, test_idx, stats, scales[pi], chunk_rows, primal_gram, dual_xy
        )
        return xte_v @ (proj / (evals[:, None] + alphas[ai])) + y_mean

    pred = torch.empty(
        (n_test, targets.shape[1]), dtype=torch.float64, device=feats.device
    )
    for pi in np.unique(chosen_pi):
        cols = np.flatnonzero(chosen_pi == pi)
        sub_gram = (
            None if primal_gram is None else (primal_gram[0], primal_gram[1][:, cols])
        )
        sub_dual = None if dual_xy is None else (dual_xy[0], dual_xy[1][:, cols])
        evals, proj, xte_v = _spectral_factors(
            feats, test_idx, stats, scales[int(pi)], chunk_rows, sub_gram, sub_dual
        )
        for ai in np.unique(chosen_ai[cols]):
            local_idx = np.flatnonzero(chosen_ai[cols] == ai)
            orig_cols = cols[local_idx]
            pred[:, orig_cols] = (
                xte_v @ (proj[:, local_idx] / (evals[:, None] + alphas[int(ai)]))
                + y_mean[:, orig_cols]
            )
    return pred


def _block_moments(
    feats: Tensor, targets: Tensor, groups: list[NDArray[np.int64]], chunk_rows: int
) -> list[tuple[int, Tensor, Tensor, Tensor, Tensor, float]]:
    """Accumulate exact float64 sufficient statistics per disjoint fold block."""
    d = int(feats.shape[1])
    t_cols = int(targets.shape[1])
    dev = feats.device
    stats: list[tuple[int, Tensor, Tensor, Tensor, Tensor, float]] = []
    for grp in groups:
        idx = torch.as_tensor(grp, dtype=torch.long, device=dev)
        n_b = int(idx.shape[0])
        sx = torch.zeros(d, dtype=torch.float64, device=dev)
        sy = torch.zeros(t_cols, dtype=torch.float64, device=dev)
        mxx = torch.zeros((d, d), dtype=torch.float64, device=dev)
        mxy = torch.zeros((d, t_cols), dtype=torch.float64, device=dev)
        myy = 0.0
        for s in range(0, n_b, chunk_rows):
            sub = idx[s : s + chunk_rows]
            xb = feats[sub].double()
            yb = targets[sub].double()
            sx.add_(xb.sum(0))
            sy.add_(yb.sum(0))
            mxx.addmm_(xb.T, xb)
            mxy.addmm_(xb.T, yb)
            myy += float((yb * yb).sum().item())
        stats.append((n_b, sx, sy, mxx, mxy, myy))
    return stats


def _moments_to_ridge_system(
    stats: list[tuple[int, Tensor, Tensor, Tensor, Tensor, float]],
    tr_blocks: list[int],
    standardize: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Assemble standardized centered ``(gram, rhs, mu, ym, inv_sd)`` from block moments."""
    ntr = sum(stats[b][0] for b in tr_blocks)
    sx = sum((stats[b][1] for b in tr_blocks[1:]), stats[tr_blocks[0]][1].clone())
    sy = sum((stats[b][2] for b in tr_blocks[1:]), stats[tr_blocks[0]][2].clone())
    mxx = sum((stats[b][3] for b in tr_blocks[1:]), stats[tr_blocks[0]][3].clone())
    mxy = sum((stats[b][4] for b in tr_blocks[1:]), stats[tr_blocks[0]][4].clone())
    mu = sx / float(ntr)
    ym = sy / float(ntr)
    cxx = mxx - float(ntr) * torch.outer(mu, mu)
    cxy = mxy - torch.outer(mu, sy)
    if standardize:
        sd = (cxx.diag() / float(max(1, ntr - 1))).clamp_min(0.0).sqrt()
        inv_sd = torch.where(sd > 1e-4, 1.0 / sd.clamp_min(1e-4), torch.zeros_like(sd))
    else:
        inv_sd = torch.ones_like(mu)
    gram = inv_sd[:, None] * cxx * inv_sd[None, :]
    rhs = inv_sd[:, None] * cxy
    return gram, rhs, mu, ym, inv_sd


def _score_val_block_mse(
    evals: Tensor,
    evecs: Tensor,
    proj: Tensor,
    mu: Tensor,
    ym: Tensor,
    inv_sd: Tensor,
    sc: Tensor | None,
    val_stat: tuple[int, Tensor, Tensor, Tensor, Tensor, float],
    alphas: tuple[float, ...],
    t_cols: int,
) -> NDArray[np.float64]:
    """Evaluate negative validation MSE for one held-out block across *alphas*."""
    nv, sxv, syv, mxxv, mxyv, myyv = val_stat
    cxx_v = (
        mxxv
        - torch.outer(mu, sxv)
        - torch.outer(sxv, mu)
        + float(nv) * torch.outer(mu, mu)
    )
    cxy_v = (
        mxyv
        - torch.outer(mu, syv)
        - torch.outer(sxv, ym)
        + float(nv) * torch.outer(mu, ym)
    )
    eff = inv_sd if sc is None else inv_sd * sc
    gvp = eff[:, None] * cxx_v * eff[None, :]
    rvp = eff[:, None] * cxy_v
    rr = (
        myyv
        - 2.0 * float((syv * ym).sum().item())
        + float(nv) * float((ym * ym).sum().item())
    )
    ptp = evecs.T @ gvp @ evecs
    ptr = evecs.T @ rvp
    denom = float(nv * t_cols)
    out = np.empty(len(alphas), dtype=np.float64)
    for ai, alpha in enumerate(alphas):
        c = proj / (evals + alpha)[:, None]
        mse = (
            float(((ptp @ c) * c).sum().item())
            - 2.0 * float((ptr * c).sum().item())
            + rr
        ) / denom
        out[ai] = -mse
    return out


def _run_multilabel_block_cv(
    feats: Tensor,
    targets: Tensor,
    groups: list[NDArray[np.int64]],
    valid_rows: NDArray[np.int64],
    alphas: tuple[float, ...],
    scales_t: list[Tensor | None],
    standardize: bool,
    oof: NDArray[np.float64] | NDArray[np.int64] | None,
) -> list[NDArray[np.float64]]:
    """Run 1-pass sufficient-statistics nested-CV multilabel ridge across fold blocks."""
    d = int(feats.shape[1])
    t_cols = int(targets.shape[1])
    dev = feats.device
    chunk_rows = max(1, _GRAM_CHUNK_ELEMS // max(1, d, t_cols))
    stats = _block_moments(feats, targets, groups, chunk_rows)
    n_blocks = len(groups)
    n_alphas = len(alphas)
    fold_scores_raw: list[NDArray[np.float64]] = []

    best_choices: list[tuple[int, int]]
    if len(scales_t) == 1 and n_alphas == 1:
        best_choices = [(0, 0) for _ in range(n_blocks)]
    else:
        in_scores = np.zeros((n_blocks, len(scales_t), n_alphas), dtype=np.float64)
        for a in range(n_blocks):
            for b in range(a + 1, n_blocks):
                tr_inner = [k for k in range(n_blocks) if k != a and k != b]
                gram, rhs, mu, ym, inv_sd = _moments_to_ridge_system(
                    stats, tr_inner, standardize
                )
                for pi, sc in enumerate(scales_t):
                    if sc is None:
                        gp, rp = gram, rhs
                    else:
                        gp = sc[:, None] * gram * sc[None, :]
                        rp = sc[:, None] * rhs
                    evals, evecs = torch.linalg.eigh(gp)
                    evals = evals.clamp_min(0.0)
                    proj = evecs.T @ rp
                    in_scores[a, pi] += _score_val_block_mse(
                        evals, evecs, proj, mu, ym, inv_sd, sc, stats[b], alphas, t_cols
                    )
                    in_scores[b, pi] += _score_val_block_mse(
                        evals, evecs, proj, mu, ym, inv_sd, sc, stats[a], alphas, t_cols
                    )
        best_choices = []
        for f in range(n_blocks):
            flat_best = int(np.argmax(in_scores[f]))
            best_pi, best_ai = divmod(flat_best, n_alphas)
            if n_alphas > 1 and best_ai in (0, n_alphas - 1):
                warnings.warn(
                    'Ridge alpha selected at grid edge; consider widening alphas.',
                    UserWarning,
                    stacklevel=4,
                )
            best_choices.append((best_pi, best_ai))

    for f in range(n_blocks):
        tr_outer = [b for b in range(n_blocks) if b != f]
        best_pi, best_ai = best_choices[f]

        gram_o, rhs_o, mu_o, ym_o, inv_sd_o = _moments_to_ridge_system(
            stats, tr_outer, standardize
        )
        sc_o = scales_t[best_pi]
        if sc_o is None:
            gp_o, rp_o, eff = gram_o, rhs_o, inv_sd_o
        else:
            gp_o = sc_o[:, None] * gram_o * sc_o[None, :]
            rp_o = sc_o[:, None] * rhs_o
            eff = inv_sd_o * sc_o
        evals_o, evecs_o = torch.linalg.eigh(gp_o)
        evals_o = evals_o.clamp_min(0.0)
        w_std = evecs_o @ ((evecs_o.T @ rp_o) / (evals_o + alphas[best_ai])[:, None])
        w_raw = eff[:, None] * w_std
        bias = ym_o - mu_o @ w_raw

        te_np = groups[f]
        te_t = torch.as_tensor(te_np, dtype=torch.long, device=dev)
        n_te = int(te_t.shape[0])
        pred = torch.empty((n_te, t_cols), dtype=torch.float64, device=dev)
        for s in range(0, n_te, chunk_rows):
            e = min(s + chunk_rows, n_te)
            torch.mm(feats[te_t[s:e]].double(), w_raw, out=pred[s:e])
            pred[s:e].add_(bias)
        fold_scores_raw.append(per_label_average_precision(targets[te_t], pred))
        if oof is not None:
            oof[valid_rows[te_np]] = pred.cpu().numpy()
    return fold_scores_raw


def _run_ridge_cv(
    features: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str,
    folds: int,
    seed: int,
    device: str | torch.device,
    test_mask: NDArray[np.bool_] | None,
    fold_assign: NDArray[np.integer[Any]] | None,
    alphas: tuple[float, ...],
    scale_vectors: list[NDArray[np.float64] | None],
    standardize: bool,
    confusions: list[NDArray[np.int64]] | None,
    reg_metrics: list[Any] | None,
    fold_features: Callable[[NDArray[np.int64]], NDArray[np.floating[Any]]] | None,
    return_oof: bool,
) -> (
    tuple[float | NDArray[np.float64], list[float | NDArray[np.float64]]]
    | tuple[
        float | NDArray[np.float64],
        list[float | NDArray[np.float64]],
        NDArray[np.float64] | NDArray[np.int64],
    ]
):
    """Shared nested-CV closed-form ridge engine for linear and chunked probes."""
    if len(alphas) == 0:
        raise ValueError('alphas must be non-empty.')
    if any(not np.isfinite(a) or a <= 0.0 for a in alphas):
        raise ValueError('All alphas must be finite and positive.')
    if test_mask is not None and fold_features is not None:
        raise ValueError('fold_features applies to k-fold splits only, not test_mask.')

    dev = float64_device(resolve_device(device))
    valid = _valid_feature_label_mask(features, labels, task_type)
    valid_rows = np.flatnonzero(valid)
    n_valid = int(valid_rows.size)
    if n_valid < 2:
        raise ValueError(f'Need at least 2 valid samples, got {n_valid}.')

    feats = torch.as_tensor(
        features if n_valid == len(features) else features[valid],
        dtype=torch.float32,
        device=dev,
    )
    lab_arr = np.asarray(labels)
    multi = task_type == 'regression' and lab_arr.ndim == 2
    class_idx: Tensor | None = None
    n_classes = 0
    if task_type == 'regression':
        y_valid = lab_arr[valid].astype(np.float64)
        targets = torch.as_tensor(y_valid, dtype=torch.float32, device=dev)
        if not multi:
            targets = targets[:, None]
    elif task_type == 'multilabel':
        y_ml = np.nan_to_num(lab_arr[valid].astype(np.float32), nan=0.0)
        targets = torch.as_tensor(y_ml, dtype=torch.float32, device=dev)
    else:
        classes, inverse = np.unique(lab_arr[valid], return_inverse=True)
        n_classes = len(classes)
        class_idx = torch.as_tensor(inverse, dtype=torch.long, device=dev)
        targets = torch.nn.functional.one_hot(class_idx, num_classes=n_classes).float()

    scales_t: list[Tensor | None] = [
        None if sv is None else torch.as_tensor(sv, dtype=torch.float64, device=dev)
        for sv in scale_vectors
    ]

    outer_splits, outer_groups = _resolve_outer_splits(
        n_valid, valid, folds, seed, test_mask, fold_assign
    )

    oof: NDArray[np.float64] | NDArray[np.int64] | None = None
    if return_oof:
        if task_type == 'regression':
            oof_shape = (len(features), targets.shape[1]) if multi else (len(features),)
            oof = np.full(oof_shape, np.nan, dtype=np.float64)
        elif task_type == 'multilabel':
            oof = np.full((len(features), targets.shape[1]), np.nan, dtype=np.float64)
        else:
            oof = np.full(len(features), -1, dtype=np.int64)

    fold_scores_raw: list[NDArray[np.float64]] = []
    block_groups: list[NDArray[np.int64]] | None = None
    if task_type == 'multilabel' and test_mask is None and fold_features is None:
        block_groups = (
            outer_groups if outer_groups is not None else [te for _, te in outer_splits]
        )
        if len(block_groups) < 3 or any(
            n_valid - len(g) - len(h) < feats.shape[1]
            for i, g in enumerate(block_groups)
            for j, h in enumerate(block_groups)
            if i != j
        ):
            block_groups = None

    if block_groups is not None:
        assert oof is None or oof.dtype == np.float64
        fold_scores_raw = _run_multilabel_block_cv(
            feats, targets, block_groups, valid_rows, alphas, scales_t, standardize, oof
        )
    else:
        for f, (tr_np, te_np) in enumerate(outer_splits):
            fx = feats
            if fold_features is not None:
                orig_tr = valid_rows[tr_np]
                fx = torch.as_tensor(
                    fold_features(orig_tr)[valid], dtype=torch.float32, device=dev
                )

            n_targets = targets.shape[1] if task_type == 'regression' else 1
            if len(scales_t) == 1 and len(alphas) == 1:
                chosen_pi = np.zeros(n_targets, dtype=np.int64)
                chosen_ai = np.zeros(n_targets, dtype=np.int64)
            else:
                in_splits = _inner_splits(tr_np, outer_groups, f, folds, seed)
                in_scores = np.mean(
                    [
                        _eval_profiles_alpha_path(
                            fx,
                            targets,
                            class_idx,
                            torch.as_tensor(in_tr, dtype=torch.long, device=dev),
                            torch.as_tensor(in_val, dtype=torch.long, device=dev),
                            alphas,
                            scales_t,
                            task_type,
                            standardize,
                        )
                        for in_tr, in_val in in_splits
                    ],
                    axis=0,
                )  # [P, A, T]
                flat_best = in_scores.reshape(-1, n_targets).argmax(axis=0)
                chosen_pi, chosen_ai = np.divmod(flat_best, len(alphas))
                if len(alphas) > 1 and any(
                    int(ai) in (0, len(alphas) - 1) for ai in chosen_ai
                ):
                    warnings.warn(
                        'Ridge alpha selected at grid edge; consider widening alphas.',
                        UserWarning,
                        stacklevel=3,
                    )

            tr_t = torch.as_tensor(tr_np, dtype=torch.long, device=dev)
            te_t = torch.as_tensor(te_np, dtype=torch.long, device=dev)
            pred = _predict_selected(
                fx,
                targets,
                tr_t,
                te_t,
                alphas,
                scales_t,
                chosen_pi,
                chosen_ai,
                task_type,
                standardize,
            )
            c_te = class_idx[te_t] if class_idx is not None else None
            fold_scores_raw.append(
                _score_predictions(pred, targets[te_t], c_te, task_type)
            )

            if task_type == 'classification' and confusions is not None:
                assert c_te is not None
                confusions.append(confusion_matrix(c_te, pred.argmax(dim=1), n_classes))
            elif task_type == 'regression' and reg_metrics is not None:
                y_te_np = targets[te_t].cpu().numpy()
                pred_np_m = pred.cpu().numpy()
                if multi:
                    reg_metrics.append(
                        [
                            regression_metrics(y_te_np[:, j], pred_np_m[:, j])
                            for j in range(y_te_np.shape[1])
                        ]
                    )
                else:
                    reg_metrics.append(
                        regression_metrics(y_te_np[:, 0], pred_np_m[:, 0])
                    )

            if oof is not None:
                orig_te = valid_rows[te_np]
                if task_type == 'regression':
                    pred_np = pred.cpu().numpy()
                    oof[orig_te] = pred_np if multi else pred_np[:, 0]
                elif task_type == 'multilabel':
                    oof[orig_te] = pred.cpu().numpy()
                else:
                    oof[orig_te] = pred.argmax(dim=1).cpu().numpy().astype(np.int64)

    fold_out: list[float | NDArray[np.float64]]
    if task_type == 'multilabel':
        ap_mat = np.stack(fold_scores_raw, axis=0)
        scored_cols = np.isfinite(ap_mat).any(axis=0)
        score_out: float | NDArray[np.float64] = (
            float(np.mean(np.nanmean(ap_mat[:, scored_cols], axis=0)))
            if bool(scored_cols.any())
            else 0.0
        )
        fold_out = [
            float(np.mean(row[np.isfinite(row)]))
            if bool(np.isfinite(row).any())
            else 0.0
            for row in ap_mat
        ]
    elif multi:
        score_out = np.mean(np.stack(fold_scores_raw, axis=0), axis=0)
        fold_out = list(fold_scores_raw)
    else:
        mean_arr = np.mean(np.stack(fold_scores_raw, axis=0), axis=0)
        score_out = float(mean_arr[0])
        fold_out = [float(fs[0]) for fs in fold_scores_raw]

    if return_oof:
        assert oof is not None
        return score_out, fold_out, oof
    return score_out, fold_out


@overload
def linear_probe_score(
    features: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    folds: int = 5,
    seed: int = 0,
    device: str | torch.device = 'cpu',
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    penalty_weights: NDArray[np.floating[Any]] | None = None,
    standardize: bool = True,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[Any] | None = None,
    fold_features: Callable[[NDArray[np.int64]], NDArray[np.floating[Any]]]
    | None = None,
    return_oof: Literal[False] = False,
) -> tuple[float | NDArray[np.float64], list[float | NDArray[np.float64]]]: ...


@overload
def linear_probe_score(
    features: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    folds: int = 5,
    seed: int = 0,
    device: str | torch.device = 'cpu',
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    penalty_weights: NDArray[np.floating[Any]] | None = None,
    standardize: bool = True,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[Any] | None = None,
    fold_features: Callable[[NDArray[np.int64]], NDArray[np.floating[Any]]]
    | None = None,
    return_oof: Literal[True],
) -> tuple[
    float | NDArray[np.float64],
    list[float | NDArray[np.float64]],
    NDArray[np.float64] | NDArray[np.int64],
]: ...


def linear_probe_score(
    features: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    folds: int = 5,
    seed: int = 0,
    device: str | torch.device = 'cpu',
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    penalty_weights: NDArray[np.floating[Any]] | None = None,
    standardize: bool = True,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[Any] | None = None,
    fold_features: Callable[[NDArray[np.int64]], NDArray[np.floating[Any]]]
    | None = None,
    return_oof: bool = False,
) -> (
    tuple[float | NDArray[np.float64], list[float | NDArray[np.float64]]]
    | tuple[
        float | NDArray[np.float64],
        list[float | NDArray[np.float64]],
        NDArray[np.float64] | NDArray[np.int64],
    ]
):
    """Evaluate frozen features with a nested-CV closed-form ridge linear probe.

    Solves ridge regression (for regression targets) or one-hot ridge (for
    classification) in ``float64`` with an unpenalized intercept via a single
    Gram eigendecomposition per fold, matching
    ``sklearn.linear_model.Ridge(fit_intercept=True)``. Supports single-target
    ``(N,)`` and batched multi-target ``(N, T)`` regression labels.

    Split precedence: ``test_mask`` > ``fold_assign`` > random folds. When
    ``fold_assign`` has at least 3 nonempty groups, inner penalty selection uses
    leave-one-group-out CV over the remaining outer groups.

    Args:
        features: Two-dimensional feature matrix of shape ``(N, D)``.
        labels: Target array of shape ``(N,)`` or ``(N, T)`` (multi-target regression).
        task_type: Either ``'regression'`` (R^2) or ``'classification'`` (accuracy).
        folds: Number of CV folds.
        seed: Random seed for fold partitioning.
        device: PyTorch device string or object.
        test_mask: Optional boolean mask marking held-out test rows.
        fold_assign: Optional integer fold-group assignment per row.
        alphas: Tuple of candidate positive L2 penalties.
        penalty_weights: Optional positive per-channel penalty weights ``g`` of shape
            ``(D,)`` (solving generalized Tikhonov with ``alpha * diag(g)``).
        standardize: Whether to z-score features per training fold, zeroing channels
            with ``std <= 1e-4``.
        confusions: Optional list populated with one ``[C, C]`` confusion matrix per
            scored outer fold (classification only).
        reg_metrics: Optional list populated with per-fold regression metric dicts
            (or lists of dicts for multi-target regression).
        fold_features: Optional callable mapping outer training row indices to a
            replacement ``(N, D')`` feature matrix (e.g. inductive fold-fit PCA).
        return_oof: Whether to also return out-of-fold predictions aligned to *features*.

    Returns:
        ``(mean_score, fold_scores)`` or ``(mean_score, fold_scores, oof_preds)``
        when ``return_oof=True``.

    Raises:
        ValueError: If inputs, penalty weights, or split specifications are invalid.
    """
    scale_vec: NDArray[np.float64] | None = None
    if penalty_weights is not None:
        pw = np.asarray(penalty_weights, dtype=np.float64)
        if pw.ndim != 1 or pw.shape[0] != np.asarray(features).shape[1]:
            raise ValueError(
                'penalty_weights must be 1D with length matching feature dimensionality.'
            )
        if not np.all(np.isfinite(pw)) or bool(np.any(pw <= 0.0)):
            raise ValueError('penalty_weights must be finite and strictly positive.')
        scale_vec = pw**-0.5

    return _run_ridge_cv(
        features,
        labels,
        task_type=task_type,
        folds=folds,
        seed=seed,
        device=device,
        test_mask=test_mask,
        fold_assign=fold_assign,
        alphas=alphas,
        scale_vectors=[scale_vec],
        standardize=standardize,
        confusions=confusions,
        reg_metrics=reg_metrics,
        fold_features=fold_features,
        return_oof=return_oof,
    )


@overload
def chunked_probe_score(
    features: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    folds: int = 5,
    seed: int = 0,
    device: str | torch.device = 'cpu',
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    gammas: tuple[float, ...] = CHUNK_GAMMAS,
    boundaries: tuple[int, ...] = MRL_BOUNDARIES,
    standardize: bool = True,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[Any] | None = None,
    return_oof: Literal[False] = False,
) -> tuple[float | NDArray[np.float64], list[float | NDArray[np.float64]]]: ...


@overload
def chunked_probe_score(
    features: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    folds: int = 5,
    seed: int = 0,
    device: str | torch.device = 'cpu',
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    gammas: tuple[float, ...] = CHUNK_GAMMAS,
    boundaries: tuple[int, ...] = MRL_BOUNDARIES,
    standardize: bool = True,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[Any] | None = None,
    return_oof: Literal[True],
) -> tuple[
    float | NDArray[np.float64],
    list[float | NDArray[np.float64]],
    NDArray[np.float64] | NDArray[np.int64],
]: ...


def chunked_probe_score(
    features: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    folds: int = 5,
    seed: int = 0,
    device: str | torch.device = 'cpu',
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    gammas: tuple[float, ...] = CHUNK_GAMMAS,
    boundaries: tuple[int, ...] = MRL_BOUNDARIES,
    standardize: bool = True,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[Any] | None = None,
    return_oof: bool = False,
) -> (
    tuple[float | NDArray[np.float64], list[float | NDArray[np.float64]]]
    | tuple[
        float | NDArray[np.float64],
        list[float | NDArray[np.float64]],
        NDArray[np.float64] | NDArray[np.int64],
    ]
):
    """Evaluate features with MIND's nested-CV Chunked Penalty ridge probe.

    Selects ``(gamma, alpha)`` jointly inside each outer training pool using inner
    CV (standardizing strictly inside each inner fold with zero leakage), where
    chunk ``j`` receives penalty ``alpha * gamma ** j``.

    Args:
        features: Two-dimensional feature matrix of shape ``(N, D)``.
        labels: Target array of shape ``(N,)`` or ``(N, T)`` (multi-target regression).
        task_type: Either ``'regression'`` (R^2) or ``'classification'`` (accuracy).
        folds: Number of CV folds.
        seed: Random seed for fold partitioning.
        device: PyTorch device string or object.
        test_mask: Optional boolean mask marking held-out test rows.
        fold_assign: Optional integer fold-group assignment per row.
        alphas: Tuple of candidate positive base L2 penalties.
        gammas: Tuple of candidate chunk penalty multipliers (>= 1.0).
        boundaries: Strictly increasing positive integer chunk boundaries.
        standardize: Whether to z-score features per training fold.
        confusions: Optional list populated with per-fold confusion matrices.
        reg_metrics: Optional list populated with per-fold regression metric dicts
            (or lists of dicts for multi-target regression).
        return_oof: Whether to also return out-of-fold predictions.

    Returns:
        ``(mean_score, fold_scores)`` or ``(mean_score, fold_scores, oof_preds)``
        when ``return_oof=True``.

    Raises:
        ValueError: If *gammas* is empty or any parameter is invalid.
    """
    if len(gammas) == 0:
        raise ValueError('gammas must be non-empty.')
    feat_arr = np.asarray(features)
    if feat_arr.ndim != 2:
        raise ValueError(f'features must be 2D, got shape {feat_arr.shape}.')
    dim = feat_arr.shape[1]
    scale_vectors: list[NDArray[np.float64] | None] = [
        None
        if gamma == 1.0
        else chunked_penalty_weights(dim, gamma, boundaries) ** -0.5
        for gamma in gammas
    ]
    return _run_ridge_cv(
        features,
        labels,
        task_type=task_type,
        folds=folds,
        seed=seed,
        device=device,
        test_mask=test_mask,
        fold_assign=fold_assign,
        alphas=alphas,
        scale_vectors=scale_vectors,
        standardize=standardize,
        confusions=confusions,
        reg_metrics=reg_metrics,
        fold_features=None,
        return_oof=return_oof,
    )


__all__ = (
    'CHUNK_GAMMAS',
    'MRL_BOUNDARIES',
    'RIDGE_ALPHAS',
    'RidgeCP',
    'chunked_penalty_weights',
    'chunked_probe_score',
    'fit_ridge_cp',
    'linear_probe_score',
    'power_penalty_weights',
)
