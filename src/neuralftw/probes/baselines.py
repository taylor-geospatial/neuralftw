# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Strong encoder-free spatial baselines: Spherical Matern Nystrom, GBM, and RFSI."""

import math
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import KDTree
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

from .._utils import resolve_device
from ..models.encoders import SphericalHarmonicLocationEncoder
from .linear import _inner_splits, _resolve_outer_splits
from .metrics import confusion_matrix, regression_metrics
from .spatial import _valid_coord_label_mask
from .splits import EARTH_RADIUS_KM, _chord_to_km, _kdtree_workers, _unit_xyz

DEFAULT_MATERN_LENGTHSCALES_KM: tuple[float, ...] = (
    50.0,
    200.0,
    800.0,
    3000.0,
    10000.0,
)
DEFAULT_MATERN_NUS: tuple[float, ...] = (0.5, 1.5)
DEFAULT_MATERN_ALPHAS: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def _fibonacci_hemisphere_axes(n_axes: int) -> NDArray[np.float64]:
    """Return *n_axes* deterministic unit vectors evenly distributed on the hemisphere."""
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    idx = np.arange(n_axes, dtype=np.float64) + 0.5
    z = idx / n_axes
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = 2.0 * math.pi * idx / golden
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)


def _rotated_coord_features(
    lat: NDArray[np.float64], lon: NDArray[np.float64], n_axes: int
) -> NDArray[np.float32]:
    """Build rotated spherical coordinate features ``[lat, lon, x, y, z, proj...]``."""
    xyz = _unit_xyz(lat, lon)
    axes = _fibonacci_hemisphere_axes(n_axes)
    proj = xyz @ axes.T
    return np.column_stack([lat, lon, xyz, proj]).astype(np.float32)


def _sh3_drift_features(
    lat: NDArray[np.float64], lon: NDArray[np.float64]
) -> NDArray[np.float32]:
    """Compute degree-3 real spherical harmonic global drift features (16 dims)."""
    enc = SphericalHarmonicLocationEncoder(degree=3, device='cpu')
    coords = torch.as_tensor(np.column_stack([lon, lat]), dtype=torch.float32)
    with torch.inference_mode():
        return enc(coords).numpy().astype(np.float32)


def _geodesic_dist_km(xyz_a: torch.Tensor, xyz_b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise great-circle distances in km on unit-sphere 3D vectors."""
    dots = (xyz_a @ xyz_b.T).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(dots) * EARTH_RADIUS_KM


def _matern_kernel(
    dist_km: torch.Tensor, lengthscale_km: float, nu: float
) -> torch.Tensor:
    """Evaluate isotropic Matern covariance kernel for ``nu in {0.5, 1.5, 2.5}``."""
    r = dist_km / lengthscale_km
    if nu == 0.5:
        return torch.exp(-r)
    if nu == 1.5:
        s = math.sqrt(3.0) * r
        return (1.0 + s) * torch.exp(-s)
    s = math.sqrt(5.0) * r
    return (1.0 + s + (s * s) / 3.0) * torch.exp(-s)


def _float64_device(dev: torch.device) -> torch.device:
    """Return *dev* if it supports float64 (CPU/CUDA), else CPU (for MPS)."""
    return torch.device('cpu') if dev.type == 'mps' else dev


def _nystrom_inv_sqrt(
    d_mm: torch.Tensor, lengthscale_km: float, nu: float, dev: torch.device
) -> torch.Tensor:
    """Compute ``(K_MM + eps I)^{-1/2}`` in float64 and cast back to float32."""
    sdev = _float64_device(dev)
    k_mm = _matern_kernel(d_mm, lengthscale_km, nu).to(sdev).to(torch.float64)
    k_mm.diagonal().add_(1e-5)
    eigvals, eigvecs = torch.linalg.eigh(k_mm)
    inv_sqrt = (eigvecs * eigvals.clamp_min(1e-6).rsqrt().unsqueeze(0)) @ eigvecs.T
    return inv_sqrt.to(dev, torch.float32)


def _ridge_solve_batch(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    alphas: tuple[float, ...],
) -> list[torch.Tensor]:
    """Standardize features and solve primal Ridge for every penalty in *alphas*."""
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-6)
    xa = (x_tr - mu) / sd
    xb = (x_te - mu) / sd
    y_mu = y_tr.mean(dim=0, keepdim=True)
    yc = y_tr - y_mu
    n_tr, d_dim = xa.shape
    sdev = _float64_device(xa.device)
    xtx = (xa.T @ xa).to(sdev).to(torch.float64)
    xty = (xa.T @ yc).to(sdev).to(torch.float64)
    eye = torch.eye(d_dim, device=sdev, dtype=torch.float64)
    preds: list[torch.Tensor] = []
    for alpha in alphas:
        w = torch.linalg.solve(xtx + (alpha * n_tr) * eye, xty).to(
            xa.device, torch.float32
        )
        preds.append(xb @ w + y_mu)
    return preds


def _r2_score_np(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Compute coefficient of determination R^2 with zero-variance protection."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = max(float(np.sum((y_true - y_true.mean()) ** 2)), 1e-12)
    return 1.0 - ss_res / ss_tot


def _encode_targets(
    labels: NDArray[Any], valid: NDArray[np.bool_], is_reg: bool
) -> tuple[NDArray[np.float64], NDArray[np.int64], int]:
    """Extract valid targets as float64 (regression) or contiguous int64 (cls)."""
    lab = np.asarray(labels)[valid]
    if is_reg:
        return lab.astype(np.float64), np.empty(0, dtype=np.int64), 0
    classes, y_cls = np.unique(lab, return_inverse=True)
    return np.empty(0, dtype=np.float64), y_cls.astype(np.int64), len(classes)


def _score_fold(
    y_reg: NDArray[np.float64],
    y_cls: NDArray[np.int64],
    te_idx: NDArray[np.int64],
    pred: NDArray[Any],
    is_reg: bool,
    n_classes: int,
    confusions: list[NDArray[np.int64]] | None,
    reg_metrics: list[dict[str, float]] | None,
) -> float:
    """Record optional secondary metrics and return primary fold score."""
    if is_reg:
        y_te = y_reg[te_idx]
        p_arr = np.asarray(pred, dtype=np.float64)
        if reg_metrics is not None:
            reg_metrics.append(regression_metrics(y_te, p_arr))
        return _r2_score_np(y_te, p_arr)
    y_te_cls = y_cls[te_idx]
    p_cls = np.asarray(pred, dtype=np.int64)
    if confusions is not None:
        confusions.append(confusion_matrix(y_te_cls, p_cls, n_classes))
    return float(np.mean(p_cls == y_te_cls))


def matern_probe_score(
    lat: NDArray[np.floating[Any]],
    lon: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    n_landmarks: int = 1024,
    lengthscales_km: tuple[float, ...] = DEFAULT_MATERN_LENGTHSCALES_KM,
    nus: tuple[float, ...] = DEFAULT_MATERN_NUS,
    alphas: tuple[float, ...] = DEFAULT_MATERN_ALPHAS,
    folds: int = 5,
    seed: int = 0,
    device: str | torch.device = 'cpu',
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[dict[str, float]] | None = None,
) -> tuple[float, list[float]]:
    r"""Evaluate data-adaptive Spherical Matern Nystrom Kernel Ridge with SH-3 drift.

    Inside each outer fold, samples up to *n_landmarks* training coordinates,
    selects ``(nu, lengthscale_km, alpha)`` via nested inner validation on exact
    great-circle geodesic Matern covariance features augmented with degree-3
    spherical harmonic drift, and evaluates primal Ridge on the test fold.

    If you use this baseline in your research, please cite:

    .. code-block:: bibtex

        @inproceedings{williams2000nystrom,
            title={Using the {Nystr{\"o}m} Method to Speed Up Kernel Machines},
            author={Williams, Christopher K. I. and Seeger, Matthias},
            booktitle={Advances in Neural Information Processing Systems},
            volume={13},
            pages={682--688},
            year={2000}
        }

        @article{guinness2016isotropic,
            title={Isotropic covariance functions on spheres: Some properties and modeling considerations},
            author={Guinness, Joseph and Fuentes, Montserrat},
            journal={Journal of Multivariate Analysis},
            volume={143},
            pages={143--152},
            year={2016},
            doi={10.1016/j.jmva.2015.08.018}
        }

    Args:
        lat: One-dimensional array of latitudes in degrees.
        lon: One-dimensional array of longitudes in degrees.
        labels: One-dimensional target array.
        task_type: Either ``'regression'`` (R^2) or ``'classification'`` (accuracy).
        n_landmarks: Maximum number of training Nystrom landmarks per fold.
        lengthscales_km: Candidate geodesic length scales in kilometers.
        nus: Candidate Matern smoothness parameters in ``{0.5, 1.5, 2.5}``.
        alphas: Candidate Ridge regularization penalties.
        folds: Number of CV folds.
        seed: Random seed for fold splitting and landmark sampling.
        device: Target PyTorch device (``'cpu'``, ``'cuda'``, or ``'mps'``).
        test_mask: Optional boolean mask marking held-out test rows.
        fold_assign: Optional integer fold-group assignment per row.
        confusions: Optional list populated with per-fold confusion matrices
            (classification only).
        reg_metrics: Optional list populated with per-fold regression metric dicts
            (regression only).

    Returns:
        Tuple ``(mean_score, fold_scores)``.

    Raises:
        ValueError: If hyperparameters, inputs, or splits are invalid.
    """
    if n_landmarks < 1:
        raise ValueError(f'n_landmarks must be at least 1, got {n_landmarks}.')
    if not lengthscales_km or any(ell <= 0.0 for ell in lengthscales_km):
        raise ValueError('lengthscales_km must be non-empty positive floats.')
    if not nus or any(nu not in (0.5, 1.5, 2.5) for nu in nus):
        raise ValueError('nus must be non-empty values in {0.5, 1.5, 2.5}.')
    if not alphas or any(a <= 0.0 for a in alphas):
        raise ValueError('alphas must be non-empty positive floats.')

    valid = _valid_coord_label_mask(lat, lon, labels, task_type)
    n_valid = int(valid.sum())
    if n_valid < 2:
        raise ValueError(f'Need at least 2 valid samples, got {n_valid}.')

    la = np.asarray(lat, dtype=np.float64)[valid]
    lo = np.asarray(lon, dtype=np.float64)[valid]
    is_reg = task_type == 'regression'
    y_reg, y_cls, n_classes = _encode_targets(labels, valid, is_reg)

    outer_splits, outer_groups = _resolve_outer_splits(
        n_valid, valid, folds, seed, test_mask, fold_assign
    )

    dev = resolve_device(device)
    xyz_t = torch.as_tensor(_unit_xyz(la, lo), dtype=torch.float32, device=dev)
    sh3_t = torch.as_tensor(
        _sh3_drift_features(la, lo), dtype=torch.float32, device=dev
    )
    if is_reg:
        y_t = torch.as_tensor(y_reg, dtype=torch.float32, device=dev).unsqueeze(-1)
    else:
        y_t = torch.nn.functional.one_hot(
            torch.as_tensor(y_cls, dtype=torch.long, device=dev), num_classes=n_classes
        ).to(torch.float32)

    fold_scores: list[float] = []
    for f, (tr_idx, te_idx) in enumerate(outer_splits):
        rng = np.random.default_rng(seed + f)
        in_tr, in_va = _inner_splits(tr_idx, outer_groups, f, folds, seed)[0]

        m_in = min(n_landmarks, len(in_tr))
        lm_in_idx = in_tr[rng.choice(len(in_tr), size=m_in, replace=False)]
        lm_in = xyz_t[lm_in_idx]
        d_in_tr = _geodesic_dist_km(xyz_t[in_tr], lm_in)
        d_in_va = _geodesic_dist_km(xyz_t[in_va], lm_in)
        d_mm_in = _geodesic_dist_km(lm_in, lm_in)

        best_nu = nus[0]
        best_ell = lengthscales_km[0]
        best_alpha = alphas[0]
        best_sc = -float('inf')
        for nu in nus:
            for ell in lengthscales_km:
                inv_sqrt = _nystrom_inv_sqrt(d_mm_in, ell, nu, dev)
                x_itr = torch.cat(
                    [sh3_t[in_tr], _matern_kernel(d_in_tr, ell, nu) @ inv_sqrt], dim=1
                )
                x_iva = torch.cat(
                    [sh3_t[in_va], _matern_kernel(d_in_va, ell, nu) @ inv_sqrt], dim=1
                )
                preds_va = _ridge_solve_batch(x_itr, y_t[in_tr], x_iva, alphas)
                for alpha, p_va in zip(alphas, preds_va, strict=True):
                    if is_reg:
                        sc = _r2_score_np(y_reg[in_va], p_va.squeeze(-1).cpu().numpy())
                    else:
                        sc = float(
                            np.mean(p_va.argmax(dim=1).cpu().numpy() == y_cls[in_va])
                        )
                    if sc > best_sc:
                        best_sc = sc
                        best_nu = nu
                        best_ell = ell
                        best_alpha = alpha

        m_full = min(n_landmarks, len(tr_idx))
        lm_full_idx = tr_idx[rng.choice(len(tr_idx), size=m_full, replace=False)]
        lm_full = xyz_t[lm_full_idx]
        d_mm = _geodesic_dist_km(lm_full, lm_full)
        inv_sqrt_full = _nystrom_inv_sqrt(d_mm, best_ell, best_nu, dev)
        x_tr = torch.cat(
            [
                sh3_t[tr_idx],
                _matern_kernel(
                    _geodesic_dist_km(xyz_t[tr_idx], lm_full), best_ell, best_nu
                )
                @ inv_sqrt_full,
            ],
            dim=1,
        )
        x_te = torch.cat(
            [
                sh3_t[te_idx],
                _matern_kernel(
                    _geodesic_dist_km(xyz_t[te_idx], lm_full), best_ell, best_nu
                )
                @ inv_sqrt_full,
            ],
            dim=1,
        )
        pred_t = _ridge_solve_batch(x_tr, y_t[tr_idx], x_te, (best_alpha,))[0]
        pred_np: NDArray[Any] = (
            pred_t.squeeze(-1).cpu().numpy()
            if is_reg
            else pred_t.argmax(dim=1).cpu().numpy()
        )
        fold_scores.append(
            _score_fold(
                y_reg,
                y_cls,
                te_idx,
                pred_np,
                is_reg,
                n_classes,
                confusions,
                reg_metrics,
            )
        )

    return float(np.mean(fold_scores)), fold_scores


def gbm_probe_score(
    lat: NDArray[np.floating[Any]],
    lon: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    n_axes: int = 16,
    max_iter: int = 150,
    learning_rate: float = 0.1,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    folds: int = 5,
    seed: int = 0,
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[dict[str, float]] | None = None,
) -> tuple[float, list[float]]:
    r"""Evaluate histogram gradient-boosted trees on rotated spherical coordinates.

    Encodes coordinates into ``[lat, lon, x, y, z]`` plus *n_axes* evenly spaced
    Fibonacci-hemisphere oblique projections to eliminate axis-aligned tree
    artifacts, then fits scikit-learn's :class:`HistGradientBoostingRegressor`
    or :class:`HistGradientBoostingClassifier`.

    If you use this baseline in your research, please cite:

    .. code-block:: bibtex

        @article{moller2020oblique,
            title={Oblique geographic coordinates as covariates for digital soil mapping},
            author={M{\o}ller, Anders Bj{\o}rn and Beucher, Am{\'e}lie Marie and Pouladi, Nastaran and Greve, Mogens Humlekrog},
            journal={SOIL},
            volume={6},
            number={2},
            pages={269--289},
            year={2020},
            doi={10.5194/soil-6-269-2020}
        }

        @inproceedings{ke2017lightgbm,
            title={{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
            author={Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
            booktitle={Advances in Neural Information Processing Systems},
            volume={30},
            year={2017}
        }

    Args:
        lat: One-dimensional array of latitudes in degrees.
        lon: One-dimensional array of longitudes in degrees.
        labels: One-dimensional target array.
        task_type: Either ``'regression'`` (R^2) or ``'classification'`` (accuracy).
        n_axes: Number of Fibonacci-hemisphere oblique projection axes.
        max_iter: Maximum boosting iterations.
        learning_rate: Shrinkage step size for boosting.
        max_leaf_nodes: Maximum leaves per tree.
        min_samples_leaf: Minimum training samples per leaf.
        folds: Number of CV folds.
        seed: Random seed for fold splitting and boosting.
        test_mask: Optional boolean mask marking held-out test rows.
        fold_assign: Optional integer fold-group assignment per row.
        confusions: Optional list populated with per-fold confusion matrices
            (classification only).
        reg_metrics: Optional list populated with per-fold regression metric dicts
            (regression only).

    Returns:
        Tuple ``(mean_score, fold_scores)``.

    Raises:
        ValueError: If hyperparameters, inputs, or splits are invalid.
    """
    if n_axes < 1 or max_iter < 1 or max_leaf_nodes < 2 or min_samples_leaf < 1:
        raise ValueError(
            'n_axes, max_iter, min_samples_leaf must be >= 1 and max_leaf_nodes >= 2.'
        )
    if learning_rate <= 0.0:
        raise ValueError(f'learning_rate must be positive, got {learning_rate}.')

    valid = _valid_coord_label_mask(lat, lon, labels, task_type)
    n_valid = int(valid.sum())
    if n_valid < 2:
        raise ValueError(f'Need at least 2 valid samples, got {n_valid}.')

    la = np.asarray(lat, dtype=np.float64)[valid]
    lo = np.asarray(lon, dtype=np.float64)[valid]
    is_reg = task_type == 'regression'
    y_reg, y_cls, n_classes = _encode_targets(labels, valid, is_reg)
    feats = _rotated_coord_features(la, lo, n_axes)

    outer_splits, _ = _resolve_outer_splits(
        n_valid, valid, folds, seed, test_mask, fold_assign
    )

    fold_scores: list[float] = []
    for f, (tr_idx, te_idx) in enumerate(outer_splits):
        x_tr, x_te = feats[tr_idx], feats[te_idx]
        if is_reg:
            early_stop = len(tr_idx) >= 50
            reg = HistGradientBoostingRegressor(
                max_iter=max_iter,
                learning_rate=learning_rate,
                max_leaf_nodes=max_leaf_nodes,
                min_samples_leaf=min(min_samples_leaf, max(1, len(tr_idx) // 4)),
                early_stopping=early_stop,
                n_iter_no_change=10,
                random_state=seed + f,
            )
            reg.fit(x_tr, y_reg[tr_idx])
            pred: NDArray[Any] = np.asarray(reg.predict(x_te), dtype=np.float64)
        else:
            y_tr = y_cls[tr_idx]
            uniq, counts = np.unique(y_tr, return_counts=True)
            if len(uniq) < 2:
                pred = np.full(len(te_idx), int(uniq[0]), dtype=np.int64)
            else:
                early_stop = len(tr_idx) >= 50 and int(counts.min()) >= 2
                eff_iter = min(max_iter, 30) if len(uniq) > 50 else max_iter
                eff_leaf = min(
                    min_samples_leaf, max(2, len(tr_idx) // max(4 * len(uniq), 4))
                )
                clf = HistGradientBoostingClassifier(
                    max_iter=eff_iter,
                    learning_rate=learning_rate,
                    max_leaf_nodes=max_leaf_nodes,
                    min_samples_leaf=eff_leaf,
                    early_stopping=early_stop,
                    n_iter_no_change=10,
                    random_state=seed + f,
                )
                clf.fit(x_tr, y_tr)
                pred = np.asarray(clf.predict(x_te), dtype=np.int64)
        fold_scores.append(
            _score_fold(
                y_reg, y_cls, te_idx, pred, is_reg, n_classes, confusions, reg_metrics
            )
        )

    return float(np.mean(fold_scores)), fold_scores


def _spatial_lag_block(
    xyz_tr: NDArray[np.float64],
    y_tr: NDArray[Any],
    xyz_q: NDArray[np.float64],
    *,
    is_reg: bool,
    k: int,
    leave_one_out: bool,
) -> NDArray[np.float32]:
    """Build leak-free geodesic k-NN target-lag and distance features for RFSI."""
    tree = KDTree(xyz_tr)
    k_eff = min(k, len(xyz_tr) - (1 if leave_one_out else 0))
    k_query = k_eff + (1 if leave_one_out else 0)
    chords_raw, idxs_raw = tree.query(xyz_q, k=k_query, workers=_kdtree_workers())
    chords = np.asarray(chords_raw, dtype=np.float64)
    idxs = np.asarray(idxs_raw, dtype=np.int64)
    if chords.ndim == 1:
        chords = chords[:, None]
        idxs = idxs[:, None]
    if leave_one_out:
        chords = chords[:, 1:]
        idxs = idxs[:, 1:]

    dists = _chord_to_km(chords)
    log_d = np.log1p(dists)
    w = 1.0 / np.maximum(dists, 0.01)
    w_norm = w / np.sum(w, axis=1, keepdims=True)
    nn_y = y_tr[idxs]

    if is_reg:
        nn_f = nn_y.astype(np.float64)
        idw_mean = np.sum(w_norm * nn_f, axis=1, keepdims=True)
        nn_std = np.std(nn_f, axis=1, keepdims=True)
        return np.hstack([nn_f, log_d, idw_mean, nn_std]).astype(np.float32)

    # For classification, keep compact summary features independent of class count
    # (nearest-k neighbor labels + log-distances + local distance/agreement stats)
    # so RFSI scales cleanly to high-cardinality tasks like 718-class ecoregions.
    top_label = nn_y[:, :1]
    agree_frac = np.mean(nn_y == top_label, axis=1, keepdims=True)
    idw_top_w = np.sum(w_norm * (nn_y == top_label), axis=1, keepdims=True)
    return np.hstack([nn_y.astype(np.float64), log_d, agree_frac, idw_top_w]).astype(
        np.float32
    )


def rfsi_probe_score(
    lat: NDArray[np.floating[Any]],
    lon: NDArray[np.floating[Any]],
    labels: NDArray[Any],
    *,
    task_type: str = 'regression',
    k: int = 20,
    n_axes: int = 16,
    n_estimators: int = 200,
    min_samples_leaf: int = 2,
    folds: int = 5,
    seed: int = 0,
    test_mask: NDArray[np.bool_] | None = None,
    fold_assign: NDArray[np.integer[Any]] | None = None,
    confusions: list[NDArray[np.int64]] | None = None,
    reg_metrics: list[dict[str, float]] | None = None,
) -> tuple[float, list[float]]:
    r"""Evaluate Random Forest Spatial Interpolation (RFSI) with geodesic k-NN lags.

    Implements Sekulic et al. (2020) RFSI on rotated spherical coordinates
    augmented with the *k* nearest training observations and their geodesic
    distances (computed strictly leave-one-out on the training fold and from
    the training tree only on the test fold).

    If you use this baseline in your research, please cite:

    .. code-block:: bibtex

        @article{sekulic2020random,
            title={Random Forest Spatial Interpolation},
            author={Sekuli{\'c}, Aleksandar and Kilibarda, Milan and Heuvelink, Gerard B. M. and Nikoli{\'c}, Mladen and Bajat, Branislav},
            journal={Remote Sensing},
            volume={12},
            number={10},
            pages={1687},
            year={2020},
            doi={10.3390/rs12101687}
        }

        @article{moller2020oblique,
            title={Oblique geographic coordinates as covariates for digital soil mapping},
            author={M{\o}ller, Anders Bj{\o}rn and Beucher, Am{\'e}lie Marie and Pouladi, Nastaran and Greve, Mogens Humlekrog},
            journal={SOIL},
            volume={6},
            number={2},
            pages={269--289},
            year={2020},
            doi={10.5194/soil-6-269-2020}
        }

    Args:
        lat: One-dimensional array of latitudes in degrees.
        lon: One-dimensional array of longitudes in degrees.
        labels: One-dimensional target array.
        task_type: Either ``'regression'`` (R^2) or ``'classification'`` (accuracy).
        k: Number of nearest training neighbors used for spatial lag features.
        n_axes: Number of Fibonacci-hemisphere oblique projection axes.
        n_estimators: Number of trees in the random forest.
        min_samples_leaf: Minimum training samples per tree leaf.
        folds: Number of CV folds.
        seed: Random seed for fold splitting and forest construction.
        test_mask: Optional boolean mask marking held-out test rows.
        fold_assign: Optional integer fold-group assignment per row.
        confusions: Optional list populated with per-fold confusion matrices
            (classification only).
        reg_metrics: Optional list populated with per-fold regression metric dicts
            (regression only).

    Returns:
        Tuple ``(mean_score, fold_scores)``.

    Raises:
        ValueError: If hyperparameters, inputs, or splits are invalid.
    """
    if k < 1 or n_axes < 1 or n_estimators < 1 or min_samples_leaf < 1:
        raise ValueError(
            'k, n_axes, n_estimators, and min_samples_leaf must be at least 1.'
        )

    valid = _valid_coord_label_mask(lat, lon, labels, task_type)
    n_valid = int(valid.sum())
    if n_valid < 3:
        raise ValueError(f'Need at least 3 valid samples for RFSI, got {n_valid}.')

    la = np.asarray(lat, dtype=np.float64)[valid]
    lo = np.asarray(lon, dtype=np.float64)[valid]
    is_reg = task_type == 'regression'
    y_reg, y_cls, n_classes = _encode_targets(labels, valid, is_reg)
    rc = _rotated_coord_features(la, lo, n_axes)
    xyz = _unit_xyz(la, lo)
    workers = _kdtree_workers()

    outer_splits, _ = _resolve_outer_splits(
        n_valid, valid, folds, seed, test_mask, fold_assign
    )

    fold_scores: list[float] = []
    for f, (tr_idx, te_idx) in enumerate(outer_splits):
        y_tr: NDArray[Any] = y_reg[tr_idx] if is_reg else y_cls[tr_idx]
        lag_tr = _spatial_lag_block(
            xyz[tr_idx], y_tr, xyz[tr_idx], is_reg=is_reg, k=k, leave_one_out=True
        )
        lag_te = _spatial_lag_block(
            xyz[tr_idx], y_tr, xyz[te_idx], is_reg=is_reg, k=k, leave_one_out=False
        )
        x_tr = np.hstack([rc[tr_idx], lag_tr])
        x_te = np.hstack([rc[te_idx], lag_te])
        if is_reg:
            reg = RandomForestRegressor(
                n_estimators=n_estimators,
                min_samples_leaf=min_samples_leaf,
                max_features='sqrt',
                random_state=seed + f,
                n_jobs=workers,
            )
            reg.fit(x_tr, y_reg[tr_idx])
            pred: NDArray[Any] = np.asarray(reg.predict(x_te), dtype=np.float64)
        else:
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                min_samples_leaf=min_samples_leaf,
                max_features='sqrt',
                random_state=seed + f,
                n_jobs=workers,
            )
            clf.fit(x_tr, y_cls[tr_idx])
            pred = np.asarray(clf.predict(x_te), dtype=np.int64)
        fold_scores.append(
            _score_fold(
                y_reg, y_cls, te_idx, pred, is_reg, n_classes, confusions, reg_metrics
            )
        )

    return float(np.mean(fold_scores)), fold_scores


__all__ = (
    'DEFAULT_MATERN_ALPHAS',
    'DEFAULT_MATERN_LENGTHSCALES_KM',
    'DEFAULT_MATERN_NUS',
    'gbm_probe_score',
    'matern_probe_score',
    'rfsi_probe_score',
)
