# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Sufficient-statistics nested-CV block solver for multi-label ridge probes."""

import warnings
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .metrics import per_label_average_precision

_GRAM_CHUNK_ELEMS: int = 8_000_000


class _BlockMoments(NamedTuple):
    """Exact centered float64 sufficient statistics for one disjoint fold block."""

    n: int
    mu: Tensor
    ym: Tensor
    cxx: Tensor
    cxy: Tensor
    cyy: float


def aggregate_multilabel_fold_aps(
    ap_list: Sequence[NDArray[np.float64]],
) -> tuple[float, list[float]]:
    """Aggregate per-fold per-label AP vectors using species-first averaging.

    Averages AP across eligible folds for each label first, then averages across
    labels with at least one finite fold score. Returns ``NaN`` when no label
    meets the positive-count threshold in any fold (and ``NaN`` for individual
    unscorable folds).

    Args:
        ap_list: Sequence of ``(T,)`` per-label AP arrays, one per outer fold.

    Returns:
        Tuple ``(species_first_map, fold_mean_aps)``.
    """
    ap_mat = np.stack(ap_list, axis=0)
    scored_cols = np.isfinite(ap_mat).any(axis=0)
    score = (
        float(np.mean(np.nanmean(ap_mat[:, scored_cols], axis=0)))
        if bool(scored_cols.any())
        else float('nan')
    )
    fold_scores = [
        float(np.mean(row[np.isfinite(row)]))
        if bool(np.isfinite(row).any())
        else float('nan')
        for row in ap_mat
    ]
    return score, fold_scores


def spectral_mse_path(
    ptp: Tensor,
    ptr: Tensor,
    rr: float,
    evals: Tensor,
    proj: Tensor,
    alphas_t: Tensor,
    denom: float,
    *,
    ppt: Tensor | None = None,
) -> Tensor:
    r"""Compute negative validation MSE across all *alphas_t* in one vectorized pass.

    With spectral weights :math:`C_a = \operatorname{diag}((\lambda + a)^{-1}) P`,
    the residual norm satisfies
    :math:`\operatorname{tr}(C_a^T (P_v^T P_v) C_a) = d_a^T ((P_v^T P_v) \odot (P P^T)) d_a`
    and :math:`\operatorname{tr}((P_v^T R_v)^T C_a) = d_a^T ((P_v^T R_v \odot P)\mathbf{1})`,
    avoiding per-alpha loops, host syncs, and ``(A, R, T)`` allocations.

    Args:
        ptp: Projected validation Gram matrix ``V^T G_val V`` of shape ``(R, R)``.
        ptr: Projected validation RHS ``V^T R_val`` of shape ``(R, T)``.
        rr: Centered validation target squared Frobenius norm.
        evals: Clamped non-negative eigenvalues of shape ``(R,)``.
        proj: Projected training RHS ``V^T R_tr`` of shape ``(R, T)``.
        alphas_t: 1D float64 tensor of positive ridge penalties, shape ``(A,)``.
        denom: Scalar element count ``n_val * T``.
        ppt: Optional precomputed ``proj @ proj.T`` of shape ``(R, R)`` to reuse
            across multiple validation blocks sharing the same training fold.

    Returns:
        1D float64 tensor of negative validation MSEs of shape ``(A,)``.
    """
    inv = 1.0 / (evals[:, None] + alphas_t[None, :])
    proj_gram = proj @ proj.T if ppt is None else ppt
    quad = (((ptp * proj_gram) @ inv) * inv).sum(dim=0)
    lin = (ptr * proj).sum(dim=1) @ inv
    return -(quad - 2.0 * lin + rr) / denom


def _block_moments(
    feats: Tensor, targets: Tensor, groups: list[NDArray[np.int64]], chunk_rows: int
) -> list[_BlockMoments]:
    """Accumulate centered float64 sufficient statistics per disjoint fold block."""
    d = int(feats.shape[1])
    t_cols = int(targets.shape[1])
    dev = feats.device
    stats: list[_BlockMoments] = []
    for grp in groups:
        idx = torch.as_tensor(grp, dtype=torch.long, device=dev)
        n_b = int(idx.shape[0])
        sx = torch.zeros(d, dtype=torch.float64, device=dev)
        sy = torch.zeros(t_cols, dtype=torch.float64, device=dev)
        for s in range(0, n_b, chunk_rows):
            sub = idx[s : s + chunk_rows]
            sx.add_(feats[sub].double().sum(0))
            sy.add_(targets[sub].double().sum(0))
        mu = sx / float(n_b)
        ym = sy / float(n_b)

        cxx = torch.zeros((d, d), dtype=torch.float64, device=dev)
        cxy = torch.zeros((d, t_cols), dtype=torch.float64, device=dev)
        cyy = 0.0
        for s in range(0, n_b, chunk_rows):
            sub = idx[s : s + chunk_rows]
            xb = feats[sub].double()
            xb.sub_(mu)
            yb = targets[sub].double()
            yb.sub_(ym)
            cxx.addmm_(xb.T, xb)
            cxy.addmm_(xb.T, yb)
            cyy += float((yb * yb).sum().item())
        stats.append(_BlockMoments(n=n_b, mu=mu, ym=ym, cxx=cxx, cxy=cxy, cyy=cyy))
    return stats


def _moments_to_ridge_system(
    stats: Sequence[_BlockMoments], tr_blocks: Sequence[int], standardize: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Assemble standardized centered ``(gram, rhs, mu, ym, inv_sd)`` via Chan's formula."""
    ntr = sum(stats[b].n for b in tr_blocks)
    first = stats[tr_blocks[0]]
    sx = first.mu * float(first.n)
    sy = first.ym * float(first.n)
    for b in tr_blocks[1:]:
        sx.add_(stats[b].mu, alpha=float(stats[b].n))
        sy.add_(stats[b].ym, alpha=float(stats[b].n))
    mu = sx / float(ntr)
    ym = sy / float(ntr)

    cxx = torch.zeros_like(first.cxx)
    cxy = torch.zeros_like(first.cxy)
    for b in tr_blocks:
        sb = stats[b]
        dx = sb.mu - mu
        dy = sb.ym - ym
        cxx.add_(sb.cxx)
        cxx.add_(torch.outer(dx, dx), alpha=float(sb.n))
        cxy.add_(sb.cxy)
        cxy.add_(torch.outer(dx, dy), alpha=float(sb.n))

    if standardize:
        sd = (cxx.diag() / float(max(1, ntr - 1))).clamp_min(0.0).sqrt()
        inv_sd = torch.where(sd > 1e-4, 1.0 / sd.clamp_min(1e-4), torch.zeros_like(sd))
    else:
        inv_sd = torch.ones_like(mu)
    gram = inv_sd[:, None] * cxx * inv_sd[None, :]
    rhs = inv_sd[:, None] * cxy
    return gram, rhs, mu, ym, inv_sd


def _center_val_block(
    val: _BlockMoments, mu: Tensor, ym: Tensor, inv_sd: Tensor
) -> tuple[Tensor, Tensor, float, int]:
    """Shift a block's centered moments to training means ``(mu, ym)`` and scale."""
    dx = val.mu - mu
    dy = val.ym - ym
    cxx_v = val.cxx + float(val.n) * torch.outer(dx, dx)
    cxy_v = val.cxy + float(val.n) * torch.outer(dx, dy)
    gv = inv_sd[:, None] * cxx_v * inv_sd[None, :]
    rv = inv_sd[:, None] * cxy_v
    rr = val.cyy + float(val.n) * float((dy * dy).sum().item())
    return gv, rv, rr, val.n


def run_multilabel_block_cv(
    feats: Tensor,
    targets: Tensor,
    groups: list[NDArray[np.int64]],
    valid_rows: NDArray[np.int64],
    alphas: tuple[float, ...],
    scales_t: list[Tensor | None],
    standardize: bool,
    oof: NDArray[np.float64] | NDArray[np.int64] | None,
) -> list[NDArray[np.float64]]:
    """Run 1-pass centered sufficient-statistics nested-CV multilabel ridge across blocks."""
    d = int(feats.shape[1])
    t_cols = int(targets.shape[1])
    dev = feats.device
    chunk_rows = max(1, _GRAM_CHUNK_ELEMS // max(1, d, t_cols))
    stats = _block_moments(feats, targets, groups, chunk_rows)
    n_blocks = len(groups)
    n_alphas = len(alphas)
    alphas_t = torch.as_tensor(alphas, dtype=torch.float64, device=dev)
    fold_scores_raw: list[NDArray[np.float64]] = []

    best_choices: list[tuple[int, int]]
    if len(scales_t) == 1 and n_alphas == 1:
        best_choices = [(0, 0) for _ in range(n_blocks)]
    else:
        in_scores = torch.zeros(
            (n_blocks, len(scales_t), n_alphas), dtype=torch.float64, device=dev
        )
        for a in range(n_blocks):
            for b in range(a + 1, n_blocks):
                tr_inner = [k for k in range(n_blocks) if k != a and k != b]
                gram, rhs, mu, ym, inv_sd = _moments_to_ridge_system(
                    stats, tr_inner, standardize
                )
                gva, rva, rra, nva = _center_val_block(stats[a], mu, ym, inv_sd)
                gvb, rvb, rrb, nvb = _center_val_block(stats[b], mu, ym, inv_sd)
                for pi, sc in enumerate(scales_t):
                    if sc is None:
                        gp, rp = gram, rhs
                        gva_p, rva_p = gva, rva
                        gvb_p, rvb_p = gvb, rvb
                    else:
                        gp = sc[:, None] * gram * sc[None, :]
                        rp = sc[:, None] * rhs
                        gva_p = sc[:, None] * gva * sc[None, :]
                        rva_p = sc[:, None] * rva
                        gvb_p = sc[:, None] * gvb * sc[None, :]
                        rvb_p = sc[:, None] * rvb
                    evals, evecs = torch.linalg.eigh(gp)
                    evals = evals.clamp_min(0.0)
                    proj = evecs.T @ rp
                    ppt = proj @ proj.T
                    in_scores[a, pi].add_(
                        spectral_mse_path(
                            evecs.T @ gvb_p @ evecs,
                            evecs.T @ rvb_p,
                            rrb,
                            evals,
                            proj,
                            alphas_t,
                            float(nvb * t_cols),
                            ppt=ppt,
                        )
                    )
                    in_scores[b, pi].add_(
                        spectral_mse_path(
                            evecs.T @ gva_p @ evecs,
                            evecs.T @ rva_p,
                            rra,
                            evals,
                            proj,
                            alphas_t,
                            float(nva * t_cols),
                            ppt=ppt,
                        )
                    )
        in_scores_np = in_scores.cpu().numpy()
        best_choices = []
        for f in range(n_blocks):
            flat_best = int(np.argmax(in_scores_np[f]))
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

        te_np = groups[f]
        te_t = torch.as_tensor(te_np, dtype=torch.long, device=dev)
        n_te = int(te_t.shape[0])
        pred = torch.empty((n_te, t_cols), dtype=torch.float64, device=dev)
        for s in range(0, n_te, chunk_rows):
            e = min(s + chunk_rows, n_te)
            xb = feats[te_t[s:e]].double()
            xb.sub_(mu_o)
            torch.mm(xb, w_raw, out=pred[s:e])
            pred[s:e].add_(ym_o)
        fold_scores_raw.append(per_label_average_precision(targets[te_t], pred))
        if oof is not None:
            oof[valid_rows[te_np]] = pred.cpu().numpy()
    return fold_scores_raw


__all__ = (
    'aggregate_multilabel_fold_aps',
    'run_multilabel_block_cv',
    'spectral_mse_path',
)
