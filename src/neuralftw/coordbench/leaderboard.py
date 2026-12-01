# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Aggregate CoordBench result CSVs into per-family rank and metric leaderboards."""

import os

import numpy as np
import pandas as pd

from .._types import Path
from .taxonomy import FAMILIES, R2_FLOOR, family_of

_REQUIRED_SCORE_COLS: frozenset[str] = frozenset(
    {'model_name', 'dataset', 'metric_name', 'metric_value'}
)

VALID_CLS_METRICS: tuple[str, ...] = (
    'accuracy',
    'balanced_accuracy',
    'macro_f1',
    'cohen_kappa',
)

VALID_REG_METRICS: tuple[str, ...] = ('r2', 'spearman_r', 'pearson_r', 'nmae')

MODEL_DISPLAY_NAMES: dict[str, str] = {
    'aef': 'AlphaEarth',
    'climplicit': 'Climplicit',
    'csp-fmow': 'CSP (fMoW)',
    'csp-inat': 'CSP (iNat)',
    'gair': 'GAIR',
    'galileo-tiny': 'Galileo (Tiny)',
    'galileo-tiny-dec': 'Galileo (Tiny+Dec)',
    'gbm': 'GBM (RotCoord)',
    'geoclip': 'GeoCLIP',
    'geoclosp': 'GeoCLOSP',
    'gtloc': 'GT-Loc',
    'hydroloc': 'HydroLoc',
    'idw': 'IDW',
    'kriging': 'Kriging',
    'le-sinr': 'LE-SINR',
    'matern': 'Nyström Matérn',
    'mind': 'MIND',
    'mind-3072': 'MIND-Full',
    'mind-head': 'MIND-Head',
    'nerf': 'NeRF',
    'nerf-earth': 'NeRF-Earth (n10)',
    'nerf-earth-hashgrid-depth4': 'NeRF-Earth (HashGrid D4)',
    'nerf-earth-smooth-global': 'NeRF-Earth (Smooth Global)',
    'osmgraphclip': 'OSMGraphCLIP (MS-L40)',
    'osmgraphclip-a-l10': 'OSMGraphCLIP (A-L10)',
    'osmgraphclip-a-l40': 'OSMGraphCLIP (A-L40)',
    'osmgraphclip-ms-l10': 'OSMGraphCLIP (MS-L10)',
    'rff3072': 'RFF-3072',
    'rfsi': 'RFSI',
    'satclip': 'SatCLIP (ViT-16 L40)',
    'satclip-resnet18-l10': 'SatCLIP (ResNet-18 L10)',
    'satclip-resnet18-l40': 'SatCLIP (ResNet-18 L40)',
    'satclip-resnet50-l10': 'SatCLIP (ResNet-50 L10)',
    'satclip-resnet50-l40': 'SatCLIP (ResNet-50 L40)',
    'satclip-vit16-l10': 'SatCLIP (ViT-16 L10)',
    'sh40': 'SH-40',
    'sincos': 'SinCos',
    'sinr': 'SINR',
    'sled': 'SLED',
    'sled-s2': 'SLED-S2',
    'spherical-harmonics': 'SH-3',
    'taxabind': 'TaxaBind',
    'terramind-base': 'TerraMind (Base)',
    'terranova': 'TerraNova',
    'terranova-st': 'TerraNova-ST',
    'tessera': 'TESSERA',
    'tte': 'TTE',
    'xyz': 'XYZ',
}

METHOD_DISPLAY_OVERRIDES: dict[tuple[str, str], str] = {
    ('mind-3072', 'chunked'): 'MIND+CP',
    ('hydroloc', 'chunked'): 'HydroLoc+CP',
    ('rff3072', 'chunked'): 'RFF-3072+CP',
}


def format_model_name(model_name: str, method: str | None = None) -> str:
    """Return the canonical paper display name for a model preset and probe method.

    Unrecognized custom preset names are returned unchanged.

    Args:
        model_name: Preset slug (e.g. ``'mind-3072'``, ``'geoclip'``).
        method: Optional probe method label (e.g. ``'linear'``, ``'chunked'``).

    Returns:
        Human-readable model display name (e.g. ``'MIND-Full'`` or ``'MIND+CP'``).
    """
    if method is not None:
        override = METHOD_DISPLAY_OVERRIDES.get((model_name, method))
        if override is not None:
            return override
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def bench_scores(
    df: pd.DataFrame, *, cls_metric: str = 'accuracy', reg_metric: str = 'r2'
) -> pd.DataFrame:
    """Collapse per-task results to one score per ``(model_name, dataset)``.

    Floors regression :math:`R^2` metrics (``metric_name == 'r2'``) at
    :data:`~neuralftw.coordbench.taxonomy.R2_FLOOR` when ``reg_metric == 'r2'``
    before averaging across tasks within each dataset.

    Args:
        df: Result table with columns ``model_name``, ``dataset``, ``metric_name``,
            and ``metric_value``.
        cls_metric: Classification metric column to aggregate for classification
            rows (one of :data:`VALID_CLS_METRICS`; defaults to ``'accuracy'``).
        reg_metric: Regression metric column to aggregate for regression rows
            (one of :data:`VALID_REG_METRICS`; defaults to ``'r2'``).

    Returns:
        Aggregated DataFrame with columns ``model_name``, ``dataset``, ``score``, and
        ``family`` (plus ``lower_is_better`` when ``reg_metric == 'nmae'``).

    Raises:
        ValueError: If *cls_metric* or *reg_metric* is invalid or required columns
            are missing.
    """
    if cls_metric not in VALID_CLS_METRICS:
        raise ValueError(
            f'Invalid cls_metric {cls_metric!r}; expected one of {VALID_CLS_METRICS}.'
        )
    if reg_metric not in VALID_REG_METRICS:
        raise ValueError(
            f'Invalid reg_metric {reg_metric!r}; expected one of {VALID_REG_METRICS}.'
        )
    missing = sorted(_REQUIRED_SCORE_COLS - set(df.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}.')
    copied = df.copy()
    if cls_metric != 'accuracy':
        is_cls = copied['metric_name'] == 'accuracy'
        if is_cls.any():
            if cls_metric not in copied.columns:
                raise ValueError(
                    f'Missing classification metric column {cls_metric!r}.'
                )
            alt_vals = pd.to_numeric(copied.loc[is_cls, cls_metric], errors='coerce')
            copied.loc[is_cls, 'metric_value'] = alt_vals.where(
                alt_vals.notna(), copied.loc[is_cls, 'metric_value']
            )
    is_r2 = copied['metric_name'] == 'r2'
    if reg_metric == 'r2':
        copied.loc[is_r2, 'metric_value'] = copied.loc[is_r2, 'metric_value'].clip(
            lower=R2_FLOOR
        )
    elif is_r2.any():
        if reg_metric not in copied.columns:
            raise ValueError(f'Missing regression metric column {reg_metric!r}.')
        alt_reg = pd.to_numeric(copied.loc[is_r2, reg_metric], errors='coerce')
        copied.loc[is_r2, 'metric_value'] = alt_reg.where(
            alt_reg.notna(), copied.loc[is_r2, 'metric_value']
        )
    copied = copied[np.isfinite(pd.to_numeric(copied['metric_value'], errors='coerce'))]
    scores = copied.groupby(['model_name', 'dataset'], as_index=False).agg(
        score=('metric_value', 'mean')
    )
    scores['family'] = scores['dataset'].map(family_of)
    if reg_metric == 'nmae':
        reg_datasets = set(
            copied.loc[copied['metric_name'] == 'r2', 'dataset'].unique()
        )
        scores['lower_is_better'] = scores['dataset'].isin(reg_datasets)
    return scores


def leaderboard(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-family and macro mean-rank and mean-metric leaderboard tables.

    Ranks models within each dataset (1 = best; ties receive their average rank) and
    sorts rows by ascending macro mean rank.

    Args:
        scores: DataFrame returned by :func:`bench_scores`.

    Returns:
        Tuple ``(ranks, metrics)`` of DataFrames indexed by ``model_name`` with
        columns for each family in ``('socio', 'env', 'land')`` plus ``'macro'``.

    Raises:
        ValueError: If *scores* is empty.
    """
    if scores.empty:
        raise ValueError('No benchmark scores to aggregate.')
    ranked = scores.copy()
    if 'lower_is_better' in ranked.columns:
        rank_val = ranked['score'].where(~ranked['lower_is_better'], -ranked['score'])
    else:
        rank_val = ranked['score']
    ranked['rank'] = rank_val.groupby(ranked['dataset']).rank(
        ascending=False, method='average'
    )
    models = sorted(ranked['model_name'].unique())

    def _pivot(col: str) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for fam in FAMILIES:
            sub = ranked[ranked['family'] == fam]
            out[f'{fam} (n={sub["dataset"].nunique()})'] = (
                sub.groupby('model_name')[col].mean().reindex(models)
            )
        out['macro'] = ranked.groupby('model_name')[col].mean().reindex(models)
        return pd.DataFrame(out)

    ranks = _pivot('rank')
    metrics = _pivot('score')
    order = ranks['macro'].sort_values(kind='mergesort').index
    return ranks.reindex(order), metrics.reindex(order)


def summarize_results(
    csv_path: Path,
    *,
    method: str = 'linear',
    split: str | None = None,
    display_names: bool = True,
    cls_metric: str = 'accuracy',
    reg_metric: str = 'r2',
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a CoordBench results CSV and build rank and metric leaderboards.

    Args:
        csv_path: Path to a CoordBench results CSV file.
        method: Probe method selector (exact match if present, otherwise prefix match
            such as ``'knn'`` matching ``'knn5'``).
        split: Optional split view (e.g. ``'random'`` or ``'spatial'``). When set,
            rows with ``split == 'official'`` are also included.
        display_names: Whether to map preset slugs to canonical paper display names
            (e.g. ``'mind-3072'`` -> ``'MIND-Full'`` or ``'MIND+CP'``).
        cls_metric: Classification metric column to aggregate for classification
            rows (one of :data:`VALID_CLS_METRICS`; defaults to ``'accuracy'``).
        reg_metric: Regression metric column to aggregate for regression rows
            (one of :data:`VALID_REG_METRICS`; defaults to ``'r2'``).

    Returns:
        Tuple ``(ranks, metrics)`` DataFrames from :func:`leaderboard`.

    Raises:
        ValueError: If required columns are missing or no rows match *method* / *split*.
    """
    filepath = os.fspath(csv_path)
    df = pd.read_csv(filepath)
    if 'method' not in df.columns:
        raise ValueError(f"Missing required column 'method' in {filepath!r}.")
    method_col = df['method'].astype(str)
    exact = method_col == method
    mask = exact if exact.any() else method_col.str.startswith(method)
    filtered = df[mask]
    if filtered.empty:
        raise ValueError(f'No rows for method={method!r} in {filepath!r}.')

    if split is not None:
        if 'split' not in filtered.columns:
            raise ValueError(f"Missing required column 'split' in {filepath!r}.")
        filtered = filtered[filtered['split'].isin([split, 'official'])]
        if filtered.empty:
            raise ValueError(
                f'No rows for method={method!r}, split={split!r} in {filepath!r}.'
            )

    if display_names and 'model_name' in filtered.columns:
        filtered = filtered.copy()
        filtered['model_name'] = [
            format_model_name(str(name), str(m))
            for name, m in zip(filtered['model_name'], filtered['method'], strict=True)
        ]

    return leaderboard(
        bench_scores(filtered, cls_metric=cls_metric, reg_metric=reg_metric)
    )


__all__ = (
    'METHOD_DISPLAY_OVERRIDES',
    'MODEL_DISPLAY_NAMES',
    'VALID_CLS_METRICS',
    'VALID_REG_METRICS',
    'bench_scores',
    'format_model_name',
    'leaderboard',
    'summarize_results',
)
