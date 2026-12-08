# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuralftw.coordbench.leaderboard import (
    METHOD_DISPLAY_OVERRIDES,
    MODEL_DISPLAY_NAMES,
    VALID_CLS_METRICS,
    VALID_REG_METRICS,
    bench_scores,
    format_model_name,
    leaderboard,
    summarize_results,
)
from neuralftw.models.registry import list_models


class TestLeaderboard:
    def test_bench_scores_and_leaderboard_ranks(self) -> None:
        results = pd.DataFrame(
            [
                ('alpha', 'california-housing', 'r2', -100.0),
                ('alpha', 'california-housing', 'r2', 0.6),
                ('beta', 'california-housing', 'r2', 0.2),
                ('beta', 'california-housing', 'r2', 0.4),
                ('alpha', 'worldclim-bio1', 'r2', 0.5),
                ('beta', 'worldclim-bio1', 'r2', 0.5),
                ('alpha', 'country', 'accuracy', 0.8),
                ('beta', 'country', 'accuracy', 0.6),
            ],
            columns=['model_name', 'dataset', 'metric_name', 'metric_value'],
        )
        original = results.copy(deep=True)
        scores = bench_scores(results)
        pd.testing.assert_frame_equal(results, original)

        ranks, metrics = leaderboard(scores)
        assert list(ranks.index) == ['alpha', 'beta']
        assert ranks['socio (n=1)'].tolist() == [2.0, 1.0]
        assert ranks['env (n=1)'].tolist() == [1.5, 1.5]
        assert ranks['land (n=1)'].tolist() == [1.0, 2.0]
        assert ranks['macro'].tolist() == [1.5, 1.5]
        assert metrics['socio (n=1)'].tolist() == pytest.approx([-0.2, 0.3])

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match='Missing required columns'):
            bench_scores(pd.DataFrame({'model_name': ['a']}))

        empty = pd.DataFrame(columns=['model_name', 'dataset', 'score', 'family'])
        with pytest.raises(ValueError, match='No benchmark scores'):
            leaderboard(empty)

    def test_summarize_results_filters_and_ordering(self, tmp_path: Path) -> None:
        csv_path = tmp_path / 'results.csv'
        pd.DataFrame(
            [
                ('alpha', 'california-housing', 'random', 'linear', 'r2', 0.1),
                ('beta', 'california-housing', 'random', 'linear', 'r2', 0.9),
                ('alpha', 'worldclim-bio1', 'official', 'linear', 'r2', 0.2),
                ('beta', 'worldclim-bio1', 'official', 'linear', 'r2', 0.8),
                ('alpha', 'unregistered', 'spatial', 'linear', 'r2', 0.4),
                ('nearest', 'country', 'official', 'knn5', 'accuracy', 0.9),
                ('other_knn', 'country', 'official', 'knn10', 'accuracy', 0.7),
            ],
            columns=[
                'model_name',
                'dataset',
                'split',
                'method',
                'metric_name',
                'metric_value',
            ],
        ).to_csv(csv_path, index=False)

        # Best macro rank ('beta') comes first
        ranks, metrics = summarize_results(csv_path, method='linear', split='random')
        assert list(ranks.index) == ['beta', 'alpha']
        assert ranks.loc['beta', 'macro'] == 1.0
        assert metrics.loc['beta', 'socio (n=1)'] == pytest.approx(0.9)

        # Split=None includes all splits
        ranks_all, _ = summarize_results(csv_path, method='linear')
        assert set(ranks_all.index) == {'alpha', 'beta'}

        # Prefix match ('knn' matches both knn5 and knn10) vs exact match ('knn5')
        ranks_knn, _ = summarize_results(csv_path, method='knn', split='spatial')
        assert list(ranks_knn.index) == ['nearest', 'other_knn']

        ranks_knn5, _ = summarize_results(csv_path, method='knn5', split='official')
        assert list(ranks_knn5.index) == ['nearest']

        # Missing method match
        with pytest.raises(ValueError, match="No rows for method='absent'"):
            summarize_results(csv_path, method='absent')

        # Missing split match
        no_spatial = tmp_path / 'no_spatial.csv'
        pd.DataFrame(
            [('alpha', 'country', 'random', 'linear', 'accuracy', 0.8)],
            columns=[
                'model_name',
                'dataset',
                'split',
                'method',
                'metric_name',
                'metric_value',
            ],
        ).to_csv(no_spatial, index=False)
        with pytest.raises(ValueError, match="split='spatial'"):
            summarize_results(no_spatial, method='linear', split='spatial')

        # Missing 'method' column
        no_method = tmp_path / 'no_method.csv'
        pd.DataFrame({'model_name': ['a']}).to_csv(no_method, index=False)
        with pytest.raises(ValueError, match="Missing required column 'method'"):
            summarize_results(no_method)

        # Missing 'split' column when split filter requested
        no_split = tmp_path / 'no_split.csv'
        pd.DataFrame(
            [('alpha', 'country', 'linear', 'accuracy', 0.8)],
            columns=['model_name', 'dataset', 'method', 'metric_name', 'metric_value'],
        ).to_csv(no_split, index=False)
        with pytest.raises(ValueError, match="Missing required column 'split'"):
            summarize_results(no_split, method='linear', split='random')

    def test_format_model_name_and_display_names(self, tmp_path: Path) -> None:
        # Every packaged model preset has a canonical display name
        missing = [m for m in list_models() if m not in MODEL_DISPLAY_NAMES]
        assert missing == []

        assert format_model_name('mind-3072') == 'MIND-Full'
        assert format_model_name('mind-3072', 'linear') == 'MIND-Full'
        assert format_model_name('mind-3072', 'chunked') == 'MIND+CP'
        assert format_model_name('hydroloc', 'chunked') == 'HydroLoc+CP'
        assert format_model_name('rff3072', 'chunked') == 'RFF-3072+CP'
        assert format_model_name('geoclip', 'linear') == 'GeoCLIP'
        assert format_model_name('custom-encoder') == 'custom-encoder'
        assert format_model_name('custom-encoder', 'chunked') == 'custom-encoder'
        assert ('mind-3072', 'chunked') in METHOD_DISPLAY_OVERRIDES

        csv_path = tmp_path / 'display.csv'
        pd.DataFrame(
            [
                ('mind-3072', 'country', 'random', 'linear', 'accuracy', 0.9),
                ('geoclip', 'country', 'random', 'linear', 'accuracy', 0.8),
                ('mind-3072', 'country', 'random', 'chunked', 'accuracy', 0.95),
            ],
            columns=[
                'model_name',
                'dataset',
                'split',
                'method',
                'metric_name',
                'metric_value',
            ],
        ).to_csv(csv_path, index=False)

        ranks_disp, _ = summarize_results(csv_path, method='linear', split='random')
        assert list(ranks_disp.index) == ['MIND-Full', 'GeoCLIP']

        ranks_chunked, _ = summarize_results(csv_path, method='chunked', split='random')
        assert list(ranks_chunked.index) == ['MIND+CP']

        ranks_raw, _ = summarize_results(
            csv_path, method='linear', split='random', display_names=False
        )
        assert list(ranks_raw.index) == ['mind-3072', 'geoclip']

        # Missing 'model_name' column still delegates cleanly to bench_scores error
        no_model = tmp_path / 'no_model.csv'
        pd.DataFrame(
            [('country', 'random', 'linear', 'accuracy', 0.8)],
            columns=['dataset', 'split', 'method', 'metric_name', 'metric_value'],
        ).to_csv(no_model, index=False)
        with pytest.raises(ValueError, match='Missing required columns'):
            summarize_results(no_model, method='linear', split='random')

    def test_cls_metric_selection_and_validation(self, tmp_path: Path) -> None:
        assert 'balanced_accuracy' in VALID_CLS_METRICS

        csv_path = tmp_path / 'cls_metrics.csv'
        pd.DataFrame(
            [
                (
                    'mind-3072',
                    'country',
                    'random',
                    'linear',
                    'accuracy',
                    0.9,
                    0.5,
                    0.6,
                    0.4,
                ),
                (
                    'geoclip',
                    'country',
                    'random',
                    'linear',
                    'accuracy',
                    0.8,
                    0.7,
                    0.85,
                    0.75,
                ),
                (
                    'mind-3072',
                    'worldclim-bio1',
                    'random',
                    'linear',
                    'r2',
                    0.7,
                    None,
                    None,
                    None,
                ),
                (
                    'geoclip',
                    'worldclim-bio1',
                    'random',
                    'linear',
                    'r2',
                    0.6,
                    None,
                    None,
                    None,
                ),
            ],
            columns=[
                'model_name',
                'dataset',
                'split',
                'method',
                'metric_name',
                'metric_value',
                'macro_f1',
                'balanced_accuracy',
                'cohen_kappa',
            ],
        ).to_csv(csv_path, index=False)

        # Default accuracy: MIND-Full beats GeoCLIP on country (0.9 vs 0.8)
        _, metrics_acc = summarize_results(csv_path, method='linear', split='random')
        assert metrics_acc.loc['MIND-Full', 'land (n=1)'] == pytest.approx(0.9)
        assert metrics_acc.loc['GeoCLIP', 'land (n=1)'] == pytest.approx(0.8)

        # Balanced accuracy flips country order (GeoCLIP 0.85 > MIND-Full 0.6) while keeping r2 intact
        _, metrics_bal = summarize_results(
            csv_path, method='linear', split='random', cls_metric='balanced_accuracy'
        )
        assert metrics_bal.loc['GeoCLIP', 'land (n=1)'] == pytest.approx(0.85)
        assert metrics_bal.loc['MIND-Full', 'land (n=1)'] == pytest.approx(0.6)
        assert metrics_bal.loc['MIND-Full', 'env (n=1)'] == pytest.approx(0.7)

        # Macro F1 and Cohen's kappa
        _, metrics_f1 = summarize_results(
            csv_path, method='linear', split='random', cls_metric='macro_f1'
        )
        assert metrics_f1.loc['GeoCLIP', 'land (n=1)'] == pytest.approx(0.7)

        _, metrics_kap = summarize_results(
            csv_path, method='linear', split='random', cls_metric='cohen_kappa'
        )
        assert metrics_kap.loc['GeoCLIP', 'land (n=1)'] == pytest.approx(0.75)

        # Regression-only frame ignores cls_metric without requiring extra column
        reg_only = pd.DataFrame(
            [('mind', 'worldclim-bio1', 'r2', 0.5)],
            columns=['model_name', 'dataset', 'metric_name', 'metric_value'],
        )
        reg_scores = bench_scores(reg_only, cls_metric='balanced_accuracy')
        assert reg_scores['score'].tolist() == pytest.approx([0.5])

        # Invalid cls_metric raises ValueError
        with pytest.raises(ValueError, match='Invalid cls_metric'):
            bench_scores(reg_only, cls_metric='rmse')

        # Missing classification metric column when classification rows exist
        cls_no_col = pd.DataFrame(
            [('mind', 'country', 'accuracy', 0.8)],
            columns=['model_name', 'dataset', 'metric_name', 'metric_value'],
        )
        with pytest.raises(
            ValueError, match="Missing classification metric column 'macro_f1'"
        ):
            bench_scores(cls_no_col, cls_metric='macro_f1')

    def test_reg_metric_selection_nmae_ranking_and_validation(
        self, tmp_path: Path
    ) -> None:
        assert 'spearman_r' in VALID_REG_METRICS
        assert 'nmae' in VALID_REG_METRICS

        csv_path = tmp_path / 'reg_metrics.csv'
        pd.DataFrame(
            [
                (
                    'mind-3072',
                    'worldclim-bio1',
                    'random',
                    'linear',
                    'r2',
                    0.8,
                    0.7,
                    0.75,
                    0.4,
                ),
                (
                    'geoclip',
                    'worldclim-bio1',
                    'random',
                    'linear',
                    'r2',
                    0.5,
                    0.9,
                    0.88,
                    0.2,
                ),
                (
                    'mind-3072',
                    'country',
                    'random',
                    'linear',
                    'accuracy',
                    0.9,
                    None,
                    None,
                    None,
                ),
                (
                    'geoclip',
                    'country',
                    'random',
                    'linear',
                    'accuracy',
                    0.8,
                    None,
                    None,
                    None,
                ),
            ],
            columns=[
                'model_name',
                'dataset',
                'split',
                'method',
                'metric_name',
                'metric_value',
                'spearman_r',
                'pearson_r',
                'nmae',
            ],
        ).to_csv(csv_path, index=False)

        # Spearman r & Pearson r flip worldclim-bio1 order (GeoCLIP > MIND-Full)
        _, m_sp = summarize_results(
            csv_path, method='linear', split='random', reg_metric='spearman_r'
        )
        assert m_sp.loc['GeoCLIP', 'env (n=1)'] == pytest.approx(0.9)
        assert m_sp.loc['MIND-Full', 'env (n=1)'] == pytest.approx(0.7)

        _, m_pr = summarize_results(
            csv_path, method='linear', split='random', reg_metric='pearson_r'
        )
        assert m_pr.loc['GeoCLIP', 'env (n=1)'] == pytest.approx(0.88)

        # NMAE ranks regression datasets ascending (lower is better: GeoCLIP 0.2 beats MIND-Full 0.4)
        # while classification datasets still rank descending (MIND-Full 0.9 beats GeoCLIP 0.8)
        r_nmae, m_nmae = summarize_results(
            csv_path, method='linear', split='random', reg_metric='nmae'
        )
        assert r_nmae.loc['GeoCLIP', 'env (n=1)'] == 1.0
        assert r_nmae.loc['MIND-Full', 'env (n=1)'] == 2.0
        assert r_nmae.loc['MIND-Full', 'land (n=1)'] == 1.0
        assert r_nmae.loc['GeoCLIP', 'land (n=1)'] == 2.0
        assert m_nmae.loc['GeoCLIP', 'env (n=1)'] == pytest.approx(0.2)

        # Classification-only frame ignores reg_metric without requiring extra column
        cls_only = pd.DataFrame(
            [('mind', 'country', 'accuracy', 0.8)],
            columns=['model_name', 'dataset', 'metric_name', 'metric_value'],
        )
        assert bench_scores(cls_only, reg_metric='spearman_r')[
            'score'
        ].tolist() == pytest.approx([0.8])

        # Invalid reg_metric raises ValueError
        with pytest.raises(ValueError, match='Invalid reg_metric'):
            bench_scores(cls_only, reg_metric='rmse')

        # Missing regression metric column when regression rows exist
        reg_no_col = pd.DataFrame(
            [('mind', 'worldclim-bio1', 'r2', 0.8)],
            columns=['model_name', 'dataset', 'metric_name', 'metric_value'],
        )
        with pytest.raises(
            ValueError, match="Missing regression metric column 'spearman_r'"
        ):
            bench_scores(reg_no_col, reg_metric='spearman_r')

    def test_multilabel_map_preserved_and_ranked_higher_is_better(self) -> None:
        df = pd.DataFrame(
            [
                ('mind-3072', 'sinr-iucn', 'map', 0.85, None, None),
                ('geoclip', 'sinr-iucn', 'map', 0.81, None, None),
                ('mind-3072', 'worldclim-bio1', 'r2', 0.8, None, 0.4),
                ('geoclip', 'worldclim-bio1', 'r2', 0.5, None, 0.2),
                ('mind-3072', 'country', 'accuracy', 0.9, 0.6, None),
                ('geoclip', 'country', 'accuracy', 0.8, 0.85, None),
            ],
            columns=[
                'model_name',
                'dataset',
                'metric_name',
                'metric_value',
                'balanced_accuracy',
                'nmae',
            ],
        )
        scores = bench_scores(df, cls_metric='balanced_accuracy', reg_metric='nmae')
        iucn = scores[scores['dataset'] == 'sinr-iucn'].set_index('model_name')
        assert iucn['family'].tolist() == ['env', 'env']
        assert iucn['lower_is_better'].tolist() == [False, False]
        assert iucn.loc['mind-3072', 'score'] == pytest.approx(0.85)
        assert iucn.loc['geoclip', 'score'] == pytest.approx(0.81)

        ranks, _ = leaderboard(scores)
        # On env: mind-3072 wins sinr-iucn (rank 1) and loses worldclim-bio1 nmae (rank 2) -> 1.5
        assert ranks.loc['mind-3072', 'env (n=2)'] == pytest.approx(1.5)
        assert ranks.loc['geoclip', 'env (n=2)'] == pytest.approx(1.5)

        # Unscorable NaN rows are dropped and never enter scores or corrupt rankings
        df_nan = pd.concat(
            [
                df,
                pd.DataFrame(
                    [
                        ('mind-3072', 'sinr-snt', 'map', float('nan'), None, None),
                        ('geoclip', 'sinr-snt', 'map', float('nan'), None, None),
                    ],
                    columns=df.columns,
                ),
            ],
            ignore_index=True,
        )
        scores_nan = bench_scores(
            df_nan, cls_metric='balanced_accuracy', reg_metric='nmae'
        )
        assert 'sinr-snt' not in set(scores_nan['dataset'])
        ranks_nan, metrics_nan = leaderboard(scores_nan)
        assert ranks_nan.loc['mind-3072', 'env (n=2)'] == pytest.approx(1.5)
        assert np.isfinite(metrics_nan['macro']).all()

    def test_missing_alt_metrics_omitted_not_mixed(self) -> None:
        df = pd.DataFrame(
            [
                ('mind-3072', 'dm-glance', 'accuracy', 0.55, 0.45, None, None),
                ('aef', 'dm-glance', 'accuracy', 0.70, None, None, None),
                ('mind-3072', 'worldclim-bio1', 'r2', 0.80, None, 0.85, 0.25),
                ('aef', 'worldclim-bio1', 'r2', 0.65, None, None, None),
            ],
            columns=[
                'model_name',
                'dataset',
                'metric_name',
                'metric_value',
                'balanced_accuracy',
                'spearman_r',
                'nmae',
            ],
        )

        # Balanced accuracy omits aef's classification row instead of falling back to raw accuracy
        bal_scores = bench_scores(df, cls_metric='balanced_accuracy', reg_metric='r2')
        assert not (
            (bal_scores['model_name'] == 'aef') & (bal_scores['dataset'] == 'dm-glance')
        ).any()
        bal_ranks, bal_metrics = leaderboard(bal_scores)
        assert np.isnan(bal_metrics.loc['aef', 'land (n=1)'])
        assert bal_metrics.loc['aef', 'env (n=1)'] == pytest.approx(0.65)
        assert bal_metrics.loc['mind-3072', 'land (n=1)'] == pytest.approx(0.45)
        assert bal_ranks.loc['mind-3072', 'land (n=1)'] == 1.0

        # Accuracy includes both models on classification
        acc_scores = bench_scores(df, cls_metric='accuracy', reg_metric='r2')
        _, acc_metrics = leaderboard(acc_scores)
        assert acc_metrics.loc['aef', 'land (n=1)'] == pytest.approx(0.70)

        # Alternate regression metrics omit aef's regression row instead of mixing r2 into nmae/spearman
        nmae_scores = bench_scores(df, cls_metric='accuracy', reg_metric='nmae')
        assert not (
            (nmae_scores['model_name'] == 'aef')
            & (nmae_scores['dataset'] == 'worldclim-bio1')
        ).any()
        _, nmae_metrics = leaderboard(nmae_scores)
        assert np.isnan(nmae_metrics.loc['aef', 'env (n=1)'])
        assert nmae_metrics.loc['mind-3072', 'env (n=1)'] == pytest.approx(0.25)

        sp_scores = bench_scores(df, cls_metric='accuracy', reg_metric='spearman_r')
        assert not (
            (sp_scores['model_name'] == 'aef')
            & (sp_scores['dataset'] == 'worldclim-bio1')
        ).any()
