# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from neuralftw.cli import main


class TestCLIBasicsAndModels:
    def test_version_and_no_subcommand(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as exc_info:
            main(['--version'])
        assert exc_info.value.code == 0
        assert 'neuralftw 0.3.0' in capsys.readouterr().out

        rc = main([])
        assert rc == 0
        assert 'usage: neuralftw' in capsys.readouterr().out

    def test_models_subcommand(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(['models']) == 0
        out = capsys.readouterr().out
        assert 'mind' in out
        assert 'satclip' in out
        assert 'tessera' in out

        assert main(['models', 'mind']) == 0
        parsed = yaml.safe_load(capsys.readouterr().out)
        assert parsed['name'] == 'mind'
        assert parsed['target'] == 'neuralftw.models.mind.MINDLocationEncoder'
        assert parsed['kwargs']['dim'] == 64

        assert main(['models', 'not-a-model']) == 2
        assert 'error:' in capsys.readouterr().err

    def test_datasets_subcommand(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(['datasets']) == 0
        out_all = capsys.readouterr().out
        assert '14 all families (63 benchmarks)' in out_all
        assert 'worldclim' in out_all
        assert 'better_together' in out_all

        assert main(['datasets', '--official']) == 0
        out_off = capsys.readouterr().out
        assert '10 official families' in out_off
        assert 'better_together' not in out_off


class TestCLICoordAndDryRun:
    def test_dry_run_imports_no_heavy_dependencies_in_subprocess(self) -> None:
        code = (
            'import sys; '
            'from neuralftw.cli import main; '
            "rc1 = main(['models']); "
            "rc_ds = main(['datasets']); "
            "rc2 = main(['coord', '--model', 'mind', '--datasets', 'worldclim', "
            "'--cell-deg', '2', '10', '--dry-run']); "
            'assert rc1 == 0 and rc_ds == 0 and rc2 == 0; '
            "heavy = [m for m in ('torch', 'numpy', 'pandas') if m in sys.modules]; "
            'assert not heavy, f"Unexpected heavy imports: {heavy}"'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr

    def test_coord_dry_run_flags_and_yaml_merge(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cfg_file = tmp_path / 'base.yaml'
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    'schema_version': 1,
                    'model': {
                        'name': 'custom',
                        'target': 'neuralftw.models.encoders.XYZLocationEncoder',
                        'kwargs': {'batch_size': 128},
                    },
                    'datasets': ['air_temp'],
                }
            ),
            encoding='utf-8',
        )

        # Config without --model keeps custom target/kwargs
        rc = main(['coord', '--config', str(cfg_file), '--dry-run'])
        assert rc == 0
        out_base = yaml.safe_load(capsys.readouterr().out)
        assert (
            out_base['model']['target']
            == 'neuralftw.models.encoders.XYZLocationEncoder'
        )

        # CLI overrides replace model root and set all evaluation/runtime/output flags
        rc = main(
            [
                'coord',
                '--config',
                str(cfg_file),
                '--model',
                'sincos',
                '--datasets',
                'worldclim',
                'air_temp',
                '--methods',
                'linear',
                'chunked',
                '--split',
                'both',
                '--folds',
                '3',
                '--cell-deg',
                '2',
                '10',
                '--knn-k',
                '7',
                '--knn-device',
                'cpu',
                '--device',
                'cpu',
                '--seed',
                '42',
                '--output',
                str(tmp_path / 'out.csv'),
                '--resume',
                '--no-respect-official-splits',
                '--cities-path',
                '/tmp/cities15000.txt',
                '--dry-run',
            ]
        )
        assert rc == 0
        merged = yaml.safe_load(capsys.readouterr().out)
        assert merged['model'] == {'name': 'sincos', 'target': None, 'kwargs': {}}
        assert merged['datasets'] == ['worldclim', 'air_temp']
        assert merged['evaluation']['methods'] == ['linear', 'chunked']
        assert merged['evaluation']['split'] == 'both'
        assert merged['evaluation']['folds'] == 3
        assert merged['evaluation']['cell_deg'] == [2.0, 10.0]
        assert merged['evaluation']['knn_k'] == 7
        assert merged['evaluation']['respect_official_splits'] is False
        assert merged['evaluation']['cities_path'] == '/tmp/cities15000.txt'
        assert merged['runtime'] == {'device': 'cpu', 'seed': 42}
        assert merged['output']['resume'] is True

        # Single --cell-deg collapses to scalar float, and spatial baseline validates
        rc = main(
            [
                'coord',
                '--model',
                'kriging',
                '--methods',
                'kriging',
                '--cell-deg',
                '5.0',
                '--dry-run',
            ]
        )
        assert rc == 0
        scalar = yaml.safe_load(capsys.readouterr().out)
        assert scalar['evaluation']['cell_deg'] == 5.0

        # Custom --target and repeatable --model-kwarg (with and without --model)
        rc = main(
            [
                'coord',
                '--target',
                'neuralftw.models.encoders.NeRFLocationEncoder',
                '--model-kwarg',
                'num_frequencies=8',
                '--model-kwarg',
                'include_xyz=true',
                '--dataset',
                'air_temp',
                '--dry-run',
            ]
        )
        assert rc == 0
        custom_cfg = yaml.safe_load(capsys.readouterr().out)
        assert custom_cfg['model'] == {
            'name': 'NeRFLocationEncoder',
            'target': 'neuralftw.models.encoders.NeRFLocationEncoder',
            'kwargs': {'num_frequencies': 8, 'include_xyz': True},
        }

        rc = main(
            [
                'coord',
                '--model',
                'my-nerf',
                '--target',
                'neuralftw.models.encoders.NeRFLocationEncoder',
                '--dataset',
                'air_temp',
                '--dry-run',
            ]
        )
        assert rc == 0
        named_custom = yaml.safe_load(capsys.readouterr().out)
        assert named_custom['model']['name'] == 'my-nerf'
        assert (
            named_custom['model']['target']
            == 'neuralftw.models.encoders.NeRFLocationEncoder'
        )

    def test_coord_end_to_end_and_leaderboard(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Create synthetic local air_temp parquet under tmp_path
        rng = np.random.default_rng(0)
        n = 50
        lat = rng.uniform(-40.0, 40.0, size=n)
        lon = rng.uniform(-100.0, 100.0, size=n)
        df = pd.DataFrame(
            {'lat': lat, 'lon': lon, 'meanT': np.sin(np.deg2rad(lat)) * 20.0}
        )
        data_dir = tmp_path / 'air_temp'
        data_dir.mkdir()
        df.to_parquet(data_dir / 'data.parquet', index=False)

        out_csv = tmp_path / 'results.csv'
        rc = main(
            [
                'coord',
                '--model',
                'sincos',
                '--datasets',
                'air_temp',
                '--methods',
                'linear',
                '--split',
                'random',
                '--folds',
                '3',
                '--root',
                str(tmp_path),
                '--output',
                str(out_csv),
            ]
        )
        assert rc == 0
        assert 'Wrote 1 result row(s)' in capsys.readouterr().out
        assert out_csv.exists()

        # Run leaderboard subcommand on the produced CSV (with --cls-metric and --reg-metric)
        rc_lb = main(
            [
                'leaderboard',
                str(out_csv),
                '--method',
                'linear',
                '--split',
                'random',
                '--cls-metric',
                'balanced_accuracy',
                '--reg-metric',
                'spearman_r',
            ]
        )
        assert rc_lb == 0
        lb_out = capsys.readouterr().out
        assert 'Mean Rank' in lb_out
        assert 'Mean Score' in lb_out
        assert 'SinCos' in lb_out

    def test_cli_errors_and_rejected_legacy_overrides(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Legacy Hydra-style overrides rejected with exit code 2
        assert main(['coord', '--model', 'sincos', 'evaluation.folds=3']) == 2
        assert 'Legacy key=value override' in capsys.readouterr().err

        assert main(['coord', '--model', 'sincos', '+model.name=xyz']) == 2
        assert 'Legacy key=value override' in capsys.readouterr().err

        # Unrecognized non-override flag triggers argparse SystemExit(2)
        with pytest.raises(SystemExit) as exc_info:
            main(['coord', '--not-a-real-flag'])
        assert exc_info.value.code == 2

        # Missing config file
        assert (
            main(['coord', '--config', str(tmp_path / 'nope.yaml'), '--dry-run']) == 2
        )
        assert 'error: Config file not found' in capsys.readouterr().err

        # Missing model section
        assert main(['coord', '--dry-run']) == 2
        assert 'error:' in capsys.readouterr().err

        # Unknown model preset
        assert main(['coord', '--model', 'unknown-model', '--dry-run']) == 2
        assert 'error: Unknown model preset' in capsys.readouterr().err

        # Invalid --model-kwarg syntax / key / YAML
        assert (
            main(['coord', '--model', 'xyz', '--model-kwarg', 'noequals', '--dry-run'])
            == 2
        )
        assert 'KEY=VALUE' in capsys.readouterr().err
        assert (
            main(['coord', '--model', 'xyz', '--model-kwarg', '1bad=2', '--dry-run'])
            == 2
        )
        assert 'Python identifier' in capsys.readouterr().err
        assert (
            main(['coord', '--model', 'xyz', '--model-kwarg', 'k=[1, 2', '--dry-run'])
            == 2
        )
        assert 'Invalid YAML value' in capsys.readouterr().err

        # Leaderboard errors
        assert main(['leaderboard', str(tmp_path / 'missing.csv')]) == 2
        assert 'error:' in capsys.readouterr().err


class TestCLIProfile:
    def test_profile_dry_run_imports_no_heavy_dependencies_in_subprocess(self) -> None:
        code = (
            'import sys; '
            'from neuralftw.cli import main; '
            "rc = main(['profile', '--models', 'all', '--backends', 'all', '--dry-run']); "
            'assert rc == 0; '
            "heavy = [m for m in ('torch', 'numpy', 'pandas') if m in sys.modules]; "
            'assert not heavy, f"Unexpected heavy imports: {heavy}"'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr

    def test_profile_dry_run_plan_and_errors(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = main(
            [
                'profile',
                '--models',
                'all',
                '--backends',
                'torch',
                'onnx-int8',
                '--batch-sizes',
                '1',
                '1024',
                '--grid-step-deg',
                '0.5',
                '--matmul-precision',
                'high',
                '--compile-mode',
                'reduce-overhead',
                '--num-threads',
                '4',
                '--no-isolate',
                '--dry-run',
            ]
        )
        assert rc == 0
        plan = yaml.safe_load(capsys.readouterr().out)
        assert 'satclip' in plan['models']
        assert 'aef' not in plan['models']
        assert 'tessera' not in plan['models']
        assert plan['backends'] == ['torch-eager', 'torch-compile', 'onnx-int8']
        assert plan['batch_sizes'] == [1, 1024]
        assert plan['grid_step_deg'] == 0.5
        assert plan['matmul_precision'] == 'high'
        assert plan['compile_mode'] == 'reduce-overhead'
        assert plan['num_threads'] == 4
        assert plan['isolate'] is False

        # Custom --target + --model-kwarg (with and without explicit --model)
        rc_custom = main(
            [
                'profile',
                '--model',
                'my-nerf',
                '--target',
                'neuralftw.models.encoders.NeRFLocationEncoder',
                '--model-kwarg',
                'num_frequencies=4',
                '--backends',
                'torch-eager',
                'torch-eager',
                'torch',
                '--dry-run',
            ]
        )
        assert rc_custom == 0
        custom_plan = yaml.safe_load(capsys.readouterr().out)
        assert custom_plan['models'] == ['my-nerf']
        assert custom_plan['model_kwargs'] == {'num_frequencies': 4}
        assert custom_plan['backends'] == ['torch-eager', 'torch-compile']

        rc_target_only = main(
            [
                'profile',
                '--target',
                'neuralftw.models.encoders.XYZLocationEncoder',
                '--backends',
                'torch-eager',
                '--dry-run',
            ]
        )
        assert rc_target_only == 0
        target_plan = yaml.safe_load(capsys.readouterr().out)
        assert target_plan['models'] == ['XYZLocationEncoder']

        # Duplicate explicit models deduplicated
        rc_dup = main(
            [
                'profile',
                '--models',
                'sincos',
                'sincos',
                '--backends',
                'torch',
                '--dry-run',
            ]
        )
        assert rc_dup == 0
        assert yaml.safe_load(capsys.readouterr().out)['models'] == ['sincos']

        # Error cases
        assert main(['profile', '--models', 'aef', '--dry-run']) == 2
        assert 'streaming product' in capsys.readouterr().err

        assert main(['profile', '--models', 'unknown-xyz', '--dry-run']) == 2
        assert 'Unknown model preset' in capsys.readouterr().err

        assert main(['profile', '--backends', 'tensorrt', '--dry-run']) == 2
        assert 'Unsupported backend' in capsys.readouterr().err

        assert main(['profile', '--skip-forward', '--skip-grid', '--dry-run']) == 2
        assert 'Cannot combine' in capsys.readouterr().err

        assert main(['profile', '--batch-sizes', '0', '--dry-run']) == 2
        assert '--batch-sizes' in capsys.readouterr().err

        assert main(['profile', '--grid-step-deg', '-1', '--dry-run']) == 2
        assert '--grid-step-deg' in capsys.readouterr().err

        assert main(['profile', '--grid-batch-size', '0', '--dry-run']) == 2
        assert '--grid-batch-size' in capsys.readouterr().err

        assert main(['profile', '--warmup', '-1', '--dry-run']) == 2
        assert '--warmup' in capsys.readouterr().err

        assert main(['profile', '--grid-iters', '0', '--dry-run']) == 2
        assert '--grid-iters' in capsys.readouterr().err

        assert main(['profile', '--max-batch-cap', '0', '--dry-run']) == 2
        assert '--max-batch-cap' in capsys.readouterr().err

        assert main(['profile', '--num-threads', '0', '--dry-run']) == 2
        assert '--num-threads' in capsys.readouterr().err

        assert main(['profile', '--target', 'notadottedname', '--dry-run']) == 2
        assert '--target' in capsys.readouterr().err

        assert (
            main(
                [
                    'profile',
                    '--models',
                    'a',
                    'b',
                    '--target',
                    'neuralftw.models.encoders.XYZLocationEncoder',
                    '--dry-run',
                ]
            )
            == 2
        )
        assert 'at most one' in capsys.readouterr().err

        assert (
            main(
                [
                    'profile',
                    '--models',
                    'sincos',
                    '--backends',
                    'onnx-fp32',
                    '--device',
                    'cpu',
                ]
            )
            == 2
        )
        assert 'No supported' in capsys.readouterr().err

    def test_profile_end_to_end_and_resume(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_csv = tmp_path / 'profile.csv'
        argv = [
            'profile',
            '--models',
            'sincos',
            '--backends',
            'torch-eager',
            '--device',
            'cpu',
            '--batch-sizes',
            '4',
            '16',
            '--grid-step-deg',
            '90',
            '--grid-batch-size',
            '8',
            '--warmup',
            '1',
            '--iters',
            '2',
            '--grid-warmup',
            '0',
            '--grid-iters',
            '1',
            '--no-isolate',
            '--output',
            str(out_csv),
            '--resume',
        ]
        assert main(argv) == 0
        out = capsys.readouterr().out
        assert 'sincos' in out
        assert 'Wrote 3 profile row(s)' in out
        assert out_csv.is_file()

        # Re-running with --resume writes 0 new rows
        assert main(argv) == 0
        out2 = capsys.readouterr().out
        assert 'Wrote 0 profile row(s)' in out2

        # Run without --output prints summary table only
        assert (
            main(
                [
                    'profile',
                    '--models',
                    'sincos',
                    '--backends',
                    'torch-eager',
                    '--device',
                    'cpu',
                    '--batch-sizes',
                    '4',
                    '--skip-grid',
                    '--warmup',
                    '0',
                    '--iters',
                    '1',
                    '--no-isolate',
                ]
            )
            == 0
        )
        out_stdout = capsys.readouterr().out
        assert 'sincos' in out_stdout
        assert 'Wrote ' not in out_stdout
