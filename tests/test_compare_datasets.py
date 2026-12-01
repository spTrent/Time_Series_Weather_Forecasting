from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.train as training
from src.classical import CLASSICAL_MODELS
from src.compare_datasets import (
    DATASET_VARIANTS,
    LABEL_COLUMNS,
    compare_datasets,
    export_datasets,
    longest_complete_segment,
    run_classical_comparison,
)
from src.training_data import PERSISTENCE_COLUMN
from tests.conftest import make_history
from tests.test_training import FakeRegressor


def test_stationarity_segment_keeps_hourly_order_without_bridging_gaps() -> (
    None
):
    dates = pd.date_range('2025-01-01', periods=7, freq='h')
    temperatures = pd.Series([1, 2, np.nan, 3, 4, 5, np.nan], index=dates)
    pd.testing.assert_series_equal(
        longest_complete_segment(temperatures),
        temperatures.iloc[3:6],
        check_freq=False,
    )


def test_four_datasets_and_combined_report_share_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = make_history(hours=24 * 400, end=datetime(2025, 2, 14, 23))
    history['temperature_2m'] = np.random.default_rng(42).normal(
        size=len(history)
    )
    gap = history.index[-240]
    gap_time = history.loc[gap, 'ds']
    history.loc[gap, 'temperature_2m'] = np.nan
    input_path = tmp_path / 'input.csv'
    history.to_csv(input_path, index=False)
    config = training.load_config(training.DEFAULT_CONFIG).model_copy(
        update={
            'observations_csv': input_path,
            'train_end': datetime(2025, 1, 23, 23),
            'validation_end': datetime(2025, 2, 3, 23),
            'stationarity_max_hours': 500,
            'dataset_output_dir': tmp_path / 'datasets',
            'output_dir': tmp_path / 'results',
            'models': {
                name: training.ModelConfig(trials=1)
                for name in training.MODEL_TYPES
            },
        }
    )
    for name in training.MODEL_TYPES:
        monkeypatch.setitem(training.MODEL_TYPES, name, FakeRegressor)

    directory = export_datasets(config, 'db')
    diagnostics = pd.read_csv(directory / 'stationarity.csv')
    assert set(diagnostics['dataset']) == set(DATASET_VARIANTS)
    assert (diagnostics['status'] == 'ok').all()
    assert diagnostics[['adf_p', 'kpss_p']].notna().all().all()

    datasets = {
        name: pd.read_parquet(directory / f'{name}.parquet').set_index(
            'ds', drop=False
        )
        for name in DATASET_VARIANTS
    }
    reference = datasets['original_ffill']
    for table in datasets.values():
        pd.testing.assert_frame_equal(
            reference[LABEL_COLUMNS], table[LABEL_COLUMNS]
        )

    assert pd.isna(datasets['original_no_fill'].loc[gap_time, 'current_temp'])
    assert pd.isna(
        datasets['differenced_no_fill'].loc[gap_time, 'current_temp']
    )
    assert reference.loc[gap_time, 'current_temp'] == pytest.approx(
        history.loc[gap - 1, 'temperature_2m']
    )
    transformed = datasets['differenced_ffill'].loc[gap_time, 'current_temp']
    expected = history['temperature_2m'].ffill().diff(24).diff().loc[gap]
    assert transformed == pytest.approx(expected)

    preserved, feature_columns = training.make_model_frame(
        datasets['differenced_no_fill'].reset_index(drop=True),
        config.train_end,
        keep_missing=True,
    )
    assert preserved['current_temp'].isna().any()
    assert PERSISTENCE_COLUMN not in feature_columns

    report = pd.read_csv(compare_datasets(config, directory))
    standalone_path = run_classical_comparison(config, directory)
    standalone = pd.read_csv(standalone_path)
    pd.testing.assert_frame_equal(
        standalone,
        report.loc[report['model'].isin(CLASSICAL_MODELS)].reset_index(
            drop=True
        ),
    )
    assert (standalone_path.parent / 'predictions_train.csv').is_file()
    assert (standalone_path.parent / 'predictions_test.csv').is_file()
    expected_models = {
        *training.MODEL_TYPES,
        *CLASSICAL_MODELS,
        'persistence',
        'climatology',
    }
    assert set(report['model']) == expected_models
    assert set(report['dataset']) == set(DATASET_VARIANTS)
    assert set(report['horizon_days']) == set(range(1, 8))
    assert set(report['split']) == {'train', 'test'}
    assert (
        report.groupby(['model', 'city', 'horizon_days', 'split'])['rows']
        .nunique()
        .eq(1)
        .all()
    )
    classical = report['model'].isin(CLASSICAL_MODELS)
    original = report['dataset'].str.startswith('original')
    assert (
        report.loc[classical & original, ['mae', 'rmse', 'rows']]
        .isna()
        .all()
        .all()
    )
    assert (
        report.loc[classical & ~original, ['mae', 'rmse', 'rows']]
        .notna()
        .all()
        .all()
    )
    paired = report.loc[~original]
    assert (
        paired.groupby(['dataset', 'city', 'horizon_days', 'split'])['rows']
        .nunique()
        .eq(1)
        .all()
    )
