from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.residual_diagnostics import diagnose_best_model, select_best_model
from src.train import DEFAULT_CONFIG, load_config


def test_best_model_uses_forecast_weighted_mae_on_test() -> None:
    scores = pd.DataFrame(
        [
            ('test', 'all', 'tree', 100, 1.0),
            ('test', 'all', 'tree', 1, 10.0),
            ('test', 'all', 'xgb', 101, 2.0),
            ('train', 'all', 'xgb', 10000, 0.0),
            ('test', 'all', 'persistence', 101, 0.0),
        ],
        columns=['split', 'city', 'model', 'rows', 'mae'],
    ).assign(dataset='original_ffill')

    dataset, model, mae = select_best_model(scores)

    assert (dataset, model) == ('original_ffill', 'tree')
    assert mae == pytest.approx(110 / 101)


def test_residual_diagnostics_uses_contiguous_hours_and_one_horizon(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    metrics_path = tmp_path / 'comparison_metrics.csv'
    pd.DataFrame(
        [('test', 'all', 'original_ffill', 'xgb', 70, 1.0)],
        columns=['split', 'city', 'dataset', 'model', 'rows', 'mae'],
    ).to_csv(metrics_path, index=False)
    run = tmp_path / 'original_ffill' / 'run'
    run.mkdir(parents=True)
    timestamps = pd.date_range('2025-01-01', periods=71, freq='h').delete(50)
    one_day = pd.DataFrame(
        {
            'city': 'Москва',
            'target_ds': timestamps,
            'horizon_days': 1,
            'actual': np.random.default_rng(42).normal(size=len(timestamps)),
            'xgb': 0.0,
        }
    )
    two_days = one_day.assign(horizon_days=2, actual=100.0)
    pd.concat([one_day, two_days]).to_csv(
        run / 'predictions_test.csv', index=False
    )
    config = load_config(DEFAULT_CONFIG).model_copy(
        update={'stationarity_min_hours': 24, 'residual_max_lags': 4}
    )

    figure = diagnose_best_model(metrics_path, config)
    try:
        assert (
            'непрерывный отрезок 50 ч из 70 остатков'
            in capsys.readouterr().out
        )
        assert [axis.get_title() for axis in figure.axes] == [
            'Москва | ACF',
            'PACF',
            'Распределение | n = 70',
            'Q-Q | n = 70',
        ]
        histogram_axis = figure.axes[2]
        assert sum(bar.get_height() for bar in histogram_axis.patches) == 70
        assert list(histogram_axis.lines[0].get_xdata()) == [0, 0]
    finally:
        plt.close(figure)
