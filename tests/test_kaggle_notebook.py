import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.classical import CLASSICAL_MODELS, invert_differencing
from src.features import HOURS_PER_DAY
from tests.test_ts_notebook import display_frame, run_notebook_cells

NOTEBOOK_NAME = 'ts_for_kaggle.ipynb'


@pytest.fixture
def kaggle_config(tmp_path: Path) -> dict[str, Any]:
    return run_notebook_cells(
        tmp_path, 'experiment-config', notebook_name=NOTEBOOK_NAME
    )['config']


@pytest.mark.parametrize('mode', ['best', 'all'])
def test_classical_fitting_preserves_common_forecast_keys(
    tmp_path: Path, kaggle_config: dict[str, Any], mode: str
) -> None:
    city = 'Москва'
    index = pd.date_range('2024-01-01', periods=30 * 24, freq='h', name='ds')
    level = pd.Series(10.0, index=index)
    differences = level.diff(24).diff()
    differences.loc['2024-01-17 12:00'] = np.nan
    frame = pd.DataFrame(
        {
            'city': city,
            'ds': index,
            'target_plus_1d': level.shift(-24).to_numpy(),
            'target_plus_2d': level.shift(-48).to_numpy(),
        }
    )
    split_periods = {
        'train': (index[0], pd.Timestamp('2024-01-11')),
        'val': (pd.Timestamp('2024-01-11'), pd.Timestamp('2024-01-21')),
        'test': (pd.Timestamp('2024-01-21'), pd.Timestamp('2024-01-31')),
    }
    kaggle_config['mode'] = mode
    kaggle_config['classical']['origin_stride_hours'] = 48
    calls: list[str] = []

    def fake_fit(
        name: str,
        history: np.ndarray,
        steps: int,
        season: int,
        settings: dict[str, Any],
    ) -> tuple[np.ndarray, None, dict[int, np.ndarray], int]:
        assert np.isfinite(history).all()
        calls.append(name)
        return np.zeros(steps), None, {}, 0

    scope = run_notebook_cells(
        tmp_path,
        'split-labels',
        'comparison-origins',
        'train-classical',
        'classical-results',
        notebook_name=NOTEBOOK_NAME,
        config=kaggle_config,
        season=24,
        horizon_days=[1, 2],
        targets=['target_plus_1d', 'target_plus_2d'],
        split_periods=split_periods,
        cities=[city],
        datasets={'differenced_no_fill': frame},
        temperature_signals={
            'differenced_no_fill': {city: differences},
            'differenced_ffill': {city: level.diff(24).diff()},
            'original_no_fill': {city: level},
            'original_ffill': {city: level},
        },
        save_models=False,
        CLASSICAL_MODELS=CLASSICAL_MODELS,
        fit_classical=fake_fit,
        invert_differencing=invert_differencing,
        display=display_frame,
    )
    shared = scope['shared_keys']
    assert set(shared['split']) == {'train', 'val', 'test'}
    assert shared['target_ds'].equals(
        shared['ds'] + pd.to_timedelta(shared['horizon_days'], unit='D')
    )
    columns = ['split', 'city', 'ds', 'target_ds', 'horizon_days', 'actual']
    for _, forecasts in scope['classical_predictions'].groupby('dataset'):
        pd.testing.assert_frame_equal(
            forecasts[columns].sort_values(columns).reset_index(drop=True),
            shared[columns].sort_values(columns).reset_index(drop=True),
        )
    assert set(calls) == set(CLASSICAL_MODELS)
    assert len(calls) == 2 * shared['ds'].nunique() * len(CLASSICAL_MODELS)
    assert not list(tmp_path.glob('*.csv'))


@pytest.fixture
def prepared_datasets(
    tmp_path: Path, kaggle_config: dict[str, Any]
) -> dict[str, Any]:
    index = pd.date_range('2023-01-01', periods=425 * 24, freq='h', name='ds')
    hours = np.arange(len(index), dtype=float)
    hourly = pd.DataFrame(
        {
            'temperature_2m': hours**2 / 1_000_000,
            'relative_humidity_2m': 60.0,
            'precipitation': 0.1,
            'rain': 0.0,
            'snowfall': 0.0,
            'weathercode': 1,
            'wind_speed_10m': 5.0,
            'surface_pressure': 1010.0,
        },
        index=index,
    )
    moscow = hourly.copy()
    moscow.loc['2024-01-28 13:00', 'temperature_2m'] = np.nan
    sochi = hourly.assign(temperature_2m=hourly['temperature_2m'] + 10)
    return run_notebook_cells(
        tmp_path,
        'calendar-features',
        'build-features',
        'dataset-variants',
        'climatology-tables',
        'horizon-features',
        notebook_name=NOTEBOOK_NAME,
        config=kaggle_config,
        hourly_by_city={'Москва': moscow, 'Сочи': sochi},
        display=display_frame,
    )


@pytest.mark.parametrize('fill', [False, True])
def test_weather_changes_use_cleaned_levels_and_count_gaps_before_fill(
    tmp_path: Path, kaggle_config: dict[str, Any], fill: bool
) -> None:
    index = pd.date_range('2025-01-01', periods=40, freq='h')
    hours = np.arange(len(index), dtype=float)
    hourly = pd.DataFrame(
        {
            'temperature_2m': hours,
            'surface_pressure': 1000 + 2 * hours,
            'relative_humidity_2m': 50 + hours / 4,
            'precipitation': 0.1,
            'wind_speed_10m': 5.0,
        },
        index=index,
    )
    hourly.loc[index[-7], 'temperature_2m'] = np.nan
    build_features = run_notebook_cells(
        tmp_path,
        'calendar-features',
        'build-features',
        notebook_name=NOTEBOOK_NAME,
    )['build_features']

    original = build_features(
        hourly, False, fill, kaggle_config['features'], 24, [1]
    )
    differenced = build_features(
        hourly, True, fill, kaggle_config['features'], 24, [1]
    )
    expected = {
        'temp_change_6h': 7 if fill else np.nan,
        'temp_change_12h': 12,
        'temp_change_24h': 24,
        'temp_mean_diff_6h_24h': 9 + 1 / 24 if fill else np.nan,
        'temp_missing_last_24h': 1,
        'press_change_6h': 12,
        'press_change_24h': 48,
        'humidity_change_6h': 1.5,
        'humidity_change_24h': 6,
    }
    for column, value in expected.items():
        assert original[column].iloc[-1] == pytest.approx(value, nan_ok=True)
        pd.testing.assert_series_equal(original[column], differenced[column])


def test_target_climatology_matches_city_date_and_hour_without_future(
    tmp_path: Path,
) -> None:
    scope = run_notebook_cells(
        tmp_path,
        'calendar-features',
        'climatology-tables',
        'horizon-features',
        notebook_name=NOTEBOOK_NAME,
        hourly_by_city={},
    )
    dates = pd.to_datetime(
        [
            '2020-02-29 13:00',
            '2021-01-01 12:00',
            '2022-01-01 12:00',
            '2023-01-01 12:00',
            '2024-01-01 12:00',
            '2024-02-29 13:00',
        ]
    )
    moscow = pd.Series([1.0, 4.0, 8.0, np.nan, 500.0, 600.0], index=dates)
    signals = {'Москва': moscow, 'Сочи': moscow + 10}
    histories = {
        city: scope['temperature_climatology'](
            temperature, ['month', 'day', 'hour']
        )
        for city, temperature in signals.items()
    }
    forecasts = pd.DataFrame(
        {
            'city': ['Москва', 'Москва', 'Сочи', 'Москва', 'Москва'],
            'ds': pd.to_datetime(
                [
                    '2021-12-31 12:00',
                    '2023-12-31 12:00',
                    '2023-12-31 12:00',
                    '2024-02-28 12:00',
                    '2024-02-28 13:00',
                ]
            ),
        }
    )
    features = scope['horizon_features'](forecasts, signals, histories, 1, [])
    columns = [
        column
        for column in features
        if column.startswith('target_climatology_')
    ]
    assert columns == [
        'target_climatology_min',
        'target_climatology_max',
        'target_climatology_mean',
    ]
    np.testing.assert_allclose(
        features[columns],
        [
            [4, 4, 4],
            [4, 8, 6],
            [14, 18, 16],
            [np.nan, np.nan, np.nan],
            [1, 1, 1],
        ],
    )


@pytest.mark.parametrize(
    'variant',
    [
        'differenced_no_fill',
        'differenced_ffill',
        'original_no_fill',
        'original_ffill',
    ],
)
def test_target_lags_use_only_data_at_or_before_issue(
    prepared_datasets: dict[str, Any], variant: str
) -> None:
    scope = prepared_datasets
    frame = scope['datasets'][variant]
    signals = scope['temperature_signals'][variant]
    histories = scope['climatology_by_city']
    feature_lags = scope['feature_config']['target_temperature_lags']
    origin = pd.Timestamp('2024-01-30 13:00')
    forecasts = frame.loc[frame['ds'].eq(origin)]
    changed_future = {
        city: signal.mask(signal.index > origin, 1_000_000)
        for city, signal in signals.items()
    }
    for day in scope['horizon_days']:
        features = scope['horizon_features'](
            forecasts, signals, histories, day, feature_lags
        )
        target_time = origin + pd.Timedelta(days=day)
        expected_lags = [
            lag for lag in feature_lags if lag >= HOURS_PER_DAY * day
        ]
        assert [
            name for name in features if name.startswith('target_lag_')
        ] == [f'target_lag_{lag}' for lag in expected_lags]
        for row, city in forecasts['city'].items():
            for lag in expected_lags:
                expected = signals[city].loc[
                    target_time - pd.Timedelta(hours=lag)
                ]
                assert features.loc[row, f'target_lag_{lag}'] == pytest.approx(
                    expected, nan_ok=True
                )
        pd.testing.assert_frame_equal(
            features,
            scope['horizon_features'](
                forecasts, changed_future, histories, day, feature_lags
            ),
        )
        if day == 5:
            moscow_row = forecasts.index[forecasts['city'].eq('Москва')][0]
            assert pd.isna(
                features.loc[moscow_row, 'target_lag_168']
            ) == variant.endswith('no_fill')
        if day == 7:
            pd.testing.assert_series_equal(
                features['target_lag_168'].astype(
                    forecasts['current_temp'].dtype
                ),
                forecasts['current_temp'],
                check_names=False,
            )


def test_best_mode_runs_xgb_for_every_variant_and_horizon(
    prepared_datasets: dict[str, Any], tmp_path: Path
) -> None:
    class FakeXGB:
        def __init__(self, **parameters: Any) -> None:
            self.feature_names: list[str] = []

        def fit(self, matrix: np.ndarray, actual: np.ndarray) -> None:
            assert len(matrix) == len(actual)

        def predict(self, matrix: np.ndarray) -> np.ndarray:
            return np.zeros(len(matrix))

        def set_params(self, **parameters: Any) -> None:
            pass

        def get_booster(self) -> 'FakeXGB':
            return self

        def save_model(self, path: Path) -> None:
            path.write_text(json.dumps(self.feature_names), encoding='utf-8')

    scope = prepared_datasets
    config = scope['config']
    config['mode'] = 'best'
    split_periods = {
        'train': (pd.Timestamp('2023-01-01'), pd.Timestamp('2024-01-23')),
        'val': (pd.Timestamp('2024-01-23'), pd.Timestamp('2024-02-13')),
        'test': (pd.Timestamp('2024-02-13'), pd.Timestamp('2024-03-01')),
    }
    effective_scope = {
        name: scope[name]
        for name in (
            'config',
            'datasets',
            'horizon_days',
            'targets',
            'feature_config',
            'temperature_signals',
            'horizon_features',
            'climatology_by_city',
            'monthly_climatology',
        )
    }
    model_dir = tmp_path / 'Models'
    results = run_notebook_cells(
        tmp_path,
        'split-labels',
        'comparison-origins',
        'ts-030',
        'train-ml',
        notebook_name=NOTEBOOK_NAME,
        **effective_scope,
        season=24,
        json=json,
        cities=['Москва', 'Сочи'],
        split_periods=split_periods,
        ml_config=config['ml'],
        models_dir=model_dir,
        save_models=True,
        use_optuna=False,
        estimators={'xgb': FakeXGB},
    )
    assert len(list(model_dir.rglob('*.json'))) == 28
    assert set(results['ml_predictions']['split']) == {'train', 'val', 'test'}
    for variant in scope['datasets']:
        for day in scope['horizon_days']:
            path = model_dir / variant / f'xgb_day_{day}.json'
            columns = json.loads(path.read_text(encoding='utf-8'))
            assert 'city_temperature_mean' in columns
            assert ('target_lag_48' in columns) == (day <= 2)
            assert all(target not in columns for target in scope['targets'])
        assert (variant, 'train') in results['ml_diagnostic_predictions']
        assert (variant, 'test') in results['ml_diagnostic_predictions']


def test_fourier_and_wavelet_recover_known_period(
    tmp_path: Path,
    kaggle_config: dict[str, Any],
) -> None:
    scope = run_notebook_cells(
        tmp_path,
        'ts-017',
        'ts-019',
        notebook_name=NOTEBOOK_NAME,
        analysis_config=kaggle_config['analysis'],
        train_signals={},
        cities=['Москва'],
    )
    signal = pd.Series(3 * np.sin(2 * np.pi * np.arange(240) / 24))
    periods, amplitudes = scope['fourier_spectrum'](signal)
    peak = amplitudes.argmax()
    assert periods[peak] == pytest.approx(24)
    assert amplitudes[peak] == pytest.approx(3, rel=0.01)

    periods = np.arange(10.0, 40.0)
    power = scope['wavelet_power'](signal, scope['wavelet'], periods)
    assert np.isnan(power[:, 0]).all()
    assert np.isnan(power[:, -1]).all()
    assert periods[np.argmax(power[:, len(signal) // 2])] == pytest.approx(
        24, abs=1
    )
