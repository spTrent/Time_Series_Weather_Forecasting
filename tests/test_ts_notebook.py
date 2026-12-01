import json
import runpy
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.classical import CLASSICAL_MODELS, invert_differencing
from src.features import HOURS_PER_DAY, WEATHER_COLUMNS
from src.stationarity import longest_complete_segment

PROJECT_DIR = Path(__file__).resolve().parents[1]


def notebook_cells(notebook_name: str = 'ts.ipynb') -> dict[str, str]:
    notebook = json.loads(
        (PROJECT_DIR / 'research' / notebook_name).read_text(encoding='utf-8')
    )
    return {
        cell['id']: ''.join(cell['source'])
        for cell in notebook['cells']
        if cell['cell_type'] == 'code'
    }


def run_notebook_cells(
    tmp_path: Path,
    *cell_ids: str,
    notebook_name: str = 'ts.ipynb',
    **variables: Any,
) -> dict[str, Any]:
    script = tmp_path / 'notebook_cells.py'
    cells = notebook_cells(notebook_name)
    script.write_text(
        '\n\n'.join(cells[cell_id] for cell_id in cell_ids), encoding='utf-8'
    )
    return runpy.run_path(
        str(script),
        init_globals={
            'np': np,
            'pd': pd,
            'Any': Any,
            'HOURS_PER_DAY': HOURS_PER_DAY,
            **variables,
        },
    )


def display_frame(frame: pd.DataFrame) -> None:
    pass


def test_kaggle_copy_loads_and_normalizes_workbook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notebook_name = 'ts_for_kaggle.ipynb'
    workbook = tmp_path / 'have_fun.xlsx'
    observations = pd.DataFrame(
        {
            'city': ['Мосва', 'Москва', 'Счи'],
            'ds': pd.to_datetime(['2024-01-01', '2024-01-01', '2025-01-01']),
            'temperature_2m': [-3.0, -4.0, 9.0],
            'relative_humidity_2m': [60.0, 60.0, 70.0],
            'precipitation': [0.0, 0.0, 0.0],
            'rain': [0.0, 0.0, 0.0],
            'snowfall': [0.0, 0.0, 0.0],
            'weathercode': ['снег', 'пасмурно', 'солнечно'],
            'wind_speed_10m': [3.0, 3.0, 4.0],
            'surface_pressure': ['---', 1010.0, 1015.0],
        }
    )
    with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
        for row in range(len(observations)):
            observations.iloc[[row]].to_excel(
                writer, sheet_name=str(row + 1), index=False
            )

    monkeypatch.chdir(tmp_path)
    results = run_notebook_cells(
        tmp_path,
        'setup',
        'experiment-config',
        'split-periods',
        'find-workbook',
        'read-workbook',
        notebook_name=notebook_name,
    )
    assert results['workbook_path'] == workbook.resolve()
    assert set(results['cities']) == {'Москва', 'Сочи'}
    weather = results['weather'].set_index('city')
    assert weather.at['Москва', 'temperature_2m'] == -3.0
    assert weather.at['Москва', 'weathercode'] == 71
    assert weather.at['Сочи', 'weathercode'] == 0
    assert pd.isna(weather.at['Москва', 'surface_pressure'])


def test_decimal_format_uses_plain_numbers(tmp_path: Path) -> None:
    with pd.option_context('display.float_format', None):
        decimal_number = run_notebook_cells(tmp_path, 'decimal-format')[
            'decimal_number'
        ]
        assert decimal_number(1_000_000.0) == '1000000'
        assert decimal_number(0.0000000123, 0) == '0.0000000123'
        assert decimal_number(-0.0) == '0'
        displayed = pd.DataFrame({'value': [0.0000000123]}).to_string()
        assert '0.0000000123' in displayed


def test_hourly_and_weekly_correlations_show_requested_lags_and_colors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    figures: list[Figure] = []

    def capture_figure() -> None:
        figures.append(plt.gcf())

    monkeypatch.setattr(plt, 'show', capture_figure)
    config = json.loads((PROJECT_DIR / 'configs' / 'ts.json').read_text())
    dates = pd.date_range('2021-01-01', periods=7 * 24 * 120, freq='h')
    signal = pd.Series(
        np.sin(np.arange(len(dates)) / 5)
        + np.sin(np.arange(len(dates)) / 900),
        index=dates,
    )
    run_notebook_cells(
        tmp_path,
        'plot-correlation',
        'ts-015',
        'weekly-acf-pacf',
        plt=plt,
        cities=['Москва'],
        train_signals={'original_no_fill': {'Москва': signal}},
        longest_complete_segment=longest_complete_segment,
        analysis_config=config['analysis'],
    )

    try:
        assert len(figures) == 2
        for figure, lag, xlabel in zip(
            figures, (48, 56), ('Лаг, ч', 'Лаг, нед.'), strict=True
        ):
            assert tuple(figure.get_size_inches()) == (20, 2.35)
            for axis in figure.axes:
                assert axis.get_xlabel() == xlabel
                assert axis.get_xticks()[-1] == lag
                dots = axis.lines[-1]
                assert dots.get_color() == 'tab:blue'
                np.testing.assert_array_equal(
                    dots.get_xdata(), np.arange(1, lag + 1)
                )
                assert [line.get_color() for line in axis.lines[1:3]] == [
                    'black',
                    'black',
                ]
    finally:
        for figure in figures:
            plt.close(figure)


def test_mae_plot_includes_classical_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matplotlib.pyplot as plt

    def skip_show() -> None:
        pass

    monkeypatch.setattr(plt, 'show', skip_show)
    benchmarks = ['persistence', 'climatology']
    model_names = ['xgb', *CLASSICAL_MODELS, *benchmarks]
    metrics = pd.DataFrame(
        [
            {
                'model': name,
                'horizon_days': day,
                'mae': day / 2,
                'split': 'test',
                'city': 'all',
            }
            for name in model_names
            for day in (1, 2)
        ]
    )
    results = run_notebook_cells(
        tmp_path,
        'ts-036',
        metrics=metrics,
        plt=plt,
        estimators={'xgb': XGBRegressor},
        CLASSICAL_MODELS=CLASSICAL_MODELS,
        benchmark_names=benchmarks,
        horizon_days=[1, 2],
    )
    try:
        assert [
            line.get_label() for line in results['axis'].lines
        ] == model_names
    finally:
        plt.close(results['fig'])


@pytest.mark.parametrize('notebook_name', ['ts.ipynb', 'ts_for_kaggle.ipynb'])
def test_temperature_cleanup_applies_business_bounds_and_rolling_z_score(
    tmp_path: Path, notebook_name: str,
) -> None:
    config = json.loads((PROJECT_DIR / 'configs' / 'ts.json').read_text())
    dates = pd.date_range('2025-07-01', periods=72, freq='h')
    temperatures = 10 + 0.1 * np.sin(np.arange(len(dates)))
    temperatures[0:2] = [-55.0, 50.0]
    temperatures[10] = 80.0
    temperatures[28] = np.nan
    temperatures[40] = -45.0
    weather = pd.DataFrame(
        {
            'city': 'Москва',
            'ds': dates,
            'temperature_2m': temperatures,
            'relative_humidity_2m': 60.0,
            'precipitation': 0.0,
            'rain': 0.0,
            'snowfall': 0.0,
            'weathercode': 0,
            'wind_speed_10m': 5.0,
            'surface_pressure': 1010.0,
        }
    )
    weather.loc[35, 'wind_speed_10m'] = 100.0

    results = run_notebook_cells(
        tmp_path,
        'ts-004',
        notebook_name=notebook_name,
        config=config,
        WEATHER_COLUMNS=WEATHER_COLUMNS,
        weather=weather,
        display=display_frame,
    )
    cleaned = results['hourly_by_city']['Москва']
    assert cleaned.loc[dates[:2], 'temperature_2m'].tolist() == [-55.0, 50.0]
    assert cleaned.loc[dates[[10, 28, 40]], 'temperature_2m'].isna().all()
    assert cleaned.at[dates[41], 'temperature_2m'] == temperatures[41]
    assert pd.isna(cleaned.at[dates[35], 'wind_speed_10m'])
    assert weather.at[10, 'temperature_2m'] == 80.0
    assert results['coverage'][0]['temperature_outside_bounds'] == 1
    assert results['coverage'][0]['temperature_outliers_z_score'] == 1

    last_observation = dates[40]
    prefix = run_notebook_cells(
        tmp_path,
        'ts-004',
        notebook_name=notebook_name,
        config=config,
        WEATHER_COLUMNS=WEATHER_COLUMNS,
        weather=weather.loc[weather['ds'].le(last_observation)],
        display=display_frame,
    )
    pd.testing.assert_series_equal(
        prefix['hourly_by_city']['Москва']['temperature_2m'],
        cleaned.loc[:last_observation, 'temperature_2m'],
    )


@pytest.mark.parametrize('day', [1, 7])
def test_forecast_does_not_cross_splits(tmp_path: Path, day: int) -> None:
    split_labels = run_notebook_cells(tmp_path, 'split-labels')['split_labels']
    config = json.loads((PROJECT_DIR / 'configs' / 'ts.json').read_text())
    train_start, val_start, test_start, test_stop = (
        pd.Timestamp(config['periods'][name])
        for name in ('train_start', 'val_start', 'test_start', 'test_stop')
    )
    splits = {
        'train': (train_start, val_start),
        'val': (val_start, test_start),
        'test': (test_start, test_stop),
    }
    assert val_start + pd.DateOffset(years=1) == test_start
    assert test_start + pd.DateOffset(years=1) == test_stop
    horizon = pd.Timedelta(days=day)
    last_hour = pd.Timedelta(hours=1)

    for name, (start, stop) in splits.items():
        origins = pd.Series(
            [start, stop - horizon - last_hour, stop - horizon]
        )
        labels = split_labels(origins, origins + horizon, splits)
        assert labels.tolist() == [name, name, '']


@pytest.mark.parametrize(
    ('season_hours', 'horizon_days'), [(24, list(range(1, 8))), (12, [2, 5])]
)
@pytest.mark.parametrize('notebook_name', ['ts.ipynb', 'ts_for_kaggle.ipynb'])
def test_four_datasets_keep_targets_and_use_only_past_features(
    tmp_path: Path, season_hours: int, horizon_days: list[int], notebook_name: str
) -> None:
    config = json.loads((PROJECT_DIR / 'configs' / 'ts.json').read_text())
    config['season_hours'] = season_hours
    config['horizon_days'] = horizon_days
    config['features']['target_temperature_lags'] = [24, 48, 168, 336]
    index = pd.date_range('2024-01-01', periods=720, freq='h', name='ds')
    hourly = pd.DataFrame(
        {name: np.sin(np.arange(len(index)) / 5) for name in WEATHER_COLUMNS},
        index=index,
    )
    hourly.loc[index[500], 'temperature_2m'] = np.nan

    namespace = run_notebook_cells(
        tmp_path,
        'calendar-features',
        'build-features',
        'dataset-variants',
        notebook_name=notebook_name,
        config=config,
        hourly_by_city={'Москва': hourly},
        display=display_frame,
    )
    datasets = namespace['datasets']
    assert set(datasets) == {
        'original_no_fill',
        'original_ffill',
        'differenced_no_fill',
        'differenced_ffill',
    }
    day = horizon_days[0]
    target_column = f'target_plus_{day}d'
    offset = HOURS_PER_DAY * day
    assert all(
        frame.loc[frame['ds'].eq(index[500 - offset]), target_column]
        .isna()
        .all()
        for frame in datasets.values()
    )
    assert np.isfinite(
        datasets['differenced_ffill']
        .loc[
            datasets['differenced_ffill']['ds'].eq(index[500]), 'current_temp'
        ]
        .item()
    )
    build = namespace['build_features']
    origin = index[540]
    changed = hourly.copy()
    changed.loc[index > origin, :] = 9999
    season = config['season_hours']
    horizons = config['horizon_days']
    feature_config = config['features']
    expected_city_mean = hourly.loc[:origin, 'temperature_2m'].mean()
    for difference, fill in namespace['variants'].values():
        first = build(
            hourly, difference, fill, feature_config, season, horizons
        )
        second = build(
            changed, difference, fill, feature_config, season, horizons
        )
        target_columns = namespace['targets']
        pd.testing.assert_series_equal(
            first.drop(columns=target_columns).loc[origin],
            second.drop(columns=target_columns).loc[origin],
        )
        assert first.at[origin, 'city_temperature_mean'] == pytest.approx(
            expected_city_mean
        )
        assert (
            first.loc[origin, target_column]
            == hourly['temperature_2m'].iloc[540 + offset]
        )
        assert (
            first.loc[origin, target_column]
            != second.loc[origin, target_column]
        )

    namespace = run_notebook_cells(
        tmp_path,
        'calendar-features',
        'climatology-tables',
        'horizon-features',
        notebook_name=notebook_name,
        hourly_by_city={'Москва': hourly},
    )
    origins = pd.DataFrame({'city': ['Москва'], 'ds': [origin]})
    features = []
    for observations in (hourly, changed):
        temperature = observations['temperature_2m']
        stats = namespace['temperature_climatology'](
            temperature, ['month', 'day', 'hour']
        )
        features.append(
            namespace['horizon_features'](
                origins,
                {'Москва': temperature},
                {'Москва': stats},
                day,
                feature_config['target_temperature_lags'],
            )
        )
    pd.testing.assert_frame_equal(*features)
    assert (
        features[0][f'target_lag_{offset}'].item()
        == hourly.at[origin, 'temperature_2m']
    )


def stub_classical_fit(
    name: str,
    history: np.ndarray,
    steps: int,
    season: int,
    settings: dict[str, Any],
) -> tuple[np.ndarray, None, dict[int, np.ndarray], int]:
    return np.zeros(steps), None, {}, 0


def test_best_mode_runs_xgb_and_classical_models(tmp_path: Path) -> None:
    city = 'Москва'
    index = pd.date_range('2024-01-01', periods=96, freq='h')
    last_origin = index[47]
    blocks = pd.DataFrame(
        {
            'city': [city],
            'ds': [last_origin],
            'target_ds': [index[-1]],
            'horizon_days': [2],
            'split': ['test'],
            'actual': [95.0],
        }
    )
    levels = pd.Series(np.arange(len(index), dtype=float), index=index)
    differences = levels.diff(12).diff()
    xgb_and_classical = run_notebook_cells(
        tmp_path,
        'ml-estimators',
        'model-output',
        'train-classical',
        'classical-results',
        use_optuna=False,
        project_dir=tmp_path,
        run_started_at=datetime(2026, 12, 1, 9, 5),
        config={'mode': 'best', 'save_models': True, 'models_dir': 'Models'},
        joblib=joblib,
        display=display_frame,
        shared_keys=blocks,
        split_periods=['test'],
        horizon_days=[2],
        season=12,
        classical_config={'max_history_hours': 48},
        min_history=20,
        temperature_signals={
            'original_no_fill': {city: levels},
            'original_ffill': {city: levels},
            'differenced_no_fill': {city: differences},
            'differenced_ffill': {city: differences},
        },
        CLASSICAL_MODELS=CLASSICAL_MODELS,
        fit_classical=stub_classical_fit,
        invert_differencing=invert_differencing,
    )
    assert xgb_and_classical['estimators'] == {'xgb': XGBRegressor}
    predictions = xgb_and_classical['classical_predictions']
    assert set(predictions['dataset']) == {
        'differenced_no_fill',
        'differenced_ffill',
    }
    np.testing.assert_array_equal(predictions[list(CLASSICAL_MODELS)], 95.0)
    models_dir = tmp_path / 'Models' / '01_12_2026__09_05'
    assert xgb_and_classical['models_dir'] == models_dir
    files = sorted(path for path in models_dir.rglob('*') if path.is_file())
    assert files == sorted(
        models_dir / dataset / 'classical' / city / f'{name}.joblib'
        for dataset in predictions['dataset']
        for name in CLASSICAL_MODELS
    )
    assert {path.name for path in tmp_path.iterdir()} == {
        'Models',
        'notebook_cells.py',
    }


def test_restore_temperatures_from_second_difference() -> None:
    temperature = np.arange(120, dtype=float) ** 2 / 10
    levels = pd.Series(temperature)
    changes = levels.diff(24).diff().iloc[61:].to_numpy()
    anchors = temperature[36:61]
    np.testing.assert_allclose(
        invert_differencing(changes, anchors, 24), temperature[61:]
    )


def test_model_output_keeps_earlier_run_in_same_minute(tmp_path: Path) -> None:
    config = {'save_models': True, 'models_dir': 'Models'}
    first_run = run_notebook_cells(
        tmp_path,
        'model-output',
        config=config,
        project_dir=tmp_path,
        run_started_at=datetime(2026, 12, 1, 9, 5, 12),
    )['models_dir']
    existing_model = first_run / 'model.joblib'
    existing_model.write_bytes(b'original')

    next_run = run_notebook_cells(
        tmp_path,
        'model-output',
        config=config,
        project_dir=tmp_path,
        run_started_at=datetime(2026, 12, 1, 9, 5, 35),
    )['models_dir']
    assert next_run.parent == first_run
    assert existing_model.read_bytes() == b'original'


def test_best_model_is_selected_on_validation(tmp_path: Path) -> None:
    forecasts = pd.DataFrame(
        {
            'dataset': ['original_ffill'] * 5,
            'split': ['val', 'val', 'val', 'test', 'test'],
            'model': ['xgb', 'arima', 'persistence', 'xgb', 'arima'],
            'actual': [8.0] * 5,
            'prediction': [7.0, 6.0, 7.9, 4.0, 7.9],
        }
    )
    results = run_notebook_cells(
        tmp_path,
        'validation-ranking',
        predictions=forecasts,
        benchmark_names=['persistence'],
    )
    ranking = results['ranking']
    assert ranking.index.tolist() == [
        ('original_ffill', 'xgb'),
        ('original_ffill', 'arima'),
    ]
