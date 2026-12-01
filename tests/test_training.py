import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import src.train as training
from src.features import CITY_TEMPERATURE_MEAN
from src.training_data import (
    TARGET_COLUMNS,
    build_training_frame,
    prepare_observations,
    split_by_horizon,
)
from tests.conftest import make_history


def test_features_are_the_same_with_or_without_future_observations() -> None:
    history = make_history(hours=24 * 390, end=datetime(2025, 2, 1))
    origin = history['ds'].iloc[-250]
    history.loc[
        history['ds'] == origin, ['temperature_2m', 'surface_pressure']
    ] = np.nan
    full = build_training_frame(history)
    truncated = build_training_frame(history.loc[history['ds'] <= origin])
    predictors = full.columns.difference(TARGET_COLUMNS)

    pd.testing.assert_frame_equal(
        full.loc[full['ds'] <= origin, predictors],
        truncated[predictors],
    )
    expected = history.loc[
        history['ds'] == origin - pd.Timedelta(hours=1), 'temperature_2m'
    ].iloc[0]
    assert truncated['current_temp'].iloc[-1] == expected


def test_all_seven_targets_use_actual_temperature_at_the_exact_hour() -> None:
    moscow = make_history('Москва', hours=24 * 11, end=datetime(2025, 2, 1))
    sochi = moscow.assign(city='Сочи')
    moscow['temperature_2m'] = np.arange(len(moscow), dtype=float)
    sochi['temperature_2m'] = moscow['temperature_2m'] + 1000
    moscow = moscow.drop(index=24)

    frame = build_training_frame(pd.concat([moscow, sochi], ignore_index=True))
    moscow_targets = frame.loc[
        frame['city'] == 'Москва', list(TARGET_COLUMNS)
    ].iloc[0]
    sochi_targets = frame.loc[
        frame['city'] == 'Сочи', list(TARGET_COLUMNS)
    ].iloc[0]

    assert pd.isna(moscow_targets.iloc[0])
    assert moscow_targets.iloc[1:].to_list() == [
        24 * day for day in range(2, 8)
    ]
    assert sochi_targets.to_list() == [1000 + 24 * day for day in range(1, 8)]


def test_splits_respect_target_time_and_each_horizon_uses_its_own_rows() -> (
    None
):
    history = make_history(hours=24 * 45, end=datetime(2025, 2, 14, 23))
    train_end = datetime(2025, 1, 14, 23)
    validation_end = datetime(2025, 1, 28, 23)
    origin = pd.Timestamp('2025-01-04 12:00')
    history = history.loc[history['ds'] != origin + pd.Timedelta(days=1)]
    frame = build_training_frame(history)

    for day in (1, 7):
        train, validation, development, test = split_by_horizon(
            frame, day, train_end, validation_end
        )
        assert train['ds'].max() == train_end - pd.Timedelta(days=day)
        assert validation['ds'].min() > train_end
        assert validation['target_ds'].max() == validation_end
        assert development['target_ds'].max() == validation_end
        assert test['ds'].min() > validation_end
        assert test['target_ds'].min() > validation_end
        assert (origin in set(train['ds'])) == (day == 7)
        assert test['ds'].max() == history['ds'].max() - pd.Timedelta(days=day)


def test_invalid_weather_column_is_reported() -> None:
    history = make_history(hours=48).drop(columns='temperature_2m')
    with pytest.raises(ValueError, match='temperature_2m'):
        prepare_observations(history, 'db', {})


class FakeRegressor:
    def __init__(self, **parameters: training.Parameter) -> None:
        self.parameters = parameters
        self.best_iteration = 2

    def set_params(self, **parameters: training.Parameter) -> None:
        self.parameters.update(parameters)

    def fit(
        self,
        features: pd.DataFrame,
        actual: pd.Series,
        eval_set: list[tuple[pd.DataFrame, pd.Series]] | None = None,
        verbose: bool = False,
    ) -> None:
        assert all(target not in features for target in TARGET_COLUMNS)
        self.mean = float(actual.mean())

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.mean)

    def save_model(self, path: Path) -> None:
        path.write_text('{}', encoding='utf-8')


@pytest.mark.parametrize('save_models', [False, True])
def test_training_writes_outputs_and_optional_model_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save_models: bool
) -> None:
    history = make_history(hours=24 * 400, end=datetime(2025, 2, 14, 23))
    data_path = tmp_path / 'observations.csv'
    history.to_csv(data_path, index=False)
    config_payload = json.loads(
        training.DEFAULT_CONFIG.read_text(encoding='utf-8')
    )
    config_payload.update(
        observations_csv=str(data_path),
        train_end='2025-01-23T23:00:00',
        validation_end='2025-02-03T23:00:00',
        models={
            'xgb': {
                'trials': 1,
                'integers': {'n_estimators': [5, 5]},
                'early_stopping_rounds': 2,
            },
        },
        output_dir=str(tmp_path / 'results'),
        tuning_dir_name='search',
        save_models=save_models,
    )
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps(config_payload), encoding='utf-8')
    monkeypatch.setitem(training.MODEL_TYPES, 'xgb', FakeRegressor)
    monkeypatch.setattr(training, 'XGBRegressor', FakeRegressor)

    run = training.run_training(training.load_config(config_file))

    parameters = json.loads(
        (run / 'search/best_params.json').read_text(encoding='utf-8')
    )
    assert set(parameters) == set(TARGET_COLUMNS)
    assert all(
        result['xgb']['params']['n_estimators'] == 3
        for result in parameters.values()
    )
    for split in ('train', 'test'):
        predictions = pd.read_csv(run / f'predictions_{split}.csv')
        assert set(predictions['horizon_days']) == set(range(1, 8))
        assert {
            'city',
            'ds',
            'target_ds',
            'actual',
            'xgb',
            'persistence',
            'climatology',
        } <= set(predictions)
    metrics = pd.read_csv(run / 'metrics.csv')
    assert set(metrics['split']) == {'train', 'test'}
    assert set(metrics['city']) == {'all', 'Москва'}
    assert np.isfinite(metrics[['mae', 'rmse']]).all().all()
    assert (run / 'Models').is_dir() == save_models
    if save_models:
        assert (
            len(list((run / 'Models').glob('model_day_*_with_db.json'))) == 7
        )
        schema = joblib.load(run / 'Models/feature_schema.joblib')
        assert CITY_TEMPERATURE_MEAN in schema['feature_columns']


def test_differenced_training_keeps_city_mean_in_degrees() -> None:
    history = make_history(hours=96)
    history.loc[42, 'temperature_2m'] = np.nan
    expected_mean = history['temperature_2m'].expanding().mean()
    training_frame = build_training_frame(history, seasonal_period_hours=24)
    pd.testing.assert_series_equal(
        training_frame[CITY_TEMPERATURE_MEAN],
        expected_mean,
        check_names=False,
    )
