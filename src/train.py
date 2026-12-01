import argparse
import hashlib
import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Protocol, TypedDict, cast

import joblib
import numpy as np
import optuna
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.classical import ClassicalConfig
from src.training_data import (
    PERSISTENCE_COLUMN,
    TARGET_COLUMNS,
    DataSource,
    build_training_frame,
    load_observations,
    prepare_observations,
    split_by_horizon,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = Path('configs/training.json')
ModelName = Literal['tree', 'rf', 'xgb']
Parameter = int | float | str


class Regressor(Protocol):
    def fit(self, features: pd.DataFrame, actual: pd.Series) -> object: ...

    def predict(self, features: pd.DataFrame) -> np.ndarray: ...


class TuningResult(TypedDict):
    params: dict[str, Parameter]
    validation_mae: float


MODEL_TYPES: dict[ModelName, Callable[..., Regressor]] = {
    'tree': DecisionTreeRegressor,
    'rf': RandomForestRegressor,
    'xgb': XGBRegressor,
}


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    trials: int = Field(gt=0)
    fixed: dict[str, Parameter] = Field(default_factory=dict)
    integers: dict[str, tuple[int, int]] = Field(default_factory=dict)
    decimals: dict[str, tuple[float, float]] = Field(default_factory=dict)
    logarithmic: dict[str, tuple[float, float]] = Field(default_factory=dict)
    choices: dict[str, list[Parameter]] = Field(default_factory=dict)
    early_stopping_rounds: int | None = Field(default=None, gt=0)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: DataSource
    xlsx_path: Path
    xlsx_bounds: dict[str, tuple[float, float]]
    observations_csv: Path | None = None
    dataset_output_dir: Path = Path('runs/weather_datasets')
    seasonal_period_hours: int = Field(default=24, ge=2)
    stationarity_min_hours: int = Field(default=168, ge=24)
    stationarity_max_hours: int = Field(default=8760, ge=24)
    stationarity_adf_lags: int = Field(default=24, ge=0)
    residual_horizon_days: int = Field(default=1, ge=1, le=len(TARGET_COLUMNS))
    residual_max_lags: int = Field(default=48, ge=1)
    classical: ClassicalConfig = Field(default_factory=ClassicalConfig)
    train_end: datetime
    validation_end: datetime
    sampler_seed: int
    models: dict[ModelName, ModelConfig] = Field(min_length=1)
    output_dir: Path
    tuning_dir_name: str = Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9_-]*$')
    save_models: bool


def load_config(path: Path) -> TrainingConfig:
    config = TrainingConfig.model_validate_json(
        path.read_text(encoding='utf-8')
    )
    for name in ('train_end', 'validation_end'):
        cutoff = getattr(config, name)
        if (
            cutoff.tzinfo
            or cutoff.minute
            or cutoff.second
            or cutoff.microsecond
        ):
            raise ValueError(f'{name} должен быть местной меткой начала часа')
    if config.train_end >= config.validation_end:
        raise ValueError('train_end должен быть раньше validation_end')
    if config.stationarity_min_hours > config.stationarity_max_hours:
        raise ValueError(
            'stationarity_min_hours превышает stationarity_max_hours'
        )
    if config.save_models and 'xgb' not in config.models:
        raise ValueError(
            'Для экспорта моделей API нужен xgb в конфигурации models'
        )
    if config.tuning_dir_name == 'Models':
        raise ValueError(
            'В Models сохраняются модели. Задайте другое имя tuning_dir_name'
        )
    return config


def make_model_frame(
    frame: pd.DataFrame, train_end: datetime, *, keep_missing: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    predictors = frame.drop(
        columns=[
            'city',
            'ds',
            'temperature_2m',
            PERSISTENCE_COLUMN,
            *TARGET_COLUMNS,
        ]
    )
    ready = (
        frame
        if keep_missing
        else frame.dropna(subset=predictors.columns.tolist())
    )
    train_cities = set(ready.loc[ready['ds'] <= train_end, 'city'])
    unseen_cities = sorted(set(ready['city']).difference(train_cities))
    if unseen_cities:
        raise ValueError(
            f'Нет строк с признаками в train для городов: {unseen_cities}'
        )

    city_features = pd.get_dummies(ready['city'], prefix='city', dtype=float)
    model_frame = pd.concat([ready, city_features], axis=1)
    return (
        model_frame,
        predictors.columns.tolist() + city_features.columns.tolist(),
    )


def tune_model(
    name: ModelName,
    config: ModelConfig,
    train_x: pd.DataFrame,
    train_y: pd.Series,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
    sampler_seed: int,
) -> tuple[dict[str, Parameter], float]:
    """Подбирает параметры по MAE на validation.

    Args:
        name: Тип модели.
        config: Настройки и диапазоны подбора.
        train_x: Признаки train.
        train_y: Температура на целевой час в train.
        validation_x: Признаки validation.
        validation_y: Температура на целевой час в validation.
        sampler_seed: Начальное значение генератора Optuna.

    Returns:
        Параметры для финального обучения и MAE на validation.
    """

    def objective(trial: optuna.Trial) -> float:
        parameters = config.fixed.copy()
        for key, integer_bounds in config.integers.items():
            parameters[key] = trial.suggest_int(key, *integer_bounds)
        for key, decimal_bounds in config.decimals.items():
            parameters[key] = trial.suggest_float(key, *decimal_bounds)
        for key, log_bounds in config.logarithmic.items():
            parameters[key] = trial.suggest_float(key, *log_bounds, log=True)
        for key, values in config.choices.items():
            parameters[key] = cast(
                Parameter, trial.suggest_categorical(key, values)
            )

        model = MODEL_TYPES[name](**parameters)
        if (
            isinstance(model, XGBRegressor)
            and config.early_stopping_rounds is not None
        ):
            model.set_params(
                early_stopping_rounds=config.early_stopping_rounds
            )
            model.fit(
                train_x,
                train_y,
                eval_set=[(validation_x, validation_y)],
                verbose=False,
            )
            trial.set_user_attr('n_estimators', model.best_iteration + 1)
        else:
            model.fit(train_x, train_y)
        return float(
            mean_absolute_error(validation_y, model.predict(validation_x))
        )

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=sampler_seed)
    )
    study.optimize(objective, n_trials=config.trials)
    parameters = {
        **config.fixed,
        **study.best_params,
        **study.best_trial.user_attrs,
    }
    return parameters, study.best_value


def make_prediction_frame(
    samples: pd.DataFrame, development: pd.DataFrame, target: str, day: int
) -> pd.DataFrame:
    keys = ['city', 'month', 'hour']
    history = development[['city', target]].assign(
        month=development['target_ds'].dt.month,
        hour=development['target_ds'].dt.hour,
    )
    climatology = history.groupby(keys)[target].mean()
    city_mean = history.groupby('city')[target].mean()
    calibration = samples[['city']].assign(
        month=samples['target_ds'].dt.month,
        hour=samples['target_ds'].dt.hour,
    )
    typical = climatology.reindex(pd.MultiIndex.from_frame(calibration[keys]))
    typical = pd.Series(typical.to_numpy(), index=samples.index)
    typical = typical.fillna(samples['city'].map(city_mean))
    if typical.isna().any():
        missing_cities = sorted(samples.loc[typical.isna(), 'city'].unique())
        raise ValueError(
            f'Нет температур в train для климата на горизонте {day} дн.: '
            f'{", ".join(missing_cities)}'
        )
    return (
        samples[['city', 'ds', 'target_ds', target]]
        .rename(columns={target: 'actual'})
        .assign(
            horizon_days=day,
            persistence=samples[PERSISTENCE_COLUMN],
            climatology=typical,
        )
    )


def score_predictions(
    predictions: pd.DataFrame, day: int, split: str, models: list[str]
) -> list[dict[str, str | int | float]]:
    scores: list[dict[str, str | int | float]] = []
    groups = [('all', predictions), *predictions.groupby('city')]
    for city, rows in groups:
        for model in models:
            evaluated = (
                rows.dropna(subset=[model]) if model == 'persistence' else rows
            )
            actual, predicted = evaluated['actual'], evaluated[model]
            scores.append(
                {
                    'horizon_days': day,
                    'split': split,
                    'city': city,
                    'model': model,
                    'rows': len(evaluated),
                    'mae': float(mean_absolute_error(actual, predicted))
                    if len(evaluated)
                    else float('nan'),
                    'rmse': float(mean_squared_error(actual, predicted) ** 0.5)
                    if len(evaluated)
                    else float('nan'),
                }
            )
    return scores


def run_training(
    config: TrainingConfig, *, dataset_path: Path | None = None
) -> Path:
    """Обучает модели по горизонтам и сохраняет результаты отдельного запуска.

    Args:
        config: Источник данных, периоды, параметры подбора и каталог результатов.
        dataset_path: Подготовленная версия признаков с общими таргетами.

    Returns:
        Путь к отчёту, прогнозам и параметрам. При включённом экспорте там
        также есть комплект XGBoost для API.
    """
    LOGGER.info(
        'Источник данных: %s',
        dataset_path or config.observations_csv or config.source,
    )
    if dataset_path is None:
        raw_weather = load_observations(
            config.source, config.xlsx_path, config.observations_csv
        )
        input_frame = prepare_observations(
            raw_weather, config.source, config.xlsx_bounds
        )
        frame = build_training_frame(input_frame)
        input_name = 'observations'
    else:
        input_frame = pd.read_parquet(dataset_path)
        frame = input_frame
        input_name = 'dataset'
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(input_frame, index=False)
        .to_numpy()
        .tobytes()
    ).hexdigest()
    model_frame, feature_columns = make_model_frame(
        frame, config.train_end, keep_missing=dataset_path is not None
    )
    LOGGER.info('Строк с признаками: %s', len(model_frame))

    scores = []
    tuning_results: dict[str, dict[ModelName, TuningResult]] = {}
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f'.{config.source}-', dir=config.output_dir
    ) as staging_dir:
        staging = Path(staging_dir) / 'run'
        staging.mkdir()
        models_dir = staging / 'Models'
        if config.save_models:
            models_dir.mkdir()

        for day, target in enumerate(TARGET_COLUMNS, start=1):
            train, validation, development, test = split_by_horizon(
                model_frame, day, config.train_end, config.validation_end
            )
            LOGGER.info(
                'Горизонт %s дн. Train: %s, validation: %s, test: %s',
                day,
                len(train),
                len(validation),
                len(test),
            )
            train_x, validation_x = (
                train[feature_columns],
                validation[feature_columns],
            )
            development_x, test_x = (
                development[feature_columns],
                test[feature_columns],
            )
            tuning_results[target] = {}
            predictions = {
                split: make_prediction_frame(samples, development, target, day)
                for split, samples in (('train', development), ('test', test))
            }

            for name, settings in config.models.items():
                LOGGER.info('Горизонт %s дн. Подбор %s', day, name)
                parameters, validation_mae = tune_model(
                    name,
                    settings,
                    train_x,
                    train[target],
                    validation_x,
                    validation[target],
                    config.sampler_seed,
                )
                tuning_results[target][name] = {
                    'params': parameters,
                    'validation_mae': validation_mae,
                }
                LOGGER.info(
                    'Горизонт %s дн. Обучение %s, MAE на validation %.3f °C',
                    day,
                    name,
                    validation_mae,
                )
                model = MODEL_TYPES[name](**parameters)
                model.fit(development_x, development[target])
                predictions['train'][name] = model.predict(development_x)
                predictions['test'][name] = model.predict(test_x)
                if config.save_models and isinstance(model, XGBRegressor):
                    model.save_model(
                        models_dir
                        / f'model_day_{day}_with_{config.source}.json'
                    )

            model_names = [*config.models, 'persistence', 'climatology']
            for split, split_predictions in predictions.items():
                scores.extend(
                    score_predictions(
                        split_predictions, day, split, model_names
                    )
                )
                split_predictions.to_csv(
                    staging / f'predictions_{split}.csv',
                    mode='a',
                    header=day == 1,
                    index=False,
                )

        tuning_dir = staging / config.tuning_dir_name
        tuning_dir.mkdir()
        (tuning_dir / 'best_params.json').write_text(
            json.dumps(tuning_results, indent=2) + '\n', encoding='utf-8'
        )
        metrics = pd.DataFrame(scores)
        metrics.to_csv(staging / 'metrics.csv', index=False)
        metadata = {
            'config': config.model_dump(mode='json'),
            f'{input_name}_sha256': fingerprint,
            f'{input_name}_count': len(input_frame),
            'dataset_path': str(dataset_path.resolve())
            if dataset_path
            else None,
            'feature_columns': feature_columns,
        }
        (staging / 'run.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        if config.save_models:
            joblib.dump(
                {
                    'feature_columns': feature_columns,
                    'horizon_days': list(range(1, len(TARGET_COLUMNS) + 1)),
                    'model_type': 'xgb',
                },
                models_dir / 'feature_schema.joblib',
            )
        run_dir = config.output_dir / Path(staging_dir).name.removeprefix('.')
        staging.rename(run_dir)

    summary = metrics.loc[metrics['city'] == 'all'].pivot(
        index=['horizon_days', 'model'],
        columns='split',
        values=['mae', 'rmse'],
    )
    print(summary.round(3).to_string(), flush=True)
    LOGGER.info('Результаты сохранены в %s', run_dir)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Обучение моделей прогноза температуры'
    )
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    run_training(load_config(arguments.config))


if __name__ == '__main__':
    main()
