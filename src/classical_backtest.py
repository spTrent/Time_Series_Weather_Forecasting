import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.classical import CLASSICAL_MODELS, ClassicalConfig, forecast_paths
from src.features import HOURS_PER_DAY
from src.train import TrainingConfig, score_predictions
from src.training_data import TARGET_COLUMNS

LOGGER = logging.getLogger(__name__)
LEVEL_VERSIONS = {
    'differenced_no_fill': 'original_no_fill',
    'differenced_ffill': 'original_ffill',
}
PREDICTION_KEYS = ['city', 'ds', 'target_ds', 'horizon_days']
METRIC_KEYS = ['horizon_days', 'split', 'city', 'model']
METRIC_COLUMNS = [*METRIC_KEYS, 'rows', 'mae', 'rmse']


def validate_classical_settings(
    settings: ClassicalConfig, season: int
) -> None:
    periods = settings.mstl_periods_hours
    if min(periods) < 2 or periods[0] == periods[1]:
        raise ValueError('Для MSTL нужны два разных периода от двух часов')
    if settings.min_history_hours <= 2 * max(season, *periods):
        raise ValueError(
            'min_history_hours должен превышать два самых длинных сезона'
        )
    if settings.max_history_hours < settings.min_history_hours:
        raise ValueError('max_history_hours меньше min_history_hours')
    p, d, q = settings.arima_order
    if d != 0 or min(p, q) < 0:
        raise ValueError('Для ряда разностей задайте ARIMA(p, 0, q)')


def select_origins(
    no_fill: pd.DataFrame, config: TrainingConfig
) -> pd.DataFrame:
    """Выбирает первый доступный час для каждого интервала внутри train и test."""
    settings = config.classical
    positions = np.arange(len(no_fill))
    last_gap = np.maximum.accumulate(
        np.where(no_fill['current_temp'].isna(), positions, -1)
    )
    history_hours = positions - last_gap
    timestamps = no_fill.index
    test = timestamps > config.validation_end
    can_score = np.zeros(len(no_fill), dtype=bool)
    for day, target in enumerate(TARGET_COLUMNS, start=1):
        target_times = timestamps + pd.Timedelta(days=day)
        can_score |= no_fill[target].notna().to_numpy() & (
            test | (target_times <= config.validation_end)
        )
    eligible = (history_hours >= settings.min_history_hours) & can_score

    origins = pd.DataFrame(
        {
            'position': positions[eligible],
            'history_hours': history_hours[eligible],
            'split': np.where(test[eligible], 'test', 'train'),
            'bucket': timestamps[eligible].floor(
                f'{settings.origin_stride_hours}h'
            ),
        },
        index=timestamps[eligible],
    )
    return origins.drop_duplicates(['split', 'bucket'])


def load_city_series(dataset_dir: Path, version: str) -> pd.DataFrame:
    return pd.read_parquet(
        dataset_dir / f'{version}.parquet',
        columns=['city', 'ds', 'current_temp'],
    ).set_index(['city', 'ds'])


def classical_predictions(
    config: TrainingConfig, dataset_dir: Path, season: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Считает парные прогнозы на уровнях на общих часах для обеих версий."""
    validate_classical_settings(config.classical, season)
    no_fill = pd.read_parquet(
        dataset_dir / 'differenced_no_fill.parquet',
        columns=['city', 'ds', 'current_temp', *TARGET_COLUMNS],
    )
    if no_fill.empty:
        raise ValueError('Нет наблюдений для классических моделей')
    filled = load_city_series(dataset_dir, 'differenced_ffill')
    levels = {
        name: load_city_series(dataset_dir, version)
        for name, version in LEVEL_VERSIONS.items()
    }
    predictions: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    cities = []
    for city, frame in no_fill.groupby('city', sort=False):
        cities.append(city)
        frame = frame.set_index('ds')
        origins = select_origins(frame, config)
        LOGGER.info(
            'Классические модели, %s: %s часов прогноза', city, len(origins)
        )
        signals = {
            'differenced_no_fill': frame['current_temp'].to_numpy(),
            'differenced_ffill': filled.loc[city, 'current_temp']
            .reindex(frame.index)
            .to_numpy(),
        }
        anchors = {
            name: level.loc[city, 'current_temp']
            .reindex(frame.index)
            .to_numpy()
            for name, level in levels.items()
        }
        settings = config.classical
        for origin in origins.itertuples():
            timestamp, position, split = (
                origin.Index,
                origin.position,
                origin.split,
            )
            for name, signal in signals.items():
                length = settings.max_history_hours
                if name == 'differenced_no_fill':
                    length = min(length, origin.history_hours)
                history = signal[max(0, position - length + 1) : position + 1]
                anchor_window = anchors[name][position - season : position + 1]
                if not np.isfinite(history).all():
                    raise ValueError(
                        f'Пропуски в истории {name}, {city}, {timestamp}'
                    )
                paths = forecast_paths(
                    history,
                    anchor_window,
                    HOURS_PER_DAY * len(TARGET_COLUMNS),
                    season,
                    settings,
                )
                for model, count in paths.convergence_warnings.items():
                    if count:
                        warnings.append(
                            {
                                'dataset': name,
                                'city': city,
                                'ds': timestamp,
                                'model': model,
                                'warnings': count,
                            }
                        )
                for day, target in enumerate(TARGET_COLUMNS, start=1):
                    hours = HOURS_PER_DAY * day
                    target_time = timestamp + pd.Timedelta(hours=hours)
                    actual = frame[target].iloc[position]
                    if pd.isna(actual) or (
                        split == 'train'
                        and target_time > config.validation_end
                    ):
                        continue
                    predictions.append(
                        {
                            'dataset': name,
                            'split': split,
                            'city': city,
                            'ds': timestamp,
                            'target_ds': target_time,
                            'horizon_days': day,
                            'actual': actual,
                            **{
                                model: path[hours - 1]
                                for model, path in paths.temperatures.items()
                            },
                        }
                    )

    prediction_columns = [
        'dataset',
        'split',
        *PREDICTION_KEYS,
        'actual',
        *CLASSICAL_MODELS,
    ]
    warning_columns = ['dataset', 'city', 'ds', 'model', 'warnings']
    return (
        pd.DataFrame(predictions, columns=prediction_columns),
        pd.DataFrame(warnings, columns=warning_columns),
        cities,
    )


def score_classical(
    predictions: pd.DataFrame, cities: list[str]
) -> pd.DataFrame:
    grid = pd.MultiIndex.from_product(
        [
            range(1, len(TARGET_COLUMNS) + 1),
            ('train', 'test'),
            ['all', *cities],
            CLASSICAL_MODELS,
        ],
        names=METRIC_KEYS,
    ).to_frame(index=False)
    reports = []
    for variant in (*LEVEL_VERSIONS, *LEVEL_VERSIONS.values()):
        scores = []
        rows = predictions.loc[predictions['dataset'] == variant]
        for (split, day), group in rows.groupby(['split', 'horizon_days']):
            scores.extend(
                score_predictions(group, day, split, list(CLASSICAL_MODELS))
            )
        metrics = pd.DataFrame(scores, columns=METRIC_COLUMNS)
        reports.append(
            grid.merge(metrics, how='left', on=METRIC_KEYS).assign(
                dataset=variant
            )
        )
    return pd.concat(reports, ignore_index=True)


def save_classical_backtest(
    config: TrainingConfig,
    dataset_dir: Path,
    output_dir: Path,
    season: int,
    source: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions, warnings, cities = classical_predictions(
        config, dataset_dir, season
    )
    metrics = score_classical(predictions, cities).assign(source=source)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'test'):
        predictions.loc[predictions['split'] == split].to_csv(
            output_dir / f'predictions_{split}.csv', index=False
        )
    warnings.to_csv(output_dir / 'fit_warnings.csv', index=False)
    (output_dir / 'manifest.json').write_text(
        json.dumps(
            {
                'dataset_dir': str(dataset_dir.resolve()),
                'config': config.model_dump(mode='json'),
            },
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )
    temporary_metrics = output_dir / 'classical_metrics.tmp'
    metrics.to_csv(temporary_metrics, index=False)
    temporary_metrics.rename(output_dir / 'classical_metrics.csv')
    return metrics, predictions
