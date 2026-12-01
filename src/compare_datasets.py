import argparse
import json
import logging
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from src.classical_backtest import (
    METRIC_COLUMNS,
    METRIC_KEYS,
    PREDICTION_KEYS,
    save_classical_backtest,
)
from src.features import LAGS
from src.stationarity import (
    StationarityResult,
    calculate_stationarity_tests,
    longest_complete_segment,
)
from src.train import (
    DEFAULT_CONFIG,
    TrainingConfig,
    load_config,
    run_training,
    score_predictions,
)
from src.training_data import (
    PERSISTENCE_COLUMN,
    TARGET_COLUMNS,
    DataSource,
    build_training_frame,
    load_observations,
    prepare_observations,
)

LOGGER = logging.getLogger(__name__)
DATASET_VARIANTS = {
    'differenced_no_fill': (True, False),
    'differenced_ffill': (True, True),
    'original_ffill': (False, True),
    'original_no_fill': (False, False),
}
LABEL_COLUMNS = ['city', 'ds', PERSISTENCE_COLUMN, *TARGET_COLUMNS]
STATIONARITY_COLUMNS = [
    'dataset',
    'city',
    'train_hours',
    'missing_hours',
    'tested_hours',
    'start',
    'end',
    'status',
    *(field.name for field in fields(StationarityResult)),
]


def summarize_stationarity(
    frame: pd.DataFrame, variant: str, config: TrainingConfig
) -> list[dict[str, object]]:
    """Считает тесты на непрерывном часовом отрезке train по каждому городу."""
    rows: list[dict[str, object]] = []
    for city, hours in frame[['city', 'ds', 'current_temp']].groupby(
        'city', sort=False
    ):
        training_hours = hours.loc[hours['ds'] <= config.train_end]
        temperature = training_hours.set_index('ds')['current_temp']
        segment = longest_complete_segment(temperature).tail(
            config.stationarity_max_hours
        )
        result = {
            'dataset': variant,
            'city': city,
            'train_hours': len(temperature),
            'missing_hours': int(temperature.isna().sum()),
            'tested_hours': len(segment),
            'start': segment.index.min(),
            'end': segment.index.max(),
        }
        if len(segment) < config.stationarity_min_hours:
            rows.append(
                {**result, 'status': 'слишком короткий непрерывный отрезок'}
            )
            continue
        if segment.nunique() < 2:
            rows.append({**result, 'status': 'постоянный ряд'})
            continue
        lags = min(config.stationarity_adf_lags, len(segment) // 2 - 2)
        tests = calculate_stationarity_tests(segment, adf_lags=lags)
        rows.append({**result, 'status': 'ok', **asdict(tests)})
    return rows


def export_datasets(config: TrainingConfig, source: DataSource) -> Path:
    """Выгружает четыре версии часовых признаков с одинаковыми таргетами."""
    raw = load_observations(source, config.xlsx_path, config.observations_csv)
    observations = prepare_observations(raw, source, config.xlsx_bounds)
    warmup = max(LAGS) + config.seasonal_period_hours + 1
    history_hours = observations.groupby('city')['ds'].agg(['min', 'max'])
    short = history_hours.index[
        history_hours['max'] - history_hours['min']
        < pd.Timedelta(hours=warmup)
    ]
    if len(short):
        raise ValueError(
            f'Нужны данные после первых {warmup} часов для городов: {list(short)}'
        )

    config.dataset_output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(
        mkdtemp(prefix=f'{source}-', dir=config.dataset_output_dir)
    )
    diagnostics: list[dict[str, object]] = []
    for name, (differentiate, fill_missing) in DATASET_VARIANTS.items():
        LOGGER.info('Датасет %s', name)
        features = build_training_frame(
            observations,
            fill_missing=fill_missing,
            seasonal_period_hours=config.seasonal_period_hours
            if differentiate
            else None,
        )
        diagnostics.extend(summarize_stationarity(features, name, config))
        # Одинаковый старт для всех вариантов, включая годовой лаг разностей.
        ready = features.loc[features.groupby('city').cumcount() >= warmup]
        ready.to_parquet(directory / f'{name}.parquet', index=False)

    pd.DataFrame(diagnostics, columns=STATIONARITY_COLUMNS).to_csv(
        directory / 'stationarity.csv', index=False
    )
    manifest = {
        'source': source,
        'seasonal_period_hours': config.seasonal_period_hours,
        'warmup_hours': warmup,
        'stationarity_train_end': config.train_end.isoformat(),
        'stationarity_min_hours': config.stationarity_min_hours,
        'stationarity_max_hours': config.stationarity_max_hours,
        'stationarity_adf_lags': config.stationarity_adf_lags,
    }
    (directory / 'manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8'
    )
    return directory


def validate_dataset_bundle(dataset_dir: Path) -> tuple[DataSource, int]:
    manifest = json.loads(
        (dataset_dir / 'manifest.json').read_text(encoding='utf-8')
    )
    source, season = manifest['source'], manifest['seasonal_period_hours']
    if (
        source not in ('db', 'xlsx')
        or not isinstance(season, int)
        or season < 2
    ):
        raise ValueError(
            'В manifest.json нужны исходный источник и сезон от двух часов'
        )
    reference: pd.DataFrame | None = None
    for variant in DATASET_VARIANTS:
        labels = pd.read_parquet(
            dataset_dir / f'{variant}.parquet', columns=LABEL_COLUMNS
        )
        if reference is None:
            reference = labels
        elif not labels.equals(reference):
            raise ValueError(
                f'В {variant} отличаются часы прогноза, таргеты или бейзлайн'
            )
    return source, season


def score_on_common_origins(
    run: Path, classical: pd.DataFrame, model_names: list[str]
) -> pd.DataFrame:
    template = pd.read_csv(run / 'metrics.csv', usecols=METRIC_KEYS)
    scores = []
    for split in ('train', 'test'):
        keys = classical.loc[classical['split'] == split, PREDICTION_KEYS]
        if keys.empty:
            continue
        predictions = pd.read_csv(
            run / f'predictions_{split}.csv', parse_dates=['ds', 'target_ds']
        )
        matched = keys.merge(
            predictions, on=PREDICTION_KEYS, validate='one_to_one'
        )
        if len(matched) != len(keys):
            raise ValueError(
                f'В {run} отсутствуют прогнозы на общих часах {split}'
            )
        for day, group in matched.groupby('horizon_days'):
            scores.extend(score_predictions(group, day, split, model_names))
    return template.merge(
        pd.DataFrame(scores, columns=METRIC_COLUMNS),
        how='left',
        on=METRIC_KEYS,
    )


def compare_datasets(config: TrainingConfig, dataset_dir: Path) -> Path:
    """Обучает модели на каждой версии и сохраняет метрики на общих часах."""
    source, season = validate_dataset_bundle(dataset_dir)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='comparison-', dir=config.output_dir))
    classical_metrics, classical_forecasts = save_classical_backtest(
        config, dataset_dir, directory / 'classical', season, source
    )
    shared = classical_forecasts.loc[
        classical_forecasts['dataset'] == 'differenced_no_fill'
    ]
    result_tables = [classical_metrics]
    model_names = [*config.models, 'persistence', 'climatology']
    for variant in DATASET_VARIANTS:
        LOGGER.info('Обучение на %s', variant)
        variant_config = config.model_copy(
            update={'output_dir': directory / variant, 'source': source}
        )
        run = run_training(
            variant_config, dataset_path=dataset_dir / f'{variant}.parquet'
        )
        metrics = score_on_common_origins(run, shared, model_names)
        result_tables.append(metrics.assign(dataset=variant, source=source))

    summary = pd.concat(result_tables, ignore_index=True)
    comparison_manifest = {'dataset_dir': str(dataset_dir.resolve())}
    (directory / 'manifest.json').write_text(
        json.dumps(comparison_manifest, indent=2) + '\n', encoding='utf-8'
    )
    summary_path = directory / 'comparison_metrics.csv'
    staging = directory / 'comparison_metrics.tmp'
    summary.to_csv(staging, index=False)
    staging.rename(summary_path)
    return summary_path


def run_classical_comparison(
    config: TrainingConfig, dataset_dir: Path
) -> Path:
    """Обучает классические модели и возвращает путь к таблице метрик."""
    source, season = validate_dataset_bundle(dataset_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='classical-', dir=config.output_dir))
    save_classical_backtest(config, dataset_dir, directory, season, source)
    return directory / 'classical_metrics.csv'


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Подготовка и сравнение четырёх версий датасета'
    )
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        '--source',
        choices=['db', 'xlsx'],
        help='Источник для подготовки датасетов',
    )
    modes.add_argument(
        '--train-datasets', type=Path, help='Каталог четырёх готовых датасетов'
    )
    modes.add_argument(
        '--classical-datasets',
        type=Path,
        help='Обучить только классические модели',
    )
    args = parser.parse_args()
    config = load_config(args.config)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.train_datasets is not None:
        result = compare_datasets(config, args.train_datasets)
    elif args.classical_datasets is not None:
        result = run_classical_comparison(config, args.classical_datasets)
    else:
        result = export_datasets(config, args.source or config.source)
    print(result.resolve(), flush=True)


if __name__ == '__main__':
    main()
