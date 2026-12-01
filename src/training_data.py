import logging
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.domain.cities import CITY_COORDS
from src.features import (
    HOURS_PER_DAY,
    WEATHER_COLUMNS,
    align_hourly_grid,
    build_ts_features,
)

DataSource = Literal['db', 'xlsx']
LOGGER = logging.getLogger(__name__)
TARGET_COLUMNS = tuple(f'target_plus_{day}d' for day in range(1, 8))
OBSERVATION_COLUMNS = ('city', 'ds', *WEATHER_COLUMNS)
PERSISTENCE_COLUMN = 'last_observed_temperature'
CITY_CORRECTIONS = {
    'Счи': 'Сочи',
    'Соч': 'Сочи',
    'Мосва': 'Москва',
    'Сычи': 'Сочи',
    'ГЕЛЕНДЖИК': 'Геленджик',
    'Благовещенс': 'Благовещенск',
    'геленджик': 'Геленджик',
    'Благовещенскк': 'Благовещенск',
    'БЛАГОВЕЩЕНСК': 'Благовещенск',
    'Геленджикк': 'Геленджик',
    'Геленджи': 'Геленджик',
    'благовещенск': 'Благовещенск',
}
WEATHER_CODES = {'солнечно': 0, 'пасмурно': 3, 'дождь': 61, 'снег': 71}
XLSX_MISSING_MARKERS = {
    'NAN',
    '---',
    '?',
    'нет данных',
    'ливень',
    'морось',
    'сухо',
    'жарко',
    'холодно',
    'нормально',
    'ветрено',
    'шторм',
    'гроза',
    'туман',
    'тихо',
}


def load_observations(
    source: DataSource, xlsx_path: Path, observations_csv: Path | None = None
) -> pd.DataFrame:
    if observations_csv is not None:
        return pd.read_csv(observations_csv)
    if source == 'xlsx':
        sheets = pd.read_excel(xlsx_path, sheet_name=['1', '2', '3'])
        return pd.concat(sheets.values(), ignore_index=True)

    from src.repositories.config import get_engine

    engine = get_engine()
    try:
        return pd.read_sql(
            'SELECT * FROM weather_hourly ORDER BY city, ds', engine
        )
    finally:
        engine.dispose()


def decode_excel_text(value: object) -> object:
    if isinstance(value, str):
        try:
            return value.encode('latin1').decode('cp1251')
        except UnicodeError:
            return value
    return value


def prepare_observations(
    raw_weather: pd.DataFrame,
    source: DataSource,
    xlsx_bounds: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Приводит исходные наблюдения к формату часового ряда.

    Args:
        raw_weather: Данные из исходного Excel или таблицы наблюдений.
        source: Источник наблюдений.
        xlsx_bounds: Допустимые диапазоны чисел в исходном Excel.

    Returns:
        Наблюдения с числовыми значениями и исходными пропусками.

    Raises:
        ValueError: Некорректная схема, город, время или числовое значение.
    """
    missing = sorted(set(OBSERVATION_COLUMNS).difference(raw_weather.columns))
    if missing:
        raise ValueError(f'Нет обязательных колонок: {", ".join(missing)}')
    weather = raw_weather.loc[:, list(OBSERVATION_COLUMNS)].copy()
    weather['ds'] = pd.to_datetime(weather['ds'], errors='raise')

    if source == 'xlsx':
        weather['city'] = (
            weather['city'].map(decode_excel_text).replace(CITY_CORRECTIONS)
        )
        missing_key = weather[['city', 'ds']].isna().any(axis=1)
        LOGGER.info('Excel: строк без города или часа: %s', missing_key.sum())
        weather = weather.loc[~missing_key].copy()
        duplicate_key = weather.duplicated(['city', 'ds'])
        LOGGER.info(
            'Excel: повторных строк для того же часа: %s', duplicate_key.sum()
        )
        weather = weather.loc[~duplicate_key].copy()

    for column in ('city', 'ds'):
        if weather[column].isna().any():
            raise ValueError(f'Колонка {column} содержит пропуски')
    if weather.empty:
        raise ValueError('Нет исходных наблюдений')
    unknown_cities = sorted(set(weather['city']).difference(CITY_COORDS))
    if unknown_cities:
        raise ValueError(
            f'Неизвестные города в колонке city: {unknown_cities}'
        )
    timestamps = weather['ds']
    if (
        timestamps.dt.tz is not None
        or (timestamps.dt.floor('h') != timestamps).any()
    ):
        raise ValueError(
            'Колонка ds должна содержать местные метки начала часа'
        )
    if weather.duplicated(['city', 'ds']).any():
        raise ValueError('Найдены повторяющиеся пары city и ds')

    for column in WEATHER_COLUMNS:
        values = weather[column]
        if source == 'xlsx':
            if values.dtype == object or pd.api.types.is_string_dtype(values):
                values = values.map(decode_excel_text)
                values = values.mask(values.isin(XLSX_MISSING_MARKERS))
                if column == 'weathercode':
                    values = values.replace(WEATHER_CODES)
        numeric = pd.to_numeric(values, errors='coerce')
        invalid = (numeric.isna() & values.notna()) | np.isinf(numeric)
        if invalid.any():
            examples = values[invalid].unique()[:5].tolist()
            raise ValueError(
                f'Некорректные значения в колонке {column}: {examples}'
            )
        if source == 'xlsx' and column in xlsx_bounds:
            outside = numeric.notna() & ~numeric.between(*xlsx_bounds[column])
            if outside.any():
                LOGGER.info(
                    'Excel: %s вне диапазона: %s', column, outside.sum()
                )
                numeric = numeric.mask(outside)
        weather[column] = numeric.astype('float64')
    return weather.sort_values(['city', 'ds'], ignore_index=True)


def build_training_frame(
    observations: pd.DataFrame,
    *,
    fill_missing: bool = True,
    seasonal_period_hours: int | None = None,
) -> pd.DataFrame:
    """Формирует признаки на час t и семь наблюдаемых температур после t.

    Args:
        observations: Проверенные исходные наблюдения по городам.
        fill_missing: Заполнять пропуски до расчёта признаков.
        seasonal_period_hours: Период для сезонной разности температуры.
            Если задан, за сезонной разностью считается обычная разность.

    Returns:
        Строки с часовыми признаками и таргетами на t + 24, ..., t + 168.
        Если в целевой час замера нет, соответствующий таргет пустой.

    Raises:
        ValueError: Сезонный период короче двух часов.
    """
    if seasonal_period_hours is not None and seasonal_period_hours < 2:
        raise ValueError('Сезонный период должен быть не меньше двух часов')
    city_frames = []
    for city, history in observations.groupby('city', sort=False):
        hourly = align_hourly_grid(history, fill_missing=fill_missing)
        actual = history.set_index('ds')['temperature_2m'].reindex(
            hourly['ds']
        )
        if seasonal_period_hours is not None:
            temperature = hourly['temperature_2m']
            hourly['temperature_2m'] = temperature.diff(
                seasonal_period_hours
            ).diff()
        features = build_ts_features(hourly)
        features['city'] = city
        features[PERSISTENCE_COLUMN] = actual.ffill().to_numpy()
        for day, target in enumerate(TARGET_COLUMNS, start=1):
            features[target] = actual.shift(-HOURS_PER_DAY * day).to_numpy()
        city_frames.append(features)
    return pd.concat(city_frames, ignore_index=True)


def split_by_horizon(
    frame: pd.DataFrame,
    day: int,
    train_end: datetime,
    validation_end: datetime,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разбивает строки горизонта по часу прогноза и часу таргета.

    Args:
        frame: Часовые признаки и таргеты.
        day: Горизонт прогноза в сутках.
        train_end: Последний час наблюдений для подбора на train.
        validation_end: Последний час наблюдений для подбора и финального обучения.

    Returns:
        Train и validation для подбора, объединённый период для финального
        обучения, test. Все с колонкой target_ds.

    Raises:
        ValueError: Некорректный горизонт или пустая выборка.
    """
    if not 1 <= day <= len(TARGET_COLUMNS):
        raise ValueError(f'Некорректный горизонт: {day}')

    target_column = TARGET_COLUMNS[day - 1]
    samples = frame.dropna(subset=[target_column]).copy()
    samples['target_ds'] = samples['ds'] + pd.Timedelta(
        hours=HOURS_PER_DAY * day
    )
    origin = samples['ds']
    target_time = samples['target_ds']
    train = samples.loc[target_time <= train_end]
    validation = samples.loc[
        (origin > train_end) & (target_time <= validation_end)
    ]
    development = samples.loc[target_time <= validation_end]
    test = samples.loc[origin > validation_end]
    for name, split in (
        ('train', train),
        ('validation', validation),
        ('test', test),
    ):
        if split.empty:
            raise ValueError(f'Пустая выборка {name} для горизонта {day} дн.')
    return train, validation, development, test
