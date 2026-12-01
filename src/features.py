import numpy as np
import pandas as pd

HOURS_PER_DAY = 24
DAYS_PER_YEAR = 365
LAGS = [1, 2, 3, HOURS_PER_DAY, HOURS_PER_DAY * DAYS_PER_YEAR]
CITY_TEMPERATURE_MEAN = 'city_temperature_mean'

WEATHER_COLUMNS = (
    'temperature_2m',
    'relative_humidity_2m',
    'precipitation',
    'rain',
    'snowfall',
    'weathercode',
    'wind_speed_10m',
    'surface_pressure',
)


def add_cyclical_features(
    frame: pd.DataFrame, source: pd.Series, period: float, name: str
) -> None:
    angle = source * (2 * np.pi / period)
    frame[f'{name}_sin'] = np.sin(angle)
    frame[f'{name}_cos'] = np.cos(angle)


def align_hourly_grid(
    city_df: pd.DataFrame, *, fill_missing: bool = True
) -> pd.DataFrame:
    """Строит часовую сетку для ряда одного города.

    Args:
        city_df: Наблюдения одного города с колонкой ds.
        fill_missing: Заполнять пропуски прошлыми наблюдениями.

    Returns:
        Часовой ряд и накопленное среднее по фактическим температурам города.
        Пропуски до первого наблюдения остаются пустыми.

    Raises:
        ValueError: Нет нужных колонок или метки времени некорректны.
    """
    missing_columns = sorted(
        {'ds', *WEATHER_COLUMNS}.difference(city_df.columns)
    )
    if missing_columns:
        raise ValueError(
            f'Нет обязательных колонок: {", ".join(missing_columns)}'
        )
    if 'city' in city_df and city_df['city'].nunique() > 1:
        raise ValueError('Часовая сетка строится для одного города')

    city_df = city_df.copy()
    city_df['ds'] = pd.to_datetime(city_df['ds'])
    timestamps = city_df['ds']
    if (
        timestamps.isna().any()
        or (timestamps.dt.floor('h') != timestamps).any()
    ):
        raise ValueError('Колонка ds должна содержать метки начала часа')
    if timestamps.duplicated().any():
        raise ValueError('Колонка ds содержит повторяющиеся часы')

    hourly = city_df.sort_values('ds').set_index('ds').asfreq('h')
    hourly[CITY_TEMPERATURE_MEAN] = hourly['temperature_2m'].expanding().mean()
    if fill_missing:
        hourly[list(WEATHER_COLUMNS)] = hourly[list(WEATHER_COLUMNS)].ffill()
    return hourly.reset_index()


def build_ts_features(city_df: pd.DataFrame) -> pd.DataFrame:
    """Считает признаки одного города по данным до часа ds включительно.

    Args:
        city_df: Наблюдения на равномерной часовой сетке по возрастанию ds.

    Returns:
        Исходные колонки и признаки для обучения и прогноза.
    """
    city_df = city_df.copy()

    for lag in LAGS:
        city_df[f'lag_{lag}'] = city_df['temperature_2m'].shift(lag)

    add_cyclical_features(city_df, city_df['ds'].dt.month, 12, 'month')
    add_cyclical_features(
        city_df, city_df['ds'].dt.day_of_year, 365.25, 'day_of_year'
    )
    add_cyclical_features(
        city_df, city_df['ds'].dt.hour, HOURS_PER_DAY, 'hour'
    )

    city_df['diff_1_hour'] = city_df['lag_1'] - city_df['lag_2']
    city_df['diff_1_day'] = city_df['lag_1'] - city_df[f'lag_{HOURS_PER_DAY}']
    city_df['press_lag_3'] = city_df['surface_pressure'].shift(3)
    city_df['press_diff_3h'] = (
        city_df['surface_pressure'] - city_df['press_lag_3']
    )

    city_df['precip_sum_24h'] = (
        city_df['precipitation'].shift(1).rolling(window=24).sum()
    )
    city_df['wind_mean_3h'] = (
        city_df['wind_speed_10m'].shift(1).rolling(window=3).mean()
    )

    for w in (3, 24):
        roll = city_df['temperature_2m'].shift(1).rolling(window=w)
        city_df[f'roll_mean_{w}h'] = roll.mean()
        city_df[f'roll_std_{w}h'] = roll.std()
        city_df[f'roll_max_{w}h'] = roll.max()
        city_df[f'roll_min_{w}h'] = roll.min()

    city_df['current_temp'] = city_df['temperature_2m']
    return city_df
