from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def make_history(
    city: str = 'Москва', hours: int = 24 * 400, end: datetime | None = None
) -> pd.DataFrame:
    if end is None:
        end = datetime.now().replace(minute=0, second=0, microsecond=0)
    idx = pd.date_range(end - timedelta(hours=hours - 1), end, freq='h')
    n = len(idx)
    return pd.DataFrame(
        {
            'city': city,
            'ds': idx,
            'temperature_2m': 15 + 5 * np.sin(np.arange(n) * 2 * np.pi / 24),
            'relative_humidity_2m': 60.0,
            'precipitation': 0.0,
            'rain': 0.0,
            'snowfall': 0.0,
            'weathercode': 1,
            'wind_speed_10m': 3.0,
            'surface_pressure': 1010.0,
        }
    )


class FakeWeatherRepo:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def load_archive(
        self, city: str, start_time: datetime | None, end_time: datetime
    ) -> pd.DataFrame:
        history = self._df
        mask = history['city'].eq(city) & history['ds'].le(end_time)
        if start_time is not None:
            mask &= history['ds'].ge(start_time)
        return history.loc[mask].copy()

    def upsert(self, df: pd.DataFrame) -> int:
        return len(df)


class FakeModelsRepo:
    feature_columns = ['current_temp', 'lag_8760', 'city_Москва', 'city_Сочи']
    models_count = 7

    def predict(self, day: int, data: pd.DataFrame) -> float:
        return 20.0 + day
