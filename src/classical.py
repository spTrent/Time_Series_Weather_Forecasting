from collections import deque
from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import (
    ExponentialSmoothing,
    Holt,
    SimpleExpSmoothing,
)
from statsmodels.tsa.seasonal import MSTL

CLASSICAL_MODELS = (
    'seasonal_naive',
    'ses',
    'holt',
    'holt_winters',
    'ets',
    'mstl_ses',
    'arima',
)


class ClassicalConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    min_history_hours: int = Field(default=96, ge=2)
    max_history_hours: int = Field(default=168, ge=2)
    origin_stride_hours: int = Field(default=336, ge=1)
    mstl_periods_hours: tuple[int, int] = (12, 24)
    arima_order: tuple[int, int, int] = (1, 0, 1)
    max_iterations: int = Field(default=60, ge=1)


@dataclass
class ForecastPaths:
    temperatures: dict[str, np.ndarray]
    convergence_warnings: dict[str, int]


def invert_differencing(
    changes: np.ndarray, anchors: np.ndarray, seasonal_period: int
) -> np.ndarray:
    """Восстанавливает температуру по прогнозу разностей и истории до часа t.

    Args:
        changes: Прогноз обычных разностей сезонной разности, начиная с t+1.
        anchors: Температуры в часах от t-сезон до t включительно.
        seasonal_period: Длина сезона в часах.

    Returns:
        Прогноз температуры в градусах Цельсия для каждого часа.

    Raises:
        ValueError: Некорректное окно исходных температур.
    """
    if len(anchors) != seasonal_period + 1 or not np.isfinite(anchors).all():
        raise ValueError(
            'Для обратного преобразования нужны температуры за сезон + 1 час'
        )
    previous_season = deque(anchors[1:])
    seasonal_difference = anchors[-1] - anchors[0]
    forecast = np.empty(len(changes))
    for index, change in enumerate(changes):
        seasonal_difference += change
        next_value = previous_season.popleft() + seasonal_difference
        previous_season.append(next_value)
        forecast[index] = next_value
    return forecast


def forecast_mstl(
    history: np.ndarray, periods: tuple[int, int], steps: int
) -> np.ndarray:
    components = MSTL(pd.Series(history), periods=periods).fit().seasonal
    adjusted = history - components.sum(axis=1).to_numpy()
    base = (
        SimpleExpSmoothing(adjusted, initialization_method='estimated')
        .fit(use_brute=False)
        .forecast(steps)
    )
    for period in periods:
        cycle = components[f'seasonal_{period}'].iloc[-period:].to_numpy()
        base += np.resize(cycle, steps)
    return np.asarray(base)


def forecast_differences(
    name: str,
    history: np.ndarray,
    steps: int,
    season: int,
    settings: ClassicalConfig,
) -> np.ndarray:
    options = {'options': {'maxiter': settings.max_iterations}}
    match name:
        case 'seasonal_naive':
            return np.resize(history[-season:], steps)
        case 'ses':
            model = SimpleExpSmoothing(
                history, initialization_method='estimated'
            ).fit(use_brute=False, minimize_kwargs=options)
        case 'holt':
            model = Holt(history, initialization_method='estimated').fit(
                use_brute=False, minimize_kwargs=options
            )
        case 'holt_winters':
            model = ExponentialSmoothing(
                history, trend='add', seasonal='add', seasonal_periods=season
            ).fit(use_brute=False, minimize_kwargs=options)
        case 'ets':
            model = ETSModel(
                history, error='add', trend='add', damped_trend=True
            ).fit(maxiter=settings.max_iterations, disp=False)
        case 'mstl_ses':
            return forecast_mstl(history, settings.mstl_periods_hours, steps)
        case 'arima':
            model = ARIMA(history, order=settings.arima_order).fit(
                method_kwargs={'maxiter': settings.max_iterations}
            )
        case _:
            raise ValueError(f'Неизвестная классическая модель: {name}')
    return np.asarray(model.forecast(steps))


def forecast_paths(
    history: np.ndarray,
    anchors: np.ndarray,
    steps: int,
    season: int,
    settings: ClassicalConfig,
) -> ForecastPaths:
    forecasts = {}
    warning_counts = {}
    for name in CLASSICAL_MODELS:
        with catch_warnings(record=True) as captured:
            simplefilter('always', ConvergenceWarning)
            differences = forecast_differences(
                name, history, steps, season, settings
            )
        warning_counts[name] = sum(
            issubclass(warning.category, ConvergenceWarning)
            for warning in captured
        )
        path = invert_differencing(differences, anchors, season)
        if not np.isfinite(path).all():
            raise ValueError(f'{name} выдала неконечный прогноз температуры')
        forecasts[name] = path
    return ForecastPaths(forecasts, warning_counts)
