from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from src.classical import CLASSICAL_MODELS
from src.stationarity import (
    format_stationarity_tests,
    longest_complete_segment,
)
from src.train import TrainingConfig


def select_best_model(metrics: pd.DataFrame) -> tuple[str, str, float]:
    scores = metrics.loc[
        (metrics['split'] == 'test')
        & (metrics['city'] == 'all')
        & ~metrics['model'].isin(['persistence', 'climatology'])
        & (metrics['rows'] > 0)
        & metrics['mae'].notna(),
        ['dataset', 'model', 'mae', 'rows'],
    ].copy()
    if scores.empty:
        raise ValueError('В таблице нет тестового MAE для обученных моделей')
    scores['absolute_error'] = scores['mae'] * scores['rows']
    totals = scores.groupby(['dataset', 'model'])[
        ['absolute_error', 'rows']
    ].sum()
    weighted_mae = totals['absolute_error'] / totals['rows']
    dataset, model = weighted_mae.idxmin()
    return dataset, model, float(weighted_mae.loc[dataset, model])


def load_test_residuals(
    metrics_path: Path, dataset: str, model: str, horizon: int
) -> pd.DataFrame:
    run = metrics_path.parent
    if model in CLASSICAL_MODELS:
        directory = (
            run / 'classical'
            if metrics_path.name == 'comparison_metrics.csv'
            else run
        )
        forecasts = pd.read_csv(
            directory / 'predictions_test.csv', parse_dates=['target_ds']
        )
        forecasts = forecasts.loc[forecasts['dataset'] == dataset]
    else:
        paths = list((run / dataset).glob('*/predictions_test.csv'))
        if len(paths) != 1:
            raise ValueError(
                f'Для {dataset} нужен один файл predictions_test.csv в {run}'
            )
        forecasts = pd.read_csv(
            paths[0],
            parse_dates=['target_ds'],
            usecols=['city', 'target_ds', 'horizon_days', 'actual', model],
        )
    forecasts = forecasts.loc[forecasts['horizon_days'] == horizon].copy()
    if forecasts.empty:
        raise ValueError(
            f'Для {model} нет тестовых прогнозов на горизонт {horizon} дн.'
        )
    if forecasts.duplicated(['city', 'target_ds']).any():
        raise ValueError('В прогнозах повторяются пары city и target_ds')
    forecasts['residual'] = forecasts['actual'] - forecasts[model]
    if np.isinf(forecasts['residual']).any():
        raise ValueError(f'У {model} найдены бесконечные остатки')
    return forecasts[['city', 'target_ds', 'residual']]


def diagnose_best_model(metrics_path: Path, config: TrainingConfig) -> Figure:
    """Проверяет сохранённые ошибки лучшей модели по городам.

    Args:
        metrics_path: Таблица сравнения с тестовыми метриками по горизонтам.
        config: Горизонт диагностики и настройки тестов стационарности.

    Returns:
        Один рисунок с ACF, PACF, гистограммами и Q-Q графиками. ADF и KPSS
        выводятся рядом с описанием часового отрезка для каждого города.
    """
    dataset, model, mae = select_best_model(pd.read_csv(metrics_path))
    horizon = config.residual_horizon_days
    residuals = load_test_residuals(metrics_path, dataset, model, horizon)
    groups = list(residuals.groupby('city'))
    figure, axes = plt.subplots(
        len(groups),
        4,
        figsize=(19, 3.1 * len(groups)),
        squeeze=False,
        layout='constrained',
    )
    figure.suptitle(
        f'{model} | {dataset} | ошибки на test, горизонт {horizon} дн.'
    )
    print(
        f'{model} | {dataset} | MAE по всем горизонтам в общей таблице = {mae:.3f} °C'
    )
    print(
        'Остаток = факт − прогноз. Гистограмма и Q-Q используют все доступные ошибки.'
    )

    for row, (city, forecasts) in enumerate(groups):
        hourly = (
            forecasts.set_index('target_ds')['residual']
            .sort_index()
            .asfreq('h')
        )
        observed = hourly.dropna()
        segment = longest_complete_segment(hourly).tail(
            config.stationarity_max_hours
        )
        acf_axis, pacf_axis, histogram_axis, qq_axis = axes[row]
        acf_axis.set_title(f'{city} | ACF')
        pacf_axis.set_title('PACF')
        histogram_axis.set_title(f'Распределение | n = {len(observed)}')
        histogram_axis.hist(observed, bins='auto')
        histogram_axis.axvline(0, color='0.5', linestyle='--')
        histogram_axis.set_xlabel('Остаток, °C')
        histogram_axis.set_ylabel('Число остатков')
        qq_axis.set_title(f'Q-Q | n = {len(observed)}')
        if len(observed) >= 2 and observed.nunique() > 1:
            qqplot(observed, line='s', ax=qq_axis)
            qq_axis.set_xlabel('Квантили нормального распределения')
            qq_axis.set_ylabel('Остатки, °C')
        else:
            qq_axis.text(0.5, 0.5, 'Мало различных остатков', ha='center')

        print(
            f'{city} | непрерывный отрезок {len(segment)} ч из {len(observed)} остатков'
        )
        if (
            len(segment) < config.stationarity_min_hours
            or segment.nunique() < 2
        ):
            print(
                '  Для ACF, PACF, ADF и KPSS нужен достаточно длинный непостоянный ряд.'
            )
            for axis in (acf_axis, pacf_axis):
                axis.text(0.5, 0.5, 'Нет подходящего отрезка', ha='center')
            continue

        max_lags = len(segment) // 2 - 1
        lags = min(config.residual_max_lags, max_lags)
        plot_acf(
            segment,
            ax=acf_axis,
            lags=lags,
            zero=False,
            fft=True,
            bartlett_confint=False,
            title=f'{city} | ACF',
        )
        plot_pacf(segment, ax=pacf_axis, lags=lags, zero=False, title='PACF')
        acf_axis.set_xlabel('Лаг, ч')
        pacf_axis.set_xlabel('Лаг, ч')

        print(f'  {segment.index[0]} | {segment.index[-1]}')
        adf_lags = min(config.stationarity_adf_lags, max_lags - 1)
        print(format_stationarity_tests(segment, adf_lags=adf_lags))

    return figure
