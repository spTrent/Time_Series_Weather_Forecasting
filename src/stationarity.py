from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss


@dataclass(frozen=True)
class StationarityResult:
    adf_statistic: float
    adf_p: float
    adf_lags: int
    adf_rejects_unit_root: bool
    kpss_statistic: float
    kpss_p: float
    kpss_p_bound: str
    kpss_lags: int
    kpss_rejects_stationarity: bool


def calculate_stationarity_tests(
    temperature: pd.Series, *, adf_lags: int | None = None
) -> StationarityResult:
    adf_statistic, adf_p, used_lags, _, adf_critical, *_ = adfuller(
        temperature,
        maxlag=adf_lags,
        autolag='AIC' if adf_lags is None else None,
        result_object=False,
    )
    with catch_warnings():
        # За пределами таблицы KPSS выводим границу p-value.
        simplefilter('ignore', InterpolationWarning)
        kpss_statistic, kpss_p, kpss_lags, kpss_critical = kpss(
            temperature, result_object=False
        )

    if kpss_statistic > kpss_critical['1%']:
        p_bound = '<'
    elif kpss_statistic < kpss_critical['10%']:
        p_bound = '>'
    else:
        p_bound = '='

    return StationarityResult(
        adf_statistic=adf_statistic,
        adf_p=adf_p,
        adf_lags=used_lags,
        adf_rejects_unit_root=bool(adf_statistic <= adf_critical['5%']),
        kpss_statistic=kpss_statistic,
        kpss_p=kpss_p,
        kpss_p_bound=p_bound,
        kpss_lags=kpss_lags,
        kpss_rejects_stationarity=bool(kpss_statistic >= kpss_critical['5%']),
    )


def longest_complete_segment(series: pd.Series) -> pd.Series:
    present = series.dropna()
    if present.empty:
        return present
    segments = present.groupby(series.isna().cumsum(), sort=False)
    return segments.get_group(segments.size().idxmax())


def format_stationarity_tests(
    temperature: pd.Series, *, adf_lags: int | None = None
) -> str:
    result = calculate_stationarity_tests(temperature, adf_lags=adf_lags)
    adf_conclusion = (
        'единичный корень отвергнут'
        if result.adf_rejects_unit_root
        else 'единичный корень не отвергнут'
    )
    kpss_conclusion = (
        'стационарность отвергнута'
        if result.kpss_rejects_stationarity
        else 'стационарность не отвергнута'
    )
    return (
        f'  ADF  | статистика = {result.adf_statistic:.4f} | p-value = {result.adf_p:.4g}'
        f' | {adf_conclusion} на уровне 5%\n'
        f'  KPSS | статистика = {result.kpss_statistic:.4f} | '
        f'p-value {result.kpss_p_bound} {result.kpss_p:.4g}'
        f' | {kpss_conclusion} на уровне 5%'
    )
