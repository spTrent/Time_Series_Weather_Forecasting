import numpy as np
import pandas as pd

from src.stationarity import format_stationarity_tests


def test_stationarity_tests_print_in_order_with_kpss_p_value_bounds() -> None:
    noise = np.random.default_rng(42).normal(size=500)

    for values, p_value_bound in (
        (noise, 'p-value > 0.1'),
        (np.arange(len(noise)) + noise, 'p-value < 0.01'),
    ):
        first, second = format_stationarity_tests(
            pd.Series(values)
        ).splitlines()
        assert first.startswith('  ADF  | статистика =')
        assert 'p-value = ' in first
        assert second.startswith('  KPSS | статистика =')
        assert p_value_bound in second
