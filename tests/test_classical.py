from datetime import datetime

import numpy as np
import pandas as pd

from src.classical import invert_differencing
from src.classical_backtest import select_origins
from src.train import DEFAULT_CONFIG, load_config
from src.training_data import TARGET_COLUMNS


def test_inversion_recovers_levels_across_multiple_seasons() -> None:
    season = 24
    hours = np.arange(230)
    temperatures = pd.Series(2 * np.cos(hours / 8) + (hours / 40) ** 2)
    origin = 60
    changes = temperatures.diff(season).diff().iloc[origin + 1 :].to_numpy()
    anchors = temperatures.iloc[origin - season : origin + 1].to_numpy()
    restored = invert_differencing(changes, anchors, season)
    np.testing.assert_allclose(restored, temperatures.iloc[origin + 1 :])


def test_origin_does_not_bridge_a_gap_in_differenced_history() -> None:
    index = pd.date_range('2025-01-01', periods=310, freq='h', name='ds')
    frame = pd.DataFrame({'current_temp': np.ones(len(index))}, index=index)
    frame.loc[:, list(TARGET_COLUMNS)] = 2.0
    frame.loc[index[121], 'current_temp'] = np.nan
    config = load_config(DEFAULT_CONFIG).model_copy(
        update={'validation_end': datetime(2024, 12, 31)}
    )
    config.classical.origin_stride_hours = 24
    origins = select_origins(frame, config)
    assert index[95] in origins.index
    assert origins.index.intersection(index[121:217]).empty
    assert index[217] in origins.index
