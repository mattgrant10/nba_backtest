"""A test window includes its first day and excludes the following boundary."""
import pandas as pd
import pytest

from src.backtest.splits import TimeSplitConfig, expanding_window_splits, time_based_splits


@pytest.mark.parametrize("split", [time_based_splits, expanding_window_splits])
def test_last_day_and_original_indices(split):
    games = pd.DataFrame({"game_date": ["2025-01-03", "2025-01-01", "2025-01-02", "2025-01-03"]},
                         index=pd.Index([45, 30, 40, 50], name="row_id"))
    cfg = TimeSplitConfig(train_window_days=2, test_window_days=1, min_train_size=2)
    (train, test), = split(games, cfg)
    assert train.tolist() == [30, 40]
    assert test.tolist() == [45, 50]
    assert list(split(games.iloc[:0], cfg)) == []


def test_non_advancing_window_is_rejected():
    with pytest.raises(ValueError, match="step_days"):
        TimeSplitConfig(step_days=0)
