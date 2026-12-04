import pandas as pd
import pytest

from src.feature_store.etl import check_store_matches, max_feature_diff
from src.feature_store.online import online_key


def frame(values):
    return pd.DataFrame({'unit_id': [1, 1, 2], 'cycle': [1, 2, 1], 'f': values})


def test_max_diff_zero_for_equal_frames():
    worst, _ = max_feature_diff(frame([1.0, 2.0, 3.0]), frame([1.0, 2.0, 3.0]), ['f'])
    assert worst == 0.0


def test_max_diff_finds_largest_gap():
    worst, per = max_feature_diff(frame([1.0, 2.0, 3.0]), frame([1.0, 2.5, 3.0]), ['f'])
    assert abs(worst - 0.5) < 1e-12
    assert abs(per['f'] - 0.5) < 1e-12


def test_missing_row_raises():
    store = frame([1.0, 2.0, 3.0]).iloc[:2]
    with pytest.raises(ValueError, match='совпало'):
        max_feature_diff(store, frame([1.0, 2.0, 3.0]), ['f'])


def test_check_raises_on_mismatch():
    with pytest.raises(ValueError, match='расхождение'):
        check_store_matches(frame([1.0, 2.0, 3.0]), frame([1.0, 2.5, 3.0]), ['f'])


def test_check_passes_within_tolerance():
    assert check_store_matches(frame([1.0, 2.0, 3.0]), frame([1.0, 2.0 + 1e-12, 3.0]), ['f']) < 1e-9


def test_online_key_contains_dataset_and_id():
    assert online_key('test_fd001', 7) == 'feature:test_fd001:7'
    assert online_key('train_fd001', '7') == 'feature:train_fd001:7'
