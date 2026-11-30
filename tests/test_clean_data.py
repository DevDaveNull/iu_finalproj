import numpy as np
import pandas as pd
import pytest

from src.clean_data import check_consecutive, check_values, find_quasi_constant, clean_split, FEATURE_COLS


def make_engine(unit_id, cycles):
    rows = []
    for c in cycles:
        row = {'unit_id': unit_id, 'cycle': c}
        row.update({col: 1.0 for col in FEATURE_COLS})
        rows.append(row)
    return pd.DataFrame(rows)


def test_consecutive_ok():
    df = make_engine(1, [1, 2, 3])
    check_consecutive(df)  # не должно падать


def test_consecutive_gap_raises():
    df = make_engine(1, [1, 2, 4])
    with pytest.raises(ValueError):
        check_consecutive(df)


def test_consecutive_must_start_at_one():
    df = make_engine(1, [2, 3, 4])
    with pytest.raises(ValueError):
        check_consecutive(df)


def test_check_values_rejects_nan():
    df = make_engine(1, [1, 2])
    df.loc[0, FEATURE_COLS[0]] = np.nan
    with pytest.raises(ValueError):
        check_values(df)


def test_clean_split_removes_duplicates():
    df = make_engine(1, [1, 2, 2, 3])
    out, stats = clean_split(df)
    assert stats['duplicates_removed'] == 1
    assert len(out) == 3


def test_quasi_constant_detected():
    df = pd.DataFrame({'a': [1.0] * 96 + [2.0] * 4, 'b': range(100)})
    quasi, share = find_quasi_constant(df, ['a', 'b'], threshold=0.95)
    assert quasi == ['a']