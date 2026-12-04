import numpy as np
import pandas as pd

from src.eda import (
    categorical_summary, class_balance, high_corr_pairs, iqr_outliers,
    structure_summary, target_correlation,
)


def make_df():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'unit_id': np.repeat([1, 2], 10),
                       'cycle': np.tile(np.arange(1, 11), 2)})
    df['a'] = rng.normal(size=20)
    df['b'] = 2 * df['a'] + 1          # линейно зависимый с a
    df['c'] = rng.normal(size=20)
    df['target'] = (df['cycle'] > 7).astype(int)
    return df


def test_structure_summary_counts():
    s = structure_summary(make_df())
    assert s['rows'] == 20
    assert s['engines'] == 2
    assert s['nulls_total'] == 0
    assert s['duplicate_keys'] == 0
    assert s['max_cycle_per_engine']['max'] == 10


def test_high_corr_finds_linear_pair():
    df = make_df()
    pairs = high_corr_pairs(df[['a', 'b', 'c']].corr(), thr=0.95)
    assert list(zip(pairs['feature_1'], pairs['feature_2'])) == [('a', 'b')]


def test_target_correlation_sorted_by_abs():
    df = make_df()
    df['x'] = df['target'] * 5.0 + 0.01 * df['c']   # почти идеально связан с target
    r = target_correlation(df, ['a', 'x'])
    assert r.index[0] == 'x'


def test_iqr_detects_spike():
    df = pd.DataFrame({'v': [1.0] * 19 + [100.0]})
    out = iqr_outliers(df, ['v'])
    assert out.loc['v', 'n_outliers'] == 1


def test_class_balance_counts():
    df = make_df()
    b = class_balance(df)
    assert b['rows_positive'] == int(df['target'].sum())
    assert b['engines_with_positive'] == 2
    assert b['engines_total'] == 2


def test_categorical_summary_reports_none():
    assert categorical_summary(make_df())['columns'] == []