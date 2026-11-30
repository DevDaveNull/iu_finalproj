import pandas as pd

from src.features_core import window_features


def make_df(values):
    n = len(values)
    return pd.DataFrame({'unit_id': [1] * n, 'cycle': range(1, n + 1), 'sensor_x': values})


def test_mean_and_delta_known_values():
    out = window_features(make_df([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), ['sensor_x'])
    row = out[out['cycle'] == 6].iloc[0]
    assert row['sensor_x_mean_5'] == 4.0    # (2+3+4+5+6)/5
    assert row['sensor_x_delta_5'] == 5.0   # 6 - значение цикла 1


def test_no_leakage_from_future_cycles():
    base = make_df([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    changed = base.copy()
    changed.loc[changed['cycle'] > 4, 'sensor_x'] = 999.0
    a = window_features(base, ['sensor_x'])
    b = window_features(changed, ['sensor_x'])
    feat_cols = [c for c in a.columns if c.startswith('sensor_x_')]
    early = a['cycle'] <= 4
    pd.testing.assert_frame_equal(
        a.loc[early, feat_cols].reset_index(drop=True),
        b.loc[early, feat_cols].reset_index(drop=True),
    )