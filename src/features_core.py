"""Общая логика признаков используется и при обучении (build_features.py), и в API.
"""
import pandas as pd

WINDOWS = (5, 10)


def window_features(df, sensors):
    """Среднее, std и изменение за окно для каждого датчика. Окна считаются назад."""
    df = df.sort_values(['unit_id', 'cycle']).copy()
    g = df.groupby('unit_id')
    new = {}
    for s in sensors:
        for w in WINDOWS:
            new[f'{s}_mean_{w}'] = g[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
            new[f'{s}_std_{w}'] = g[s].transform(lambda x: x.rolling(w, min_periods=2).std()).fillna(0.0)
            new[f'{s}_delta_{w}'] = g[s].transform(lambda x: x - x.shift(w)).fillna(0.0)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)