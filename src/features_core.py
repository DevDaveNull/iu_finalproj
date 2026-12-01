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

def window_features_last(df, sensors, windows=WINDOWS):
    """Признаки только для последнего цикла. Векторно, без groupby и lambda.
    """
    df = df.sort_values('cycle')
    need = max(windows) + 1
    if len(df) < need:
        raise ValueError(f'нужно не меньше {need} циклов истории')
    tail = df.iloc[-need:]
    last_row = tail.iloc[-1]
    out = {}
    for s in sensors:
        x = tail[s].to_numpy(dtype=float)
        for w in windows:
            win = x[-w:]
            out[f'{s}_mean_{w}'] = win.mean()
            out[f'{s}_std_{w}'] = win.std(ddof=1) if w >= 2 else 0.0
            out[f'{s}_delta_{w}'] = x[-1] - x[-1 - w]
    for c in tail.columns:
        if c in sensors or c.startswith('op_setting_'):
            out[c] = float(last_row[c])
    return pd.Series(out)