"""Слой features. Запись в схему features."""
import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from src.features_core import window_features

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)

HORIZON = 7          # циклов, 1 цикл = 1 день (см. 01_requirements.md, п. 1.4)
WINDOWS = (5, 10)
KEY = ['unit_id', 'cycle']
NON_FEATURES = ['unit_id', 'cycle', 'rul', 'target']


def add_targets_train(df):
    """В train двигатели работают до отказа: последний цикл = момент отказа."""
    df = df.copy()
    df['rul'] = df.groupby('unit_id')['cycle'].transform('max') - df['cycle']
    df['target'] = (df['rul'] <= HORIZON).astype(int)
    return df


def add_targets_test(df, rul_series):
    """В test траектории обрезаны: истинный RUL последнего цикла берётся из файла RUL."""
    df = df.copy()
    last_cycle = df.groupby('unit_id')['cycle'].transform('max')
    df['rul'] = df['unit_id'].map(rul_series) + (last_cycle - df['cycle'])
    df['target'] = (df['rul'] <= HORIZON).astype(int)
    return df

"""
def add_window_features(df, sensors):
    """Окна считаются назад: среднее, стандартное отклонение и изменение за окно."""
    df = df.sort_values(KEY).copy()
    grouped = df.groupby('unit_id')
    new = {}
    for s in sensors:
        for w in WINDOWS:
            new[f'{s}_mean_{w}'] = grouped[s].transform(
                lambda x: x.rolling(w, min_periods=1).mean())
            new[f'{s}_std_{w}'] = grouped[s].transform(
                lambda x: x.rolling(w, min_periods=2).std()).fillna(0.0)
            new[f'{s}_delta_{w}'] = grouped[s].transform(
                lambda x: x - x.shift(w)).fillna(0.0)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
"""

def check_features(df, expected_count, name):
    feats = [c for c in df.columns if c not in NON_FEATURES]
    if len(feats) != expected_count:
        raise ValueError(f'{name}: признаков {len(feats)}, ожидалось {expected_count}')
    if df[feats].isna().any().any():
        raise ValueError(f'{name}: в признаках есть NaN')
    if df[feats].isin([float('inf'), float('-inf')]).any().any():
        raise ValueError(f'{name}: в признаках есть бесконечности')
    return feats


def main():
    engine = create_engine(DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text('CREATE SCHEMA IF NOT EXISTS features'))

    train = pd.read_sql_table('train_fd001', engine, schema='cleaned')
    test = pd.read_sql_table('test_fd001', engine, schema='cleaned')
    rul = pd.read_sql_table('rul_fd001', engine, schema='raw').set_index('unit_id')['rul']

    base = [c for c in train.columns if c not in KEY]
    sensors = [c for c in base if c.startswith('sensor_')]
    expected = len(base) + len(sensors) * len(WINDOWS) * 3
"""
    train_f = add_window_features(add_targets_train(train), sensors)
    test_f = add_window_features(add_targets_test(test, rul), sensors)
"""
    train_f = window_features(add_targets_train(train), sensors)
    test_f = window_features(add_targets_test(test, rul), sensors)

    feats = check_features(train_f, expected, 'train')
    check_features(test_f, expected, 'test')

    # Проверка меток: в train последний цикл каждого двигателя имеет rul = 0
    last_train = train_f.groupby('unit_id')['rul'].min()
    if not (last_train == 0).all():
        raise ValueError('В train минимальный rul у двигателя не равен 0')

    # Проверка test: в последнем цикле rul совпадает с файлом RUL
    last_test = test_f.sort_values(KEY).groupby('unit_id').tail(1).set_index('unit_id')['rul']
    if not (last_test == rul.loc[last_test.index]).all():
        raise ValueError('В test rul последнего цикла не совпадает с RUL_FD001')

    for name, df in [('train_fd001', train_f), ('test_fd001', test_f)]:
        df.to_sql(name, engine, schema='features', if_exists='replace',
                  index=False, chunksize=2000)
        print(f'features.{name}: {len(df)} строк, {df.shape[1]} колонок')

    report = {
        'horizon_cycles': HORIZON,
        'windows': list(WINDOWS),
        'base_features': base,
        'window_sensors': sensors,
        'n_features': len(feats),
        'features': feats,
        'target_share_train': round(float(train_f['target'].mean()), 4),
        'target_share_test': round(float(test_f['target'].mean()), 4),
    }
    report_path = ROOT / 'docs' / 'features_report.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('Признаков для модели:', len(feats))
    print('Доля target=1 (train):', report['target_share_train'])
    print('Отчёт сохранён:', report_path)


if __name__ == '__main__':
    main()