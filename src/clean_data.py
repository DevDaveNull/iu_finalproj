"""Слой cleaned: очистка данных из raw и запись в схему cleaned."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)

KEY = ['unit_id', 'cycle']
FEATURE_COLS = ['op_setting_1', 'op_setting_2', 'op_setting_3'] + \
               [f'sensor_{i}' for i in range(1, 22)]
QUASI_CONSTANT_THRESHOLD = 0.95


def check_values(df):
    """Все признаки числовые и конечные (без NaN и бесконечностей)."""
    values = df[FEATURE_COLS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Есть бесконечные или нечисловые значения')


def check_consecutive(df):
    """Номера циклов каждого двигателя идут подряд без разрывов и начинаются с 1."""
    gaps = df.groupby('unit_id')['cycle'].apply(lambda s: int((s.diff().dropna() != 1).sum()))
    bad = gaps[gaps > 0]
    if len(bad):
        raise ValueError(f'Нарушена последовательность циклов у двигателей: {bad.index.tolist()}')
    starts = df.groupby('unit_id')['cycle'].min()
    if not (starts == 1).all():
        raise ValueError('Не у всех двигателей цикл начинается с 1')


def clean_split(df):
    """Дубликаты, сортировка, заполнение пропусков внутри двигателя, проверки."""
    n_before = len(df)
    df = df.drop_duplicates(KEY).sort_values(KEY).copy()
    duplicates_removed = n_before - len(df)

    na_before = int(df[FEATURE_COLS].isna().sum().sum())
    df[FEATURE_COLS] = df.groupby('unit_id')[FEATURE_COLS].ffill()
    if df[FEATURE_COLS].isna().any().any():
        raise ValueError('После заполнения остались пропуски')

    check_values(df)
    check_consecutive(df)

    stats = {'duplicates_removed': duplicates_removed, 'na_filled': na_before}
    return df, stats


def find_constant(df):
    """Константные признаки ищем только по train, чтобы не использовать test."""
    nunique = df[FEATURE_COLS].nunique()
    return nunique[nunique <= 1].index.tolist()


def find_quasi_constant(df, cols, threshold=QUASI_CONSTANT_THRESHOLD):
    """Почти константные признаки: самое частое значение занимает не меньше threshold строк."""
    top_share = {c: float(df[c].value_counts(normalize=True).iloc[0]) for c in cols}
    quasi = [c for c, share in top_share.items() if share >= threshold]
    return quasi, top_share


def outlier_counts(df, cols):
    """Число выбросов по правилу IQR. Выбросы не удаляются, только фиксируются."""
    counts = {}
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        counts[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    return counts


def main():
    engine = create_engine(DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text('CREATE SCHEMA IF NOT EXISTS cleaned'))

    train_raw = pd.read_sql_table('train_fd001', engine, schema='raw')
    test_raw = pd.read_sql_table('test_fd001', engine, schema='raw')

    train, train_stats = clean_split(train_raw)
    test, test_stats = clean_split(test_raw)

    assert len(train) == len(train_raw) - train_stats['duplicates_removed'], 'потеряны строки в train'
    assert len(test) == len(test_raw) - test_stats['duplicates_removed'], 'потеряны строки в test'

    # Решения принимаем только по train
    constant = find_constant(train)
    after_constant = [c for c in FEATURE_COLS if c not in constant]
    quasi, top_share = find_quasi_constant(train, after_constant)

    drop_cols = constant + quasi
    train = train.drop(columns=drop_cols)
    test = test.drop(columns=drop_cols)
    assert list(train.columns) == list(test.columns), 'колонки train и test не совпадают'

    kept = [c for c in FEATURE_COLS if c not in drop_cols]

    for name, df in [('train_fd001', train), ('test_fd001', test)]:
        df.to_sql(name, engine, schema='cleaned', if_exists='replace',
                  index=False, chunksize=5000)
        print(f'cleaned.{name}: {len(df)} строк, {df.shape[1]} колонок')

    report = {
        'rows_raw': {'train': len(train_raw), 'test': len(test_raw)},
        'rows_cleaned': {'train': len(train), 'test': len(test)},
        'duplicates_removed': {'train': train_stats['duplicates_removed'],
                               'test': test_stats['duplicates_removed']},
        'na_filled': {'train': train_stats['na_filled'],
                      'test': test_stats['na_filled']},
        'dropped_constant': constant,
        'dropped_quasi_constant': quasi,
        'quasi_constant_threshold': QUASI_CONSTANT_THRESHOLD,
        'top_value_share_train': {c: round(v, 4) for c, v in top_share.items()},
        'kept_features': kept,
        'nunique_train': {c: int(v) for c, v in train[kept].nunique().items()},
        'std_train': {c: float(round(v, 6)) for c, v in train[kept].std().items()},
        'outliers_train_iqr': outlier_counts(train, kept),
    }

    report_path = ROOT / 'docs' / 'cleaning_report.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('Удалены константные признаки:', constant)
    print('Удалены почти константные признаки:', quasi)
    print('Оставлено признаков:', len(kept))
    print('Дубликатов удалено (train, test):', train_stats['duplicates_removed'], test_stats['duplicates_removed'])
    print('Отчёт сохранён:', report_path)


if __name__ == '__main__':
    main()