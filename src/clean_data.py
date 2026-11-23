"""Слой cleaned: очистка данных из raw и запись в схему cleaned."""
import json
import os
from pathlib import Path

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


def clean_split(df):
    """Дубликаты, сортировка, заполнение пропусков внутри двигателя."""
    df = df.drop_duplicates(KEY).sort_values(KEY).copy()
    df[FEATURE_COLS] = df.groupby('unit_id')[FEATURE_COLS].ffill()
    if df[FEATURE_COLS].isna().any().any():
        raise ValueError('После заполнения остались пропуски')
    return df


def find_constant(df):
    """Константные признаки ищем только по train, чтобы не использовать test."""
    nunique = df[FEATURE_COLS].nunique()
    return nunique[nunique <= 1].index.tolist()


def main():
    engine = create_engine(DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text('CREATE SCHEMA IF NOT EXISTS cleaned'))

    train = pd.read_sql_table('train_fd001', engine, schema='raw')
    test = pd.read_sql_table('test_fd001', engine, schema='raw')

    train = clean_split(train)
    test = clean_split(test)

    constant = find_constant(train)
    train = train.drop(columns=constant)
    test = test.drop(columns=constant)

    for name, df in [('train_fd001', train), ('test_fd001', test)]:
        df.to_sql(name, engine, schema='cleaned', if_exists='replace',
                  index=False, chunksize=5000)
        print(f'cleaned.{name}: {len(df)} строк, {df.shape[1]} колонок')

    kept = [c for c in FEATURE_COLS if c not in constant]
    report = {
        'dropped_constant': constant,
        'kept_features': kept,
        'rows_train': len(train),
        'rows_test': len(test),
    }
    report_path = ROOT / 'docs' / 'cleaning_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('Удалены константные признаки:', constant)
    print('Оставлено признаков:', len(kept))
    print('Отчёт сохранён:', report_path)


if __name__ == '__main__':
    main()