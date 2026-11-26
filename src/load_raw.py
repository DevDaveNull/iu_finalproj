"""Загрузка исходных файлов C-MAPSS FD001 в PostgreSQL, схема raw."""
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw'
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)

COLUMNS = ['unit_id', 'cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + \
          [f'sensor_{i}' for i in range(1, 22)]


def read_cmapss(path):
    return pd.read_csv(path, sep=r'\s+', header=None, names=COLUMNS, usecols=range(26))


def main():
    engine = create_engine(DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text('CREATE SCHEMA IF NOT EXISTS raw'))

    rul = pd.read_csv(RAW_DIR / 'RUL_FD001.txt', sep=r'\s+', header=None, names=['rul'])
    rul.insert(0, 'unit_id', range(1, len(rul) + 1))

    tables = {
        'train_fd001': read_cmapss(RAW_DIR / 'train_FD001.txt'),
        'test_fd001': read_cmapss(RAW_DIR / 'test_FD001.txt'),
        'rul_fd001': rul,
    }

    for name, df in tables.items():
        df.to_sql(name, engine, schema='raw', if_exists='replace', index=False, chunksize=5000)
        print(f'raw.{name}: {len(df)} строк')


if __name__ == '__main__':
    main()