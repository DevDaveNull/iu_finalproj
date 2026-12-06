"""Строит слой enriched, где features + атрибуты типа двигателя из feature_store.

Порядок: pipeline -> python -m src.feature_store.enrich -> python -m src.feature_store.build_enriched
"""
import os
from pathlib import Path

from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')
SQL_FILE = Path(__file__).resolve().parents[2] / 'sql' / 'enriched.sql'
TABLES = ['train_fd001', 'test_fd001']


def check_inputs(conn):
    """Понятная ошибка, если предыдущие шаги не выполнены."""
    n_attr = conn.execute(text(
        "SELECT count(*) FROM feature_store.engine_type_attributes WHERE model = 'CMAPSS'")).scalar()
    if n_attr != 1:
        raise RuntimeError('нет атрибутов двигателя: сначала python -m src.feature_store.enrich')
    for t in TABLES:
        n = conn.execute(text(f'SELECT count(*) FROM features.{t}')).scalar()
        if n == 0:
            raise RuntimeError(f'features.{t} пуста: сначала выполните pipeline')


def check_result(conn):
    """Строк в enriched столько же, сколько в features (CROSS JOIN с одной строкой атрибутов)."""
    for t in TABLES:
        src = conn.execute(text(f'SELECT count(*) FROM features.{t}')).scalar()
        dst = conn.execute(text(f'SELECT count(*) FROM enriched.{t}')).scalar()
        if src != dst:
            raise RuntimeError(f'enriched.{t}: {dst} строк, в features.{t}: {src}')
        print(f'enriched.{t}: {dst} строк')


def main():
    engine = create_engine(DATABASE_URL)
    with engine.begin() as conn:
        check_inputs(conn)
        conn.exec_driver_sql(SQL_FILE.read_text(encoding='utf-8'))
        check_result(conn)
    engine.dispose()


if __name__ == '__main__':
    main()