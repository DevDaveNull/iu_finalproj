"""ETL offline-хранилища признаков (пункт 4.1).

Источник: cleaned.<набор>. Признаки считает SQL-функция feature_store.fill_history
(скользящие средние за 5 и 10 циклов). Результат сверяется с признаками обучения
features.<набор>: расхождение должно быть около машинной точности.

    python -m src.feature_store.etl
"""
import os

import pandas as pd
from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)
SOURCES = {'train_fd001': 'cleaned.train_fd001', 'test_fd001': 'cleaned.test_fd001'}
FEATURE_COLS = [
    'sensor_7_mean_5', 'sensor_14_mean_5', 'sensor_9_mean_10',
    'sensor_15_mean_5', 'sensor_11_mean_5', 'sensor_17_mean_10',
]
KEY = ['unit_id', 'cycle']
TOL = 1e-9


def max_feature_diff(store, ref, cols, key=KEY):
    """Максимальное абсолютное расхождение признаков между хранилищем и эталоном.

    Строки сопоставляются по ключу. Если совпало меньше строк, чем в эталоне, ошибка.
    """
    m = store.merge(ref, on=key, suffixes=('_store', '_ref'))
    if len(m) != len(ref):
        raise ValueError(f'совпало {len(m)} строк из {len(ref)}')
    diffs = {c: float((m[f'{c}_store'] - m[f'{c}_ref']).abs().max()) for c in cols}
    return max(diffs.values()), diffs


def check_store_matches(store, ref, cols, tol=TOL):
    """Бросает ошибку, если расхождение больше допуска. Возвращает максимальное расхождение."""
    worst, per_col = max_feature_diff(store, ref, cols)
    if worst > tol:
        raise ValueError(f'расхождение признаков {worst:.2e} больше допуска {tol:.0e}: {per_col}')
    return worst


def main():  # pragma: no cover
    engine = create_engine(DATABASE_URL)
    cols = ', '.join(FEATURE_COLS)
    with engine.begin() as conn:
        for ds, src in SOURCES.items():
            conn.execute(text('DELETE FROM feature_store.engine_cycle_features WHERE dataset = :ds'),
                         {'ds': ds})
            n = conn.execute(
                text('SELECT feature_store.fill_history(:ds, CAST(:src AS regclass))'),
                {'ds': ds, 'src': src}).scalar()
            print(f'{ds}: записано строк {n}')

    for ds in SOURCES:
        store = pd.read_sql(
            text(f'SELECT unit_id, cycle, {cols} FROM feature_store.engine_cycle_features '
                 'WHERE dataset = :ds'), engine, params={'ds': ds})
        ref = pd.read_sql(text(f'SELECT unit_id, cycle, {cols} FROM features.{ds}'), engine)
        worst = check_store_matches(store, ref, FEATURE_COLS)
        print(f'{ds}: проверено {len(store)} строк, максимальное расхождение {worst:.2e}')
    engine.dispose()


if __name__ == '__main__':
    main()
