"""Online-хранилище признаков в Redis( материализация из offline и чтение по engine_id).

"""
import json
import os
import pandas as pd

import redis
from sqlalchemy import create_engine, text

REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)
FEATURES = ['sensor_7_mean_5', 'sensor_14_mean_5', 'sensor_9_mean_10',
            'sensor_15_mean_5', 'sensor_11_mean_5', 'sensor_17_mean_10']
DATASET = 'train_fd001'


def get_redis():
    return redis.Redis.from_url(REDIS_URL, decode_responses=True)


def materialize(dataset=DATASET):
    """Последний цикл каждого двигателя из offline-хранилища -> Redis."""
    engine = create_engine(DATABASE_URL)
    cols = ', '.join(FEATURES)
    sql = text(f"""
        SELECT DISTINCT ON (unit_id) unit_id, cycle, {cols}
        FROM feature_store.engine_cycle_features
        WHERE dataset = :ds
        ORDER BY unit_id, cycle DESC
    """)
    rows = pd.read_sql(sql, engine, params={'ds': dataset})
    r = get_redis()
    pipe = r.pipeline()
    for row in rows.itertuples(index=False):
        payload = {'cycle': int(row.cycle), **{f: float(getattr(row, f)) for f in FEATURES}}
        pipe.set(f'feature:{int(row.unit_id)}', json.dumps(payload))
    pipe.execute()
    return len(rows)


def get_features(engine_id):
    """Python API чтения."""
    raw = get_redis().get(f'feature:{engine_id}')
    return json.loads(raw) if raw else None