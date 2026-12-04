"""Consumer: читает telemetry.raw, пишет признаки в offline (PostgreSQL) и online (Redis).
"""
import json
import os

import redis
from confluent_kafka import Consumer, KafkaError
from sqlalchemy import create_engine, text

BOOTSTRAP = os.getenv('KAFKA_BOOTSTRAP', 'localhost:9092')
TOPIC = 'telemetry.raw'
GROUP_ID = os.getenv('CONSUMER_GROUP', 'feature-writers')
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
DATASET = 'test_fd001'
IDLE_LIMIT = 120  # секунд без сообщений до выхода


def window_mean(history, sensor, w):
    """Среднее последних w значений датчика, окно назад, включая текущий цикл."""
    vals = [h[sensor] for h in history[-w:]]
    return sum(vals) / len(vals)


def build_features(history):
    """Признаки последнего цикла. Формулы совпадают с features_core.window_features."""
    return {
        'sensor_7_mean_5': window_mean(history, 'sensor_7', 5),
        'sensor_14_mean_5': window_mean(history, 'sensor_14', 5),
        'sensor_9_mean_10': window_mean(history, 'sensor_9', 10),
        'sensor_15_mean_5': window_mean(history, 'sensor_15', 5),
        'sensor_11_mean_5': window_mean(history, 'sensor_11', 5),
        'sensor_17_mean_10': window_mean(history, 'sensor_17', 10),
    }


def write_offline(engine, unit_id, cycle, f):
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO feature_store.engine_cycle_features
                (dataset, unit_id, cycle, sensor_7_mean_5, sensor_14_mean_5, sensor_9_mean_10,
                 sensor_15_mean_5, sensor_11_mean_5, sensor_17_mean_10)
            VALUES (:ds, :u, :c, :s7, :s14, :s9, :s15, :s11, :s17)
            ON CONFLICT (dataset, unit_id, cycle) DO UPDATE SET
                sensor_7_mean_5 = EXCLUDED.sensor_7_mean_5,
                sensor_14_mean_5 = EXCLUDED.sensor_14_mean_5,
                sensor_9_mean_10 = EXCLUDED.sensor_9_mean_10,
                sensor_15_mean_5 = EXCLUDED.sensor_15_mean_5,
                sensor_11_mean_5 = EXCLUDED.sensor_11_mean_5,
                sensor_17_mean_10 = EXCLUDED.sensor_17_mean_10,
                loaded_at = now()
        """), {'ds': DATASET, 'u': unit_id, 'c': cycle,
               's7': f['sensor_7_mean_5'], 's14': f['sensor_14_mean_5'],
               's9': f['sensor_9_mean_10'], 's15': f['sensor_15_mean_5'],
               's11': f['sensor_11_mean_5'], 's17': f['sensor_17_mean_10']})


def write_online(client, unit_id, cycle, f):
    # Ключ с датасетом, чтобы не перезаписывать признаки train из materialize()
    payload = {'cycle': cycle, **f}
    client.set(f'feature:test_fd001:{unit_id}', json.dumps(payload))


def main():
    engine = create_engine(DATABASE_URL)
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=5, socket_timeout=10, retry_on_timeout=True, health_check_interval=30)
    consumer = Consumer({
        'bootstrap.servers': BOOTSTRAP,
        'group.id': GROUP_ID,
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': False,
    })
    consumer.subscribe([TOPIC], on_assign=lambda c, ps: print('назначены партиции:', sorted(p.partition for p in ps), flush=True))

    history = {}   # unit_id -> последние 10 строк датчиков (окно для признаков)
    processed = 0
    idle = 0
    try:
        while idle < IDLE_LIMIT:
            msg = consumer.poll(1.0)
            if msg is None:
                idle += 1
                continue
            idle = 0
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise RuntimeError(msg.error())

            data = json.loads(msg.value())
            unit_id, cycle = data['unit_id'], data['cycle']

            hist = history.setdefault(unit_id, [])
            hist.append({f'sensor_{i}': v for i, v in enumerate(data['sensors'], start=1)})
            del hist[:-10]

            feats = build_features(hist)
            write_offline(engine, unit_id, cycle, feats)
            write_online(client, unit_id, cycle, feats)

            # смещение фиксируется ТОЛЬКО после успешной записи в оба хранилища
            consumer.commit(message=msg, asynchronous=False)
            processed += 1
    finally:
        consumer.close()
        engine.dispose()
        print(f'обработано сообщений: {processed}')


if __name__ == '__main__':
    main()