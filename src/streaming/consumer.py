"""Consumer: читает telemetry.raw, пишет признаки в offline (PostgreSQL) и online (Redis).

Окно последних циклов каждого двигателя хранится в Redis, поэтому рестарт
и ребаланс группы не портят признаки. Память процесса служит только кешем.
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
WINDOW = 10
USED_SENSORS = ['sensor_7', 'sensor_14', 'sensor_9', 'sensor_15', 'sensor_11', 'sensor_17']


def history_key(unit_id):
    return f'history:{DATASET}:{int(unit_id)}'


def load_history(client, unit_id):
    """Окно последних циклов двигателя из Redis (пусто, если двигатель новый)."""
    raw = client.get(history_key(unit_id))
    return json.loads(raw) if raw else []


def append_reading(hist, cycle, sensors):
    """Добавляет цикл в окно. Возвращает False, если цикл уже обработан (повторная доставка)."""
    if hist and cycle <= hist[-1]['cycle']:
        return False
    row = {'cycle': cycle}
    row.update({s: sensors[int(s.split('_')[1]) - 1] for s in USED_SENSORS})
    hist.append(row)
    del hist[:-WINDOW]
    return True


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


def write_online(client, unit_id, cycle, f, hist):
    # признаки и окно пишутся атомарно (MULTI/EXEC), чтобы они не разошлись
    pipe = client.pipeline(transaction=True)
    pipe.set(f'feature:{DATASET}:{unit_id}', json.dumps({'cycle': cycle, **f}))
    pipe.set(history_key(unit_id), json.dumps(hist))
    pipe.execute()


def main():
    engine = create_engine(DATABASE_URL)
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=5,
                                  socket_timeout=10, retry_on_timeout=True, health_check_interval=30)
    consumer = Consumer({
        'bootstrap.servers': BOOTSTRAP,
        'group.id': GROUP_ID,
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': False,
    })
    history = {}   # кеш: unit_id -> окно; источник истины лежит в Redis

    def on_assign(c, partitions):
        history.clear()   # партиции могли побывать у другого экземпляра, кеш устарел
        print('назначены партиции:', sorted(p.partition for p in partitions), flush=True)

    def on_revoke(c, partitions):
        history.clear()

    consumer.subscribe([TOPIC], on_assign=on_assign, on_revoke=on_revoke)

    processed = 0
    skipped = 0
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

            if unit_id not in history:
                history[unit_id] = load_history(client, unit_id)
            hist = history[unit_id]

            if not append_reading(hist, cycle, data['sensors']):
                # цикл уже учтён до сбоя: только фиксируем смещение
                consumer.commit(message=msg, asynchronous=False)
                skipped += 1
                continue

            feats = build_features(hist)
            try:
                write_offline(engine, unit_id, cycle, feats)
                write_online(client, unit_id, cycle, feats, hist)
            except Exception:
                history.pop(unit_id, None)   # кеш опередил хранилище, перечитаем из Redis
                raise

            # смещение фиксируется ТОЛЬКО после успешной записи в оба хранилища
            consumer.commit(message=msg, asynchronous=False)
            processed += 1
    finally:
        consumer.close()
        engine.dispose()
        print(f'обработано сообщений: {processed}, пропущено повторных: {skipped}')


if __name__ == '__main__':
    main()