"""Consumer: читает telemetry.raw, считает признаки и прогноз модели,
пишет в offline (PostgreSQL) и online (Redis).

Окно последних циклов каждого двигателя хранится в Redis, поэтому рестарт
и ребаланс не искажают признаки. Повторно доставленные сообщения пропускаются.
Прогноз считается, как только у двигателя набралось 11 циклов подряд.
"""
import json
import os
from pathlib import Path
from time import perf_counter

import redis
from confluent_kafka import Consumer, KafkaError
from sqlalchemy import create_engine, text

from src.streaming.scoring import DATASET, NEED, load_scorer, prediction_key

ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP = os.getenv('KAFKA_BOOTSTRAP', 'localhost:9092')
TOPIC = 'telemetry.raw'
GROUP_ID = os.getenv('CONSUMER_GROUP', 'feature-writers')
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
IDLE_LIMIT = 120   # секунд без сообщений до выхода
WINDOW = NEED      # сколько последних циклов двигателя хранится (11: хватает и признакам, и модели)


def history_key(unit_id):
    return f'history:{DATASET}:{unit_id}'


def load_history(client, unit_id):
    """Окно двигателя из Redis. Записи старого формата (без настроек режима) отбрасываются."""
    raw = client.get(history_key(unit_id))
    hist = json.loads(raw) if raw else []
    if any('ops' not in h or len(h.get('sensors', [])) != 21 for h in hist):
        return []
    return hist


def append_reading(hist, cycle, sensors, ops=(0.0, 0.0, 0.0)):
    """Добавляет цикл в окно. False, если такой или более поздний цикл уже учтён."""
    if hist and cycle <= hist[-1]['cycle']:
        return False
    hist.append({'cycle': cycle, 'ops': list(ops), 'sensors': list(sensors)})
    del hist[:-WINDOW]
    return True


def window_mean(history, sensor, w):
    """Среднее последних w значений датчика, окно назад, включая текущий цикл."""
    i = int(sensor.split('_')[1]) - 1
    vals = [h['sensors'][i] for h in history[-w:]]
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


def handle(data, hist, scorer):
    """Одно сообщение: обновляет окно, возвращает (признаки, прогноз).

    None для повторного сообщения. Прогноз None, пока истории меньше 11 циклов подряд.
    """
    if not append_reading(hist, data['cycle'], data['sensors'], data['op_settings']):
        return None
    return build_features(hist), scorer.score(hist)


def ensure_tables(engine):
    ddl = (ROOT / 'sql' / 'init' / '02_predictions.sql').read_text(encoding='utf-8')
    with engine.begin() as conn:
        for stmt in ddl.split(';'):
            if stmt.strip():
                conn.execute(text(stmt))


def write_offline(engine, unit_id, cycle, f, pred=None):
    """Признаки и прогноз одной транзакцией."""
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
        if pred is not None:
            conn.execute(text("""
                INSERT INTO feature_store.predictions
                    (dataset, unit_id, cycle, probability, threshold, alert)
                VALUES (:ds, :u, :c, :p, :t, :a)
                ON CONFLICT (dataset, unit_id, cycle) DO UPDATE SET
                    probability = EXCLUDED.probability,
                    threshold = EXCLUDED.threshold,
                    alert = EXCLUDED.alert,
                    scored_at = now()
            """), {'ds': DATASET, 'u': unit_id, 'c': cycle, 'p': pred['probability'],
                   't': pred['threshold'], 'a': pred['alert']})


def write_online(client, unit_id, cycle, f, hist, pred=None):
    """Признаки, окно и прогноз одной транзакцией Redis."""
    pipe = client.pipeline(transaction=True)
    # Ключ с датасетом, чтобы не перезаписывать признаки train из materialize()
    pipe.set(f'feature:{DATASET}:{unit_id}', json.dumps({'cycle': cycle, **f}))
    pipe.set(history_key(unit_id), json.dumps(hist))
    if pred is not None:
        pipe.set(prediction_key(unit_id), json.dumps(pred))
    pipe.execute()


def main():
    scorer = load_scorer()
    engine = create_engine(DATABASE_URL)
    ensure_tables(engine)
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=5,
                                  socket_timeout=10, retry_on_timeout=True, health_check_interval=30)
    consumer = Consumer({
        'bootstrap.servers': BOOTSTRAP,
        'group.id': GROUP_ID,
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': False,
    })

    history = {}   # кеш окон: unit_id -> последние WINDOW циклов; источник истины в Redis

    def on_assign(c, ps):
        history.clear()   # после ребаланса окна перечитываются из Redis
        print('назначены партиции:', sorted(p.partition for p in ps), flush=True)

    def on_revoke(c, ps):
        history.clear()

    consumer.subscribe([TOPIC], on_assign=on_assign, on_revoke=on_revoke)

    processed = skipped = scored = alerts = 0
    busy = 0.0
    alerted = set()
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

            t0 = perf_counter()
            data = json.loads(msg.value())
            unit_id, cycle = data['unit_id'], data['cycle']
            if unit_id not in history:
                history[unit_id] = load_history(client, unit_id)
            hist = history[unit_id]

            result = handle(data, hist, scorer)
            if result is None:
                # повторная доставка: цикл уже учтён, только фиксируем смещение
                consumer.commit(message=msg, asynchronous=False)
                skipped += 1
                continue
            feats, pred = result
            try:
                write_offline(engine, unit_id, cycle, feats, pred)
                write_online(client, unit_id, cycle, feats, hist, pred)
            except Exception:
                history.pop(unit_id, None)   # кеш мог разойтись с Redis
                raise

            # смещение фиксируется ТОЛЬКО после успешной записи в оба хранилища
            consumer.commit(message=msg, asynchronous=False)
            processed += 1
            busy += perf_counter() - t0
            if pred is not None:
                scored += 1
                alerts += int(pred['alert'])
                if pred['alert'] and unit_id not in alerted:
                    alerted.add(unit_id)
                    print(f'ТРЕВОГА: двигатель {unit_id}, цикл {cycle}, '
                          f'вероятность {pred["probability"]:.3f}', flush=True)
    finally:
        consumer.close()
        engine.dispose()
        print(f'обработано сообщений: {processed}, пропущено повторных: {skipped}')
        print(f'прогнозов: {scored}, из них тревог: {alerts} (двигателей с тревогой: {len(alerted)})')
        if processed:
            print(f'среднее время обработки сообщения: {busy / processed * 1000:.1f} мс')


if __name__ == '__main__':
    main()
