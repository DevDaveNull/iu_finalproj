"""Producer отправляет телеметрию из cleaned в Kafka.

"""
import json
import os
import time

import pandas as pd
from confluent_kafka import Producer
from sqlalchemy import create_engine

BOOTSTRAP = os.getenv('KAFKA_BOOTSTRAP', 'localhost:9092')
TOPIC = 'telemetry.raw'
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')
SENSORS = [f'sensor_{i}' for i in range(1, 22)]
OPS = ['op_setting_1', 'op_setting_2', 'op_setting_3']

failed = []


def on_delivery(err, msg):
    if err is not None:
        failed.append((msg.key(), str(err)))


def main(limit=None):
    engine = create_engine(DATABASE_URL)
    df = pd.read_sql_table('test_fd001', engine, schema='raw')  # сырые показания без очистки
    if limit:
        df = df[df['unit_id'].isin(df['unit_id'].unique()[:limit])]
    df = df.sort_values(['unit_id', 'cycle'])

    producer = Producer({
        'bootstrap.servers': BOOTSTRAP,
        'acks': 'all',
        'enable.idempotence': True,
        'retries': 5,
        'retry.backoff.ms': 500,
        'linger.ms': 5,
    })

    sent = 0
    for row in df.itertuples(index=False):
        msg = {'unit_id': int(row.unit_id), 'cycle': int(row.cycle),
               'op_settings': [float(getattr(row, c)) for c in OPS],
               'sensors': [float(getattr(row, c)) for c in SENSORS]}
        while True:
            try:
                producer.produce(TOPIC, key=str(msg['unit_id']),
                                 value=json.dumps(msg), callback=on_delivery)
                break
            except BufferError:
                producer.poll(0.1)  # очередь переполнена: ждём освобождения
        producer.poll(0)
        sent += 1

    producer.flush(60)
    print(f'отправлено: {sent}, ошибок доставки: {len(failed)}')
    if failed:
        raise RuntimeError(f'не доставлено {len(failed)} сообщений, первое: {failed[0]}')


if __name__ == '__main__':
    main()