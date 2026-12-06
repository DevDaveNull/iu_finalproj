"""Проверка потока: прогнозы consumer против прогнозов модели на признаках обучения.

Сравниваются feature_store.predictions (посчитаны в потоке по окну из Redis)
и model.predict_proba на features.test_fd001 для тех же двигателей и циклов.

    python -m src.streaming.check_stream
"""
import os

import pandas as pd
from sqlalchemy import create_engine, text

from src.streaming.scoring import DATASET, NEED, load_scorer

DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')
ABS_TOL = 1e-6


def main():
    scorer = load_scorer()
    engine = create_engine(DATABASE_URL)
    stream = pd.read_sql(text('SELECT unit_id, cycle, probability, alert FROM feature_store.predictions '
                              'WHERE dataset = :ds'), engine, params={'ds': DATASET})
    ref = pd.read_sql_table(DATASET, engine, schema='features')
    engine.dispose()

    ref = ref[ref['cycle'] >= NEED].copy()   # прогноз возможен с 11-го цикла
    ref['ref_proba'] = scorer.model.predict_proba(ref[scorer.feats].to_numpy())[:, 1]
    m = ref.merge(stream, on=['unit_id', 'cycle'], how='left')
    missing = int(m['probability'].isna().sum())
    diff = (m['probability'] - m['ref_proba']).abs().max()
    extra = len(stream) - (len(m) - missing)

    print(f'ожидалось прогнозов: {len(ref)} | в потоке: {len(stream)} | не хватает: {missing} | лишних: {extra}')
    print(f'макс. расхождение вероятностей: {diff:.2e}')
    print(f'тревог в потоке: {int(stream["alert"].sum())}, двигателей с тревогой: '
          f'{stream.loc[stream["alert"], "unit_id"].nunique()}')
    assert missing == 0 and extra == 0, 'набор прогнозов потока не совпадает с эталоном'
    assert diff < ABS_TOL, 'поток расходится с обучением'
    print('прогнозы потока совпадают с прогнозами модели на признаках обучения')


if __name__ == '__main__':
    main()
