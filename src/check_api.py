"""Проверка согласованности признаков и предсказаний обучение (features) против API.

Сравниваются строки с разными значениями вероятности, включая циклы у отказа,
где модель выдаёт заметные вероятности. Вероятности около нуля не считаются доказательством.

"""
import os

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from api.main import model, feats, predict, PredictRequest, Reading

ENGINE_CYCLES = 11          # минимум истории для API
SAMPLE_ENGINES = 5          # сколько двигателей проверяем
ABS_TOL = 1e-6


def make_request(raw_hist):
    return PredictRequest(engine_id=int(raw_hist['unit_id'].iloc[0]), readings=[
        Reading(cycle=int(r.cycle),
                op_settings=[r.op_setting_1, r.op_setting_2, r.op_setting_3],
                sensors=[getattr(r, f'sensor_{i}') for i in range(1, 22)])
        for r in raw_hist.itertuples()
    ])


def pick_cycles(raw, feat):
    """По каждому из первых SAMPLE_ENGINES двигателей: несколько циклов от начала до конца,
    плюс все циклы с target = 1 (у отказа модель даёт ненулевые вероятности)."""
    rows = []
    for uid in sorted(raw['unit_id'].unique())[:SAMPLE_ENGINES]:
        f = feat[feat['unit_id'] == uid].sort_values('cycle')
        cycles = set(f['cycle'][f['cycle'] >= ENGINE_CYCLES].iloc[::25])
        cycles |= set(f.loc[f['target'] == 1, 'cycle'])
        rows += [(int(uid), int(c)) for c in sorted(cycles)]
    return rows


def main():
    engine = create_engine(os.getenv(
        'DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db'))
    raw = pd.read_sql_table('train_fd001', engine, schema='raw')
    feat = pd.read_sql_table('train_fd001', engine, schema='features')
    engine.dispose()

    api_p, ref_p = [], []
    for uid, cyc in pick_cycles(raw, feat):
        hist = raw[(raw['unit_id'] == uid) & (raw['cycle'] <= cyc)].sort_values('cycle')
        if len(hist) < ENGINE_CYCLES:
            continue
        api_p.append(predict(make_request(hist)).probability)
        row = feat[(feat['unit_id'] == uid) & (feat['cycle'] == cyc)][feats]
        ref_p.append(float(model.predict_proba(row.to_numpy())[:, 1][0]))

    api_p, ref_p = np.array(api_p), np.array(ref_p)
    diff = np.abs(api_p - ref_p)
    print(f'проверено строк: {len(api_p)}')
    print(f'вероятности по обучению: min {ref_p.min():.6f}, max {ref_p.max():.6f}, '
          f'строк с p > 0.01: {(ref_p > 0.01).sum()}')
    print(f'максимальное расхождение API и обучения: {diff.max():.2e}')
    assert diff.max() < ABS_TOL, 'API расходится с обучением'
    assert ref_p.max() > 0.5, 'в выборке нет строк с заметной вероятностью: проверка не информативна'
    print('согласованность признаков на обучении и в реализованном API подтверждена')


if __name__ == '__main__':
    main()