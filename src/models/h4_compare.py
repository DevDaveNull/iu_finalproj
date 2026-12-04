"""Проверка гипотезы H4 правило «2 из 3 последних циклов» снижает FPR не менее чем на 30 % при Recall >= 0.85.
"""
import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from src.models.baseline import binary_metrics, cross_validate

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')


def main():
    final = json.loads((ROOT / 'docs' / 'final_protocol.json').read_text(encoding='utf-8'))
    thr, holdout = final['threshold'], final['holdout_engines']

    train = pd.read_sql_table('train_fd001', create_engine(DATABASE_URL), schema='features')
    dev = train[~train['unit_id'].isin(holdout)].reset_index(drop=True)
    _, oof = cross_validate(dev, threshold=thr)

    # одиночное правило: тревога в текущем цикле
    single = (oof['proba'] >= thr).astype(int)

    # правило 2 из 3: в последних трёх циклах одного двигателя порог превышен не менее двух раз
    d = oof.assign(hit=(oof['proba'] >= thr).astype(int)).sort_values(['unit_id', 'cycle'])
    count = d.groupby('unit_id')['hit'].transform(lambda s: s.rolling(3, min_periods=1).sum())
    k_of_n = (count >= 2).astype(int).reindex(oof.index)

    m1 = binary_metrics(oof['target'], single.to_numpy(), threshold=0.5)
    m2 = binary_metrics(oof['target'], k_of_n.to_numpy(), threshold=0.5)
    reduction = 1 - m2['fpr'] / m1['fpr']
    confirmed = bool(reduction >= 0.30 and m2['recall'] >= 0.85)

    out = {
        'hypothesis': 'H4: правило 2 из 3 снижает FPR не менее чем на 30 % при Recall >= 0.85',
        'single': {k: round(m1[k], 4) for k in ['recall', 'fpr', 'fp', 'fn']},
        'two_of_three': {k: round(m2[k], 4) for k in ['recall', 'fpr', 'fp', 'fn']},
        'fpr_reduction': round(reduction, 4),
        'confirmed': confirmed,
    }
    (ROOT / 'docs' / 'h4_result.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    print('одиночное: Recall', out['single']['recall'], '| FPR', out['single']['fpr'], '| FP', out['single']['fp'])
    print('2 из 3:    Recall', out['two_of_three']['recall'], '| FPR', out['two_of_three']['fpr'],
          '| FP', out['two_of_three']['fp'])
    print('снижение FPR:', out['fpr_reduction'], '| H4 подтверждена:', confirmed)


if __name__ == '__main__':
    main()