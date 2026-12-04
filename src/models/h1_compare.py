"""гипотеза H1 финальная модель M1 (окна и тренды) превосходит baseline B0 (признаки последнего цикла) по PR-AUC.

"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine

from src.models.baseline import SEED, cross_validate, make_logreg

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')


def main():
    engine = create_engine(DATABASE_URL)
    train = pd.read_sql_table('train_fd001', engine, schema='features')
    cleaned = pd.read_sql_table('train_fd001', engine, schema='cleaned')

    holdout = json.loads((ROOT / 'docs' / 'final_protocol.json').read_text(encoding='utf-8'))['holdout_engines']
    dev = train[~train['unit_id'].isin(holdout)].reset_index(drop=True)

    # M1: окна и тренды
    _, oof_m1 = cross_validate(dev, factory=make_logreg)

    # B0: исходные показания последнего цикла, те же строки и те же фолды
    base = [c for c in dev.columns if c.startswith('op_setting_') or (c.startswith('sensor_') and '_' not in c[7:])]
    b0 = dev[['unit_id', 'cycle', 'target']].merge(
        cleaned[['unit_id', 'cycle'] + base], on=['unit_id', 'cycle'], how='left')
    assert b0[base].notna().all().all(), 'не все строки cleaned совпали с features'

    p_b0 = np.zeros(len(b0))
    for tr, va in GroupKFold(n_splits=5).split(b0[base], b0['target'], b0['unit_id']):
        model = make_pipeline(StandardScaler(), LogisticRegression(
            class_weight='balanced', max_iter=2000, random_state=SEED)).fit(b0.loc[tr, base], b0.loc[tr, 'target'])
        p_b0[va] = model.predict_proba(b0.loc[va, base])[:, 1]

    y, p_m1, units = dev['target'].to_numpy(), oof_m1['proba'].to_numpy(), dev['unit_id'].to_numpy()
    assert (oof_m1['unit_id'].to_numpy() == units).all()

    # bootstrap по двигателям: разница PR-AUC M1 - B0
    rng = np.random.default_rng(SEED)
    uids = np.unique(units)
    idx_of = {u: np.flatnonzero(units == u) for u in uids}
    diffs = []
    for _ in range(10_000):
        idx = np.concatenate([idx_of[u] for u in rng.choice(uids, size=len(uids), replace=True)])
        if y[idx].sum() > 0:
            diffs.append(average_precision_score(y[idx], p_m1[idx]) - average_precision_score(y[idx], p_b0[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    out = {
        'hypothesis': 'H1: M1 превосходит B0 по PR-AUC',
        'pr_auc_m1': round(float(average_precision_score(y, p_m1)), 4),
        'pr_auc_b0': round(float(average_precision_score(y, p_b0)), 4),
        'ci95_diff': [round(float(lo), 4), round(float(hi), 4)],
        'bootstrap_iterations': len(diffs),
        'confirmed': bool(lo > 0),
    }
    (ROOT / 'docs' / 'h1_result.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()