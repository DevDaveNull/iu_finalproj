"""Выбор порога классификации по OOF-предсказаниям train. Тестовая выборка не используется.

Запуск из корня проекта:
    python -m src.models.threshold
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from src.models.baseline import N_SPLITS, SEED, binary_metrics, cross_validate, get_feature_cols

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)
RECALL_TARGET = 0.88   # запас 0.03 над требованием 0.85
FPR_MAX = 0.15
FALLBACK_THRESHOLD = 0.80  # используется, если минимальный Recall по фолдам ниже 0.85


def threshold_table(y, p):
    """Метрики на сетке порогов от 0.05 до 0.95 с шагом 0.01."""
    rows = []
    for thr in np.round(np.arange(0.05, 0.96, 0.01), 2):
        m = binary_metrics(y, p, threshold=float(thr))
        rows.append({'threshold': float(thr),
                     'recall': m['recall'],
                     'precision': m['precision'],
                     'fpr': m['fpr']})
    return pd.DataFrame(rows)


def choose_threshold(table):
    """Максимальная Precision при Recall >= RECALL_TARGET и FPR < FPR_MAX (по OOF)."""
    feasible = table[(table['recall'] >= RECALL_TARGET) & (table['fpr'] < FPR_MAX)]
    if feasible.empty:
        raise ValueError('Нет порога, выполняющего правило выбора')
    best = feasible.loc[feasible['precision'].idxmax()]
    return float(best['threshold']), feasible


def main():
    engine = create_engine(DATABASE_URL)
    train = pd.read_sql_table('train_fd001', engine, schema='features')

    # OOF-предсказания
    _, oof = cross_validate(train)
    y = oof['target'].to_numpy()
    p = oof['proba'].to_numpy()

    table = threshold_table(y, p)
    thr, feasible = choose_threshold(table)

    # Устойчивость по фолдам при основном пороге
    folds_main, _ = cross_validate(train, threshold=thr)
    min_recall_main = float(folds_main['recall'].min())

    # Правило запасного порога, если минимальный Recall по фолдам ниже 0.85
    rule_applied = 'main'
    if min_recall_main < 0.85:
        thr = FALLBACK_THRESHOLD
        rule_applied = 'fallback'
    folds, _ = cross_validate(train, threshold=thr)

    oof_metrics = binary_metrics(y, p, threshold=thr)
    stability = {
        'recall_min': round(float(folds['recall'].min()), 4),
        'recall_max': round(float(folds['recall'].max()), 4),
        'fpr_min': round(float(folds['fpr'].min()), 4),
        'fpr_max': round(float(folds['fpr'].max()), 4),
    }

    config = {
        'model': 'LogisticRegression(class_weight=balanced) + StandardScaler',
        'features_count': len(get_feature_cols(train)),
        'horizon_cycles': 7,
        'cv': f'GroupKFold(n_splits={N_SPLITS}) by unit_id',
        'seed': SEED,
        'threshold_rule': f'max precision with recall>={RECALL_TARGET} and fpr<{FPR_MAX} on OOF',
        'main_threshold': round(float(feasible.loc[feasible['threshold'] == thr, 'threshold'].iloc[0]), 2)
                          if rule_applied == 'main' else None,
        'min_recall_fold_at_main': round(min_recall_main, 4),
        'fallback_rule': f'if min fold recall < 0.85 use {FALLBACK_THRESHOLD}',
        'rule_applied': rule_applied,
        'threshold': thr,
        'feasible_interval': [float(feasible['threshold'].min()), float(feasible['threshold'].max())],
        'oof_metrics': {k: round(float(oof_metrics[k]), 4)
                        for k in ['pr_auc', 'recall', 'precision', 'fpr']},
        'fold_stability': stability,
        'test_status': 'not used for selection; single evaluation planned',
    }

    out = ROOT / 'docs' / 'final_config.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')

    table.to_csv(ROOT / 'docs' / 'threshold_table_oof.csv', index=False)

    print('допустимый интервал порогов', config['feasible_interval'])
    print('основной порог по правилу', config['main_threshold'])
    print('минимальный Recall по фолдам при основном пороге', round(min_recall_main, 4))
    print('применено правило', rule_applied)
    print('итоговый порог', thr)
    print('метрики на OOF при пороге', config['oof_metrics'])
    print('устойчивость по фолдам', stability)
    print('сохранено:', out)


if __name__ == '__main__':
    main()