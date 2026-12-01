"""Сравнение алгоритмов и подбор гиперпараметров на одних и тех же фолдах GroupKFold.

"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.tree import DecisionTreeClassifier
from sqlalchemy import create_engine

from src.models.baseline import SEED, cross_validate, make_logreg

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)

MODELS = {
    'logreg': lambda **p: make_logreg(**p),
    'decision_tree': lambda **p: DecisionTreeClassifier(
        **{'class_weight': 'balanced', 'random_state': SEED, **p}),
    'random_forest': lambda **p: RandomForestClassifier(
        **{'n_estimators': 300, 'class_weight': 'balanced', 'n_jobs': -1,
           'random_state': SEED, **p}),
    'hist_gb': lambda **p: HistGradientBoostingClassifier(
        **{'class_weight': 'balanced', 'early_stopping': False,
           'random_state': SEED, **p}),
}

# 2–3 значимых параметра на модель
GRIDS = {
    'logreg': {'C': [0.01, 0.1, 1.0, 10.0]},
    'decision_tree': {'max_depth': [4, 8, 12, 16], 'min_samples_leaf': [5, 20, 50]},
    'random_forest': {'max_depth': [6, 12, None], 'min_samples_leaf': [1, 5, 20]},
    'hist_gb': {'learning_rate': [0.05, 0.1], 'max_iter': [200, 400], 'max_leaf_nodes': [15, 31]},
}


def load_train():
    engine = create_engine(DATABASE_URL)
    return pd.read_sql_table('train_fd001', engine, schema='features')


def evaluate(name, train_df, **params):
    """Фолды одной модели с заданными параметрами."""
    folds, _ = cross_validate(train_df, factory=lambda: MODELS[name](**params))
    return folds


def summarize(folds):
    return {
        'pr_auc_mean': round(float(folds['pr_auc'].mean()), 4),
        'pr_auc_std': round(float(folds['pr_auc'].std()), 4),
        'recall_mean': round(float(folds['recall'].mean()), 4),
        'precision_mean': round(float(folds['precision'].mean()), 4),
        'fpr_mean': round(float(folds['fpr'].mean()), 4),
    }


def run_default(train_df):
    results, rows = {}, []
    for name in MODELS:
        folds = evaluate(name, train_df)
        s = summarize(folds)
        results[name] = {'params': {}, 'summary': s, 'folds': folds.to_dict('records')}
        rows.append({'model': name, **s})
    print(pd.DataFrame(rows).to_string(index=False))
    out = ROOT / 'docs' / 'compare_default.json'
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print('сохранено:', out)


def run_tune(train_df):
    results = {}
    for name, grid in GRIDS.items():
        table = []
        for params in ParameterGrid(grid):
            folds = evaluate(name, train_df, **params)
            table.append({'params': params, **summarize(folds)})
            print(name, params, 'pr_auc_mean =', table[-1]['pr_auc_mean'])
        table.sort(key=lambda r: r['pr_auc_mean'], reverse=True)
        results[name] = {'best': table[0], 'all': table}
    out = ROOT / 'docs' / 'tuning_cv.json'
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print('сохранено:', out)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'default'
    if mode not in ('default', 'tune'):
        sys.exit('использование: python -m src.models.compare [default|tune]')
    train = load_train()
    if mode == 'default':
        run_default(train)
    else:
        run_tune(train)