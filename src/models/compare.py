"""Сравнение алгоритмов и подбор гиперпараметров на одних и тех же фолдах GroupKFold.

Только dev (80 двигателей). Холдаут из docs/holdout_split.json не используется.
Все модели оцениваются на одних и тех же фолдах GroupKFold(5) по двигателям.

Важно. Подбор гиперпараметров (tune) выбирает лучшую конфигурацию по тем же фолдам,
по которым сообщается её PR-AUC. Оценка поэтому оптимистична. Собственный порог модели
тоже выбирается по OOF, по которым считаются метрики, и тоже оптимистичен.
Честная оценка требует вложенной кросс-валидации или нового набора двигателей.

    python -m src.models.compare default   # сравнение с параметрами по умолчанию
    python -m src.models.compare tune      # подбор гиперпараметров по сетке
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.tree import DecisionTreeClassifier
from sqlalchemy import create_engine

from src.models.baseline import SEED, binary_metrics, cross_validate, make_logreg
from src.models.threshold import choose_threshold, threshold_table

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)
OP_THRESHOLD = 0.87        # рабочий порог проекта (docs/final_protocol.json)
RECALL_MIN = 0.85          # требование задания
FPR_MAX = 0.15             # требование задания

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


def load_dev():
    holdout = json.loads((ROOT / 'docs' / 'holdout_split.json').read_text(encoding='utf-8'))['holdout_engines']
    engine = create_engine(DATABASE_URL)
    df = pd.read_sql_table('train_fd001', engine, schema='features')
    engine.dispose()
    return df[~df['unit_id'].isin(holdout)].sort_values(['unit_id', 'cycle']).reset_index(drop=True)


def evaluate(name, df, **params):
    """Фолды модели и метрики OOF: при фиксированном пороге и при пороге модели.

    Собственный порог выбирается правилом threshold.py. Если правило невыполнимо, own = None.
    """
    folds, oof = cross_validate(df, factory=lambda: MODELS[name](**params))
    y, p = oof['target'].to_numpy(), oof['proba'].to_numpy()
    ops = {'fixed': binary_metrics(y, p, OP_THRESHOLD)}
    try:
        thr, _ = choose_threshold(threshold_table(y, p))
        ops['own'] = {'threshold': thr, **binary_metrics(y, p, thr)}
    except ValueError:
        ops['own'] = None
    return folds, ops


def summarize(folds, ops):
    fx = ops['fixed']
    s = {
        'pr_auc_mean': round(float(folds['pr_auc'].mean()), 4),
        'pr_auc_std': round(float(folds['pr_auc'].std()), 4),
        'recall_mean': round(float(folds['recall'].mean()), 4),
        'precision_mean': round(float(folds['precision'].mean()), 4),
        'fpr_mean': round(float(folds['fpr'].mean()), 4),
        'op_threshold': OP_THRESHOLD,
        'op_recall_oof': round(float(fx['recall']), 4),
        'op_precision_oof': round(float(fx['precision']), 4),
        'op_fpr_oof': round(float(fx['fpr']), 4),
        'meets_fixed': bool(fx['recall'] >= RECALL_MIN and fx['fpr'] < FPR_MAX),
    }
    own = ops['own']
    if own is None:
        s.update({'own_threshold': None, 'own_recall_oof': None, 'own_precision_oof': None,
                  'own_fpr_oof': None, 'meets_own': False})
    else:
        s.update({
            'own_threshold': round(float(own['threshold']), 2),
            'own_recall_oof': round(float(own['recall']), 4),
            'own_precision_oof': round(float(own['precision']), 4),
            'own_fpr_oof': round(float(own['fpr']), 4),
            'meets_own': bool(own['recall'] >= RECALL_MIN and own['fpr'] < FPR_MAX),
        })
    return s


def compare_to_base(entries, base='logreg'):
    """Парное сравнение PR-AUC с базовой моделью по фолдам.

    При 5 фолдах t-тест даёт лишь грубую оценку; использовать как ориентир, не как доказательство.
    """
    base_ap = entries[base]['pr_auc_by_fold']
    out = {}
    for name, e in entries.items():
        if name == base:
            continue
        ap = e['pr_auc_by_fold']
        diff = [a - b for a, b in zip(ap, base_ap)]
        p = stats.ttest_rel(ap, base_ap).pvalue
        out[name] = {
            'diff_mean': round(float(pd.Series(diff).mean()), 4),
            'diff_by_fold': [round(x, 4) for x in diff],
            'p_ttest': None if pd.isna(p) else round(float(p), 4),
        }
    return out


def print_table(entries):
    cols = ['pr_auc_mean', 'pr_auc_std', 'op_recall_oof', 'op_precision_oof', 'op_fpr_oof', 'meets_fixed',
            'own_threshold', 'own_recall_oof', 'own_precision_oof', 'own_fpr_oof', 'meets_own']
    table = pd.DataFrame.from_dict(
        {n: {k: e[k] for k in cols} for n, e in entries.items()}, orient='index')
    print(table.to_string())


def print_vs_base(vs):
    print('\nРазность PR-AUC относительно logreg (по фолдам):')
    for n, c in vs.items():
        print(f"{n}: среднее {c['diff_mean']:+.4f}, по фолдам {c['diff_by_fold']}, p={c['p_ttest']}")


def _json_default(o):
    return o.item() if hasattr(o, 'item') else str(o)


def run_default(df):
    entries = {}
    for name in MODELS:
        folds, ops = evaluate(name, df)
        entries[name] = {'params': {}, **summarize(folds, ops),
                         'pr_auc_by_fold': folds['pr_auc'].round(6).tolist(),
                         'folds': folds.to_dict('records')}
    print_table(entries)
    vs = compare_to_base(entries)
    print_vs_base(vs)

    out = ROOT / 'docs' / 'compare_dev.json'
    out.write_text(json.dumps({'op_threshold': OP_THRESHOLD, 'results': entries, 'vs_logreg': vs},
                              ensure_ascii=False, indent=2, default=_json_default), encoding='utf-8')
    print('сохранено:', out)


def run_tune(df):
    best, all_tables = {}, {}
    for name, grid in GRIDS.items():
        table = []
        for params in ParameterGrid(grid):
            folds, ops = evaluate(name, df, **params)
            row = {'params': params, **summarize(folds, ops),
                   'pr_auc_by_fold': folds['pr_auc'].round(6).tolist()}
            table.append(row)
            print(name, params, 'PR-AUC', row['pr_auc_mean'], flush=True)
        table.sort(key=lambda r: r['pr_auc_mean'], reverse=True)
        all_tables[name] = table
        best[name] = table[0]

    print('\nЛучшие конфигурации (выбор по тем же фолдам, оценка оптимистична):')
    print_table(best)
    vs = compare_to_base(best)
    print_vs_base(vs)

    out = ROOT / 'docs' / 'tuning_dev.json'
    out.write_text(json.dumps({
        'op_threshold': OP_THRESHOLD,
        'selection_note': 'конфигурация выбрана по тем же фолдам, по которым сообщается PR-AUC; '
                          'оценка оптимистична, честная оценка требует вложенной CV или нового набора двигателей',
        'best': best, 'all': all_tables, 'vs_logreg': vs,
    }, ensure_ascii=False, indent=2, default=_json_default), encoding='utf-8')
    print('сохранено:', out)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'default'
    if mode not in ('default', 'tune'):
        sys.exit('использование: python -m src.models.compare [default|tune]')
    dev = load_dev()
    print(f'dev: двигателей {dev["unit_id"].nunique()}, строк {len(dev)} (холдаут не использован)')
    if mode == 'default':
        run_default(dev)
    else:
        run_tune(dev)