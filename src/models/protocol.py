"""Так как тестовый набор содержит слишком мало положительных примеров для надёжной оценки модели, то
делаем холдаут 20 двигателей, порог по OOF на остальных 80, однократная оценка.
"""

import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from src.models.baseline import SEED, binary_metrics, cross_validate, fit_full
from src.models.threshold import FPR_MAX, RECALL_TARGET, choose_threshold, threshold_table

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)
HOLDOUT_N = 20
RECALL_MIN_FOLD = 0.85
FALLBACK_THRESHOLD = 0.80
SPLIT_PATH = ROOT / 'docs' / 'holdout_split.json'
FINAL_PATH = ROOT / 'docs' / 'final_protocol.json'
MODELS_DIR = ROOT / 'models'


def get_split(train):
    """Холдаут фиксируется один раз и сохраняется. При повторном запуске берётся тот же."""
    if SPLIT_PATH.exists():
        holdout_ids = json.loads(SPLIT_PATH.read_text(encoding='utf-8'))['holdout_engines']
    else:
        rng = np.random.default_rng(SEED)
        ids = np.sort(train['unit_id'].unique())
        holdout_ids = sorted(int(x) for x in rng.choice(ids, size=HOLDOUT_N, replace=False))
        SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_PATH.write_text(
            json.dumps({'seed': SEED, 'holdout_engines': holdout_ids}, indent=2),
            encoding='utf-8')
    mask = train['unit_id'].isin(holdout_ids)
    return train[~mask].copy(), train[mask].copy(), holdout_ids


def bootstrap_ci(df, proba, threshold, n_boot=1000):
    """Доверительные интервалы Recall и FPR"""
    rng = np.random.default_rng(SEED)
    y = df['target'].to_numpy()
    uid = df['unit_id'].to_numpy()
    engines = np.unique(uid)
    rows_of = {e: np.flatnonzero(uid == e) for e in engines}
    recalls, fprs = [], []
    for _ in range(n_boot):
        sample = rng.choice(engines, size=len(engines), replace=True)
        idx = np.concatenate([rows_of[e] for e in sample])
        if y[idx].sum() == 0:
            continue
        m = binary_metrics(y[idx], proba[idx], threshold)
        recalls.append(m['recall'])
        fprs.append(m['fpr'])
    return {
        'recall_ci95': [round(float(np.percentile(recalls, 2.5)), 4),
                        round(float(np.percentile(recalls, 97.5)), 4)],
        'fpr_ci95': [round(float(np.percentile(fprs, 2.5)), 4),
                     round(float(np.percentile(fprs, 97.5)), 4)],
        'bootstrap_samples_used': len(recalls),
    }


def main():
    if FINAL_PATH.exists():
        sys.exit('Финальная оценка уже выполнена (docs/final_protocol.json). Повторный запуск запрещён.')

    engine = create_engine(DATABASE_URL)
    train = pd.read_sql_table('train_fd001', engine, schema='features')
    dev, hold, holdout_ids = get_split(train)

    print('dev: двигателей', dev['unit_id'].nunique(), '| положительных', int(dev['target'].sum()))
    print('holdout: двигателей', hold['unit_id'].nunique(), '| положительных', int(hold['target'].sum()))

    # 1. Порог выбирается только на dev (OOF по 80 двигателям)
    _, oof = cross_validate(dev)
    y_oof = oof['target'].to_numpy()
    p_oof = oof['proba'].to_numpy()
    table = threshold_table(y_oof, p_oof)
    thr, feasible = choose_threshold(table)

    folds_main, _ = cross_validate(dev, threshold=thr)
    min_recall_main = float(folds_main['recall'].min())
    rule = 'main'
    if min_recall_main < RECALL_MIN_FOLD:
        thr, rule = FALLBACK_THRESHOLD, 'fallback'

    folds, _ = cross_validate(dev, threshold=thr)
    oof_m = binary_metrics(y_oof, p_oof, thr)

    # 2. Финальная модель обучается только на dev
    model, feats = fit_full(dev)

    # 3. Однократная оценка на холдауте
    proba_hold = model.predict_proba(hold[feats])[:, 1]
    hold_m = binary_metrics(hold['target'].to_numpy(), proba_hold, thr)
    ci = bootstrap_ci(hold, proba_hold, thr)

    # 4. Сохранение модели и версий
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / 'final_model.joblib')
    (MODELS_DIR / 'final_model_features.json').write_text(
        json.dumps(feats, ensure_ascii=False, indent=2), encoding='utf-8')
    env = {
        'python': sys.version.split()[0],
        'packages': {p: version(p) for p in ['pandas', 'numpy', 'scikit-learn', 'sqlalchemy', 'joblib']},
    }
    (MODELS_DIR / 'environment.json').write_text(
        json.dumps(env, ensure_ascii=False, indent=2), encoding='utf-8')

    # 5. Протокол и результаты
    result = {
        'protocol': 'holdout 20 engines; threshold on OOF of 80 remaining engines; single holdout evaluation',
        'seed': SEED,
        'holdout_engines': holdout_ids,
        'dev_engines': int(dev['unit_id'].nunique()),
        'dev_positives': int(dev['target'].sum()),
        'threshold_rule': f'max precision with recall>={RECALL_TARGET} and fpr<{FPR_MAX} on OOF(dev)',
        'feasible_interval_dev': [float(feasible['threshold'].min()), float(feasible['threshold'].max())],
        'min_recall_fold_at_main': round(min_recall_main, 4),
        'fallback_rule': f'if min fold recall < {RECALL_MIN_FOLD} use {FALLBACK_THRESHOLD}',
        'rule_applied': rule,
        'threshold': thr,
        'features_count': len(feats),
        'oof_dev_metrics': {k: round(float(oof_m[k]), 4) for k in ['pr_auc', 'recall', 'precision', 'fpr']},
        'fold_stability_dev': {
            'recall_min': round(float(folds['recall'].min()), 4),
            'recall_max': round(float(folds['recall'].max()), 4),
            'fpr_min': round(float(folds['fpr'].min()), 4),
            'fpr_max': round(float(folds['fpr'].max()), 4),
        },
        'holdout_positives': int(hold['target'].sum()),
        'holdout_metrics': {
            **{k: round(float(hold_m[k]), 4) for k in ['pr_auc', 'recall', 'precision', 'fpr']},
            **{k: int(hold_m[k]) for k in ['tp', 'fp', 'fn', 'tn']},
        },
        'holdout_bootstrap': ci,
        'model_file': 'models/final_model.joblib',
    }
    FINAL_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

    print('порог', thr, '| правило:', rule)
    print('Out-of-Fold предсказания на dev ', result['oof_dev_metrics'])
    print('holdout', result['holdout_metrics'])
    print('доверительные интервалы holdout ', ci)
    print('сохранено ', FINAL_PATH)


if __name__ == '__main__':
    main()