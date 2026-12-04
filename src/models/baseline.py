"""Общая логика оценки кросс-валидация по двигателям, метрики, OOF-предсказания."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NON_FEATURES = ['unit_id', 'cycle', 'rul', 'target']
N_SPLITS = 5
SEED = 42


def get_feature_cols(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def make_logreg(**params):
    """Логистическая регрессия с масштабированием. Без параметров совпадает с финальной моделью."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(**{'class_weight': 'balanced', 'max_iter': 2000,
                              'random_state': SEED, **params}),
    )


def binary_metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        'pr_auc': float(average_precision_score(y_true, proba)),
        'recall': float(tp / (tp + fn)) if (tp + fn) else 0.0,
        'precision': float(tp / (tp + fp)) if (tp + fp) else 0.0,
        'fpr': float(fp / (fp + tn)) if (fp + tn) else 0.0,
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
    }


def cross_validate(train_df, threshold=0.5, factory=make_logreg, with_train=False):
    """GroupKFold по unit_id. factory() возвращает новую модель.

    Возвращает (метрики фолдов на test, OOF-предсказания). Если with_train=True,
    в метриках фолда добавляются поля train_* с метриками на обучающей части того же фолда.
    """
    feats = get_feature_cols(train_df)
    X, y, groups = train_df[feats], train_df['target'], train_df['unit_id']

    oof = np.zeros(len(train_df))
    rows = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(X, y, groups), start=1):
        model = factory().fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[va])[:, 1]
        oof[va] = proba
        m = binary_metrics(y.iloc[va], proba, threshold)
        m['fold'] = fold
        if with_train:
            p_tr = model.predict_proba(X.iloc[tr])[:, 1]
            mt = binary_metrics(y.iloc[tr], p_tr, threshold)
            m.update({f'train_{k}': v for k, v in mt.items()})
        rows.append(m)

    oof_df = train_df[['unit_id', 'cycle', 'rul', 'target']].copy()
    oof_df['proba'] = oof
    return pd.DataFrame(rows), oof_df


def fit_full(train_df, factory=make_logreg):
    """Модель на всём переданном train. Возвращает (модель, список признаков)."""
    feats = get_feature_cols(train_df)
    return factory().fit(train_df[feats], train_df['target']), feats


def error_analysis(oof_df, threshold=0.5):
    """FN и FP по двигателям: где модель пропускает отказы и где даёт ложные тревоги."""
    d = oof_df.copy()
    d['pred'] = (d['proba'] >= threshold).astype(int)
    d['type'] = np.select(
        [(d['target'] == 1) & (d['pred'] == 1), (d['target'] == 1) & (d['pred'] == 0),
         (d['target'] == 0) & (d['pred'] == 1)],
        ['TP', 'FN', 'FP'], default='TN')
    per_engine = d.groupby('unit_id')['type'].value_counts().unstack(fill_value=0)
    for col in ['TP', 'FN', 'FP', 'TN']:
        if col not in per_engine:
            per_engine[col] = 0
    return d, per_engine[['TP', 'FN', 'FP', 'TN']]