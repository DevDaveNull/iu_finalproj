"""Baseline-модель: логистическая регрессия с кросс-валидацией по двигателям."""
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


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight='balanced', max_iter=2000, random_state=SEED),
    )


def binary_metrics(y_true, proba, threshold=0.5):
    """Метрики классификации. Порог по умолчанию 0.5, подбор порога делается отдельно."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        'pr_auc': float(average_precision_score(y_true, proba)),
        'recall': float(tp / (tp + fn)) if (tp + fn) else 0.0,
        'precision': float(tp / (tp + fp)) if (tp + fp) else 0.0,
        'fpr': float(fp / (fp + tn)) if (fp + tn) else 0.0,
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
    }


def cross_validate(train_df, threshold=0.5):
    """GroupKFold по двигателям. Возвращает метрики по каждому фолду и OOF-предсказания."""
    feats = get_feature_cols(train_df)
    X = train_df[feats]
    y = train_df['target']
    groups = train_df['unit_id']

    oof = np.zeros(len(train_df))
    fold_rows = []
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups), start=1):
        model = make_model().fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[va])[:, 1]
        oof[va] = proba
        m = binary_metrics(y.iloc[va], proba, threshold)
        m['fold'] = fold
        fold_rows.append(m)

    folds = pd.DataFrame(fold_rows)
    oof_df = train_df[['unit_id', 'cycle', 'rul', 'target']].copy()
    oof_df['proba'] = oof
    return folds, oof_df


def fit_full(train_df):
    """Финальная модель на всём train (используется для теста, порог не меняется)."""
    feats = get_feature_cols(train_df)
    return make_model().fit(train_df[feats], train_df['target']), feats


def error_analysis(oof_df, threshold=0.5):
    """Ошибки на OOF: пропущенные отказы (FN) и ложные тревоги (FP) по двигателям."""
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