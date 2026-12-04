import numpy as np
import pandas as pd

from src.models.baseline import cross_validate

METRICS = ['pr_auc', 'recall', 'precision', 'fpr']


def make_dev(n_engines=10, cycles=30, seed=0):
    """Синтетические двигатели: признак x1 связан с отказом, x2 — шум."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_engines + 1):
        for c in range(1, cycles + 1):
            rul = cycles - c
            rows.append({
                'unit_id': u, 'cycle': c, 'rul': rul,
                'target': int(rul <= 7),
                'x1': -rul + rng.normal(scale=0.5),
                'x2': rng.normal(),
            })
    return pd.DataFrame(rows)


def test_default_output_has_no_train_columns():
    folds, _ = cross_validate(make_dev())
    assert not any(c.startswith('train_') for c in folds.columns)


def test_with_train_adds_train_metrics_for_every_fold():
    folds, _ = cross_validate(make_dev(), with_train=True)
    assert len(folds) == 5
    for k in METRICS:
        assert k in folds.columns
        assert f'train_{k}' in folds.columns


def test_train_part_is_larger_than_test_part():
    # в каждом фолде обучение занимает 4/5 двигателей, тест 1/5
    folds, _ = cross_validate(make_dev(), with_train=True)
    train_total = folds[['train_tp', 'train_fp', 'train_fn', 'train_tn']].sum(axis=1)
    test_total = folds[['tp', 'fp', 'fn', 'tn']].sum(axis=1)
    assert (train_total > test_total).all()


def test_signal_feature_gives_high_test_pr_auc():
    folds, _ = cross_validate(make_dev(), with_train=True)
    assert folds['pr_auc'].mean() > 0.8