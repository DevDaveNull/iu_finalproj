import pandas as pd

from src.models.compare import compare_to_base, summarize


def make_folds(recall, fpr, pr_auc=0.9):
    return pd.DataFrame({'pr_auc': [pr_auc] * 5, 'recall': [recall] * 5,
                         'precision': [0.7] * 5, 'fpr': [fpr] * 5})


def fx(recall, fpr):
    return {'recall': recall, 'precision': 0.7, 'fpr': fpr}


def test_meets_fixed_when_op_point_passes():
    s = summarize(make_folds(0.9, 0.01), {'fixed': fx(0.9, 0.01), 'own': None})
    assert s['meets_fixed'] is True


def test_fails_fixed_when_recall_below_085():
    s = summarize(make_folds(0.9, 0.01), {'fixed': fx(0.8, 0.01), 'own': None})
    assert s['meets_fixed'] is False


def test_fails_fixed_when_fpr_at_or_above_015():
    s = summarize(make_folds(0.9, 0.2), {'fixed': fx(0.9, 0.15), 'own': None})
    assert s['meets_fixed'] is False


def test_own_none_marks_not_met():
    s = summarize(make_folds(0.9, 0.01), {'fixed': fx(0.9, 0.01), 'own': None})
    assert s['own_threshold'] is None
    assert s['meets_own'] is False


def test_own_threshold_used_when_present():
    own = {'threshold': 0.42, 'recall': 0.9, 'precision': 0.6, 'fpr': 0.05}
    s = summarize(make_folds(0.9, 0.05), {'fixed': fx(0.5, 0.05), 'own': own})
    assert s['own_threshold'] == 0.42
    assert s['meets_own'] is True
    assert s['meets_fixed'] is False


def test_compare_to_base_sign_and_mean():
    entries = {
        'logreg': {'pr_auc_by_fold': [0.90, 0.91, 0.89, 0.90, 0.92]},
        'better': {'pr_auc_by_fold': [0.92, 0.93, 0.91, 0.92, 0.94]},
    }
    vs = compare_to_base(entries)
    assert abs(vs['better']['diff_mean'] - 0.02) < 1e-9
    assert all(d > 0 for d in vs['better']['diff_by_fold'])


def test_compare_to_base_skips_base_model():
    entries = {
        'logreg': {'pr_auc_by_fold': [0.9, 0.91, 0.89, 0.9, 0.92]},
        'other': {'pr_auc_by_fold': [0.8, 0.81, 0.79, 0.8, 0.82]},
    }
    assert set(compare_to_base(entries)) == {'other'}
