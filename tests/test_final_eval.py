import numpy as np
import pandas as pd

from src.models.final_eval import calibration_summary, check_consistency, engine_errors, error_by_rul


def make_hold():
    rows = []
    for u in [1, 2]:
        for c in range(1, 11):
            rul = 10 - c
            rows.append({'unit_id': u, 'cycle': c, 'rul': rul, 'target': int(rul <= 7)})
    return pd.DataFrame(rows)


def test_error_by_rul_perfect_detection_has_no_fp():
    df = make_hold()
    proba = np.where(df['target'] == 1, 0.9, 0.1)
    recall, fp = error_by_rul(df, proba, 0.5)
    assert all(v == 1.0 for v in recall.values())
    assert fp == {}


def test_error_by_rul_counts_false_alarms_far_from_failure():
    df = make_hold()
    proba = np.full(len(df), 0.1)
    proba[(df['rul'] == 9).to_numpy()] = 0.9
    _, fp = error_by_rul(df, proba, 0.5)
    assert fp == {9: 2}


def test_error_by_rul_recall_reflects_missed_failures():
    df = make_hold()
    proba = np.where((df['target'] == 1) & (df['rul'] == 0), 0.9, 0.1)
    recall, _ = error_by_rul(df, proba, 0.5)
    assert recall[0] == 1.0
    assert recall[1] == 0.0


def test_engine_errors_detects_engine_without_alert():
    df = make_hold()
    proba = np.where((df['unit_id'] == 1) & (df['target'] == 1), 0.9, 0.1)
    table, missed = engine_errors(df, proba, 0.5)
    assert missed == [2]
    row1 = next(r for r in table if r['unit_id'] == 1)
    assert row1['FN'] == 0


def test_calibration_ece_for_two_perfect_bins():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.05, 0.95, 0.95])
    out = calibration_summary(y, p)
    assert abs(out['ece'] - 0.05) < 1e-9
    assert len(out['bins']) == 2


def test_consistency_passes_on_equal_values():
    computed = {'pr_auc': 0.92291, 'recall': 0.93125, 'precision': 0.71982, 'fpr': 0.01416,
                'tp': 149, 'fp': 58, 'fn': 11, 'tn': 4023}
    ref = {'pr_auc': 0.9229, 'recall': 0.9313, 'precision': 0.7198, 'fpr': 0.0142,
           'tp': 149, 'fp': 58, 'fn': 11, 'tn': 4023}
    _, ok = check_consistency(computed, ref)
    assert ok is True


def test_consistency_detects_mismatch():
    computed = {'pr_auc': 0.9229, 'recall': 0.90, 'precision': 0.7198, 'fpr': 0.0142,
                'tp': 149, 'fp': 58, 'fn': 11, 'tn': 4023}
    ref = {'pr_auc': 0.9229, 'recall': 0.9313, 'precision': 0.7198, 'fpr': 0.0142,
           'tp': 149, 'fp': 58, 'fn': 11, 'tn': 4023}
    table, ok = check_consistency(computed, ref)
    assert ok is False
    assert table['recall']['ok'] is False
