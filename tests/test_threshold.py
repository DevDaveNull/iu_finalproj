import numpy as np
import pandas as pd
import pytest

from src.models.threshold import choose_threshold, threshold_table


def test_threshold_table_covers_grid():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    table = threshold_table(y, p)
    assert table['threshold'].min() == pytest.approx(0.05)
    assert table['threshold'].max() == pytest.approx(0.95)
    assert len(table) == 91


def test_choose_threshold_maximizes_precision_under_constraints():
    table = pd.DataFrame({
        'threshold': [0.5, 0.7, 0.9],
        'recall':    [0.95, 0.90, 0.80],
        'precision': [0.60, 0.75, 0.90],
        'fpr':       [0.02, 0.01, 0.005],
    })
    thr, feasible = choose_threshold(table)
    # при recall >= 0.88 подходят 0.5 и 0.7; максимум precision у 0.7
    assert thr == 0.7


def test_choose_threshold_raises_when_infeasible():
    table = pd.DataFrame({
        'threshold': [0.5], 'recall': [0.5], 'precision': [0.5], 'fpr': [0.5],
    })
    with pytest.raises(ValueError):
        choose_threshold(table)