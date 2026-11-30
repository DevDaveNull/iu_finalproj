"""Правило выбора порога по OOF-предсказаниям. Вызывается из protocol.py.

Финальный протокол выполняет src/models/protocol.py.
"""
import numpy as np
import pandas as pd

from src.models.baseline import binary_metrics

RECALL_TARGET = 0.88   # запас 0.03 над требованием 0.85
FPR_MAX = 0.15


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