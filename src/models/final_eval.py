"""Глубокая оценка финальной модели на холдауте (только чтение).
Модель не обучается, порог не меняется. 

"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sqlalchemy import create_engine

from src.models.baseline import binary_metrics
from src.models.load_model import load_final_model
from src.models.protocol import bootstrap_ci

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)
TOL = 1e-4          # допуск сверки с протоколом (протокол хранит 4 знака)
N_BINS = 10
OUT_PATH = ROOT / 'docs' / 'final_eval.json'


def error_by_rul(df, proba, thr):
    """Recall по RUL (доля пропущенных отказов) и число ложных тревог по RUL."""
    d = df[['unit_id', 'cycle', 'rul', 'target']].copy()
    d['pred'] = (np.asarray(proba) >= thr).astype(int)
    pos = d[d['target'] == 1]
    recall = pos.groupby('rul')['pred'].mean()
    fp = d[(d['target'] == 0) & (d['pred'] == 1)].groupby('rul').size()
    return (
        {int(k): round(float(v), 3) for k, v in recall.items()},
        {int(k): int(v) for k, v in fp.items()},
    )


def engine_errors(df, proba, thr):
    """Пропущенные отказы и ложные тревоги по каждому двигателю холдаута."""
    d = df[['unit_id', 'cycle', 'rul', 'target']].copy()
    d['pred'] = (np.asarray(proba) >= thr).astype(int)
    d['type'] = np.select(
        [(d['target'] == 1) & (d['pred'] == 1), (d['target'] == 1) & (d['pred'] == 0),
         (d['target'] == 0) & (d['pred'] == 1)],
        ['TP', 'FN', 'FP'], default='TN')
    table = d.groupby('unit_id')['type'].value_counts().unstack(fill_value=0)
    for col in ['TP', 'FN', 'FP', 'TN']:
        if col not in table:
            table[col] = 0
    table = table[['TP', 'FN', 'FP', 'TN']].sort_values('FN', ascending=False)
    # двигатели, у которых ни одна строка периода отказа не получила тревоги
    alerted = d[(d['target'] == 1) & (d['pred'] == 1)]['unit_id'].unique()
    missed = sorted(set(d.loc[d['target'] == 1, 'unit_id']) - set(alerted))
    return table.reset_index().to_dict('records'), [int(u) for u in missed]


def calibration_summary(y, p, n_bins=N_BINS):
    """Надёжность вероятностей: в каждой корзине средняя предсказанная вероятность
    и доля отказов, а также ECE (взвешенная средняя |предсказано − наблюдено|)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        gap = abs(float(p[m].mean()) - float(y[m].mean()))
        ece += m.sum() / len(p) * gap
        rows.append({
            'bin': f'{edges[b]:.1f}-{edges[b + 1]:.1f}',
            'n': int(m.sum()),
            'mean_pred': round(float(p[m].mean()), 4),
            'observed_rate': round(float(y[m].mean()), 4),
        })
    return {'bins': rows, 'ece': round(float(ece), 4),
            'brier': round(float(brier_score_loss(y, p)), 4)}


def check_consistency(computed, reference, tol=TOL):
    """Сверка метрик с протоколом. Возвращает (таблица проверок, все ли совпали)."""
    out = {}
    for k in ['pr_auc', 'recall', 'precision', 'fpr']:
        value = round(float(computed[k]), 4)
        out[k] = {'computed': value, 'reference': reference[k],
                  'ok': bool(abs(value - reference[k]) <= tol)}
    for k in ['tp', 'fp', 'fn', 'tn']:
        out[k] = {'computed': int(computed[k]), 'reference': int(reference[k]),
                  'ok': int(computed[k]) == int(reference[k])}
    return out, all(v['ok'] for v in out.values())


def load_holdout():
    holdout = json.loads((ROOT / 'docs' / 'holdout_split.json').read_text(encoding='utf-8'))['holdout_engines']
    engine = create_engine(DATABASE_URL)
    df = pd.read_sql_table('train_fd001', engine, schema='features')
    engine.dispose()
    return df[df['unit_id'].isin(holdout)].sort_values(['unit_id', 'cycle']).reset_index(drop=True)


def main():  # pragma: no cover
    protocol = json.loads((ROOT / 'docs' / 'final_protocol.json').read_text(encoding='utf-8'))
    thr = protocol['threshold']

    try:
        model, feats = load_final_model()
    except Exception as e:  # например, AttributeError при несовпадении версий scikit-learn
        sys.exit(f'модель не загружается: {type(e).__name__}: {e}\n'
                 'запустите в окружении из requirements.txt (scikit-learn 1.9.1)')

    hold = load_holdout()
    y = hold['target'].to_numpy()
    proba = model.predict_proba(hold[feats])[:, 1]

    metrics = binary_metrics(y, proba, thr)
    ci = bootstrap_ci(hold, proba, thr)
    consistency, all_ok = check_consistency(metrics, protocol['holdout_metrics'])
    recall_rul, fp_rul = error_by_rul(hold, proba, thr)
    engines, missed = engine_errors(hold, proba, thr)
    calib = calibration_summary(y, proba)

    result = {
        'role': 'описание финальной модели на холдауте; модель и порог не меняются',
        'threshold': thr,
        'holdout_engines': int(hold['unit_id'].nunique()),
        'holdout_rows': int(len(hold)),
        'holdout_positives': int(y.sum()),
        'metrics': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
        'bootstrap_ci95': ci,
        'consistency_with_protocol': consistency,
        'consistency_ok': all_ok,
        'recall_by_rul': recall_rul,
        'fp_by_rul': fp_rul,
        'engines': engines,
        'engines_without_alert_before_failure': missed,
        'calibration': calib,
    }
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

    print(f"холдаут: двигателей {result['holdout_engines']}, строк {result['holdout_rows']}, "
          f"положительных {result['holdout_positives']}, порог {thr}")
    print('\n== Сверка с docs/final_protocol.json')
    for k, v in consistency.items():
        print(f"{k}: вычислено {v['computed']}, протокол {v['reference']}, {'OK' if v['ok'] else 'РАСХОЖДЕНИЕ'}")
    if not all_ok:
        print('\nРАСХОЖДЕНИЕ: метрики не совпадают с протоколом. Проверьте версии библиотек, '
              'прежде чем писать цифры в отчёт.')

    print('\n== Доверительные интервалы (бутстрап по двигателям)')
    print(ci)
    print('\n== Recall по RUL:', recall_rul)
    print('== Ложные тревоги по RUL:', fp_rul)
    print('== Двигатели без тревоги в периоде отказа:', missed or 'нет')
    print('\n== Двигатели с наибольшим числом пропусков (топ-5)')
    for row in engines[:5]:
        print(row)
    print(f"\n== Калибровка: ECE {calib['ece']}, Brier {calib['brier']}")
    for row in calib['bins']:
        print(row)
    print('\nсохранено:', OUT_PATH)
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())