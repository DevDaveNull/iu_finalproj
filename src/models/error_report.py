"""Анализ ошибок финальной модели на OOF-предсказаниях dev-выборки (80 двигателей). 
Чтобы потом в отчёт вставить нужен

"""
import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from src.models.baseline import cross_validate, error_analysis

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)


def main():  # pragma: no cover
    final = json.loads((ROOT / 'docs' / 'final_protocol.json').read_text(encoding='utf-8'))
    threshold = final['threshold']
    dev_ids = set(range(1, 101)) - set(final['holdout_engines'])

    engine = create_engine(DATABASE_URL)
    train = pd.read_sql_table('train_fd001', engine, schema='features')
    dev = train[train['unit_id'].isin(dev_ids)]

    _, oof = cross_validate(dev, threshold=threshold)
    detail, per_engine = error_analysis(oof, threshold=threshold)

    # Пропущенные отказы (показывает, где в окне модель ошибается)
    pos = detail[detail['target'] == 1]
    recall_by_rul = pos.groupby('rul')['pred'].mean().round(3)
    fp_by_rul = detail[(detail['target'] == 0) & (detail['pred'] == 1)]['rul'].value_counts().sort_index()

    total_fn = int((detail['type'] == 'FN').sum())
    total_fp = int((detail['type'] == 'FP').sum())
    fn_engines = per_engine.sort_values('FN', ascending=False)

    out = {
        'threshold': threshold,
        'dev_engines': len(dev_ids),
        'dev_positives': int(detail['target'].sum()),
        'total_fn': total_fn,
        'total_fp': total_fp,
        'recall_by_rul': {int(k): float(v) for k, v in recall_by_rul.items()},
        'fp_by_rul': {int(k): int(v) for k, v in fp_by_rul.items()},
        'engines_by_fn': fn_engines.reset_index().to_dict('records'),
        'note': 'OOF-предсказания на 80 dev-двигателях; холдаут не используется',
    }
    out_path = ROOT / 'docs' / 'error_analysis.json'
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    print('FN всего:', total_fn, '| FP всего:', total_fp)
    print('Recall по RUL (0..7):')
    print(recall_by_rul.loc[0:7].to_string())
    print('сохранено:', out_path)


if __name__ == '__main__':
    main()

def recall_and_fp_by_rul(oof_df, threshold):
    """Recall по остатку ресурса и число ложных тревог по остатку (чистая функция, для тестов)."""
    d = oof_df.copy()
    d['pred'] = (d['proba'] >= threshold).astype(int)
    pos = d[d['target'] == 1]
    recall = pos.groupby('rul')['pred'].mean().round(3)
    fp = d[(d['target'] == 0) & (d['pred'] == 1)]['rul'].value_counts().sort_index()
    return recall, fp
