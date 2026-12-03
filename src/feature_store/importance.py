"""расчёт важности признаков финальной модели по коэффициентам логистической регрессии.

    python -m src.feature_store.importance
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from src.models.load_model import load_final_model

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)


def main():
    model, feats = load_final_model()
    coef = model.named_steps['logisticregression'].coef_[0]

    table = pd.DataFrame({'feature': feats, 'coef': coef})
    table['abs_coef'] = table['coef'].abs()
    table = table.sort_values('abs_coef', ascending=False).reset_index(drop=True)
    table['rank'] = table.index + 1

    # Вклад группы: базовый признак против окон одного датчика
    table['base_sensor'] = table['feature'].str.extract(r'^(sensor_\d+|op_setting_\d+)')[0]
    group_share = table.groupby('base_sensor')['abs_coef'].sum().sort_values(ascending=False)

    out = {
        'method': 'coefficients of LogisticRegression on standardized features',
        'top30': table.head(30).to_dict('records'),
        'share_by_base_sensor': {k: round(float(v), 4) for k, v in group_share.items()},
        'n_features': len(feats),
    }
    out_path = ROOT / 'docs' / 'feature_importance.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    print(table.head(15)[['rank', 'feature', 'coef']].to_string(index=False))
    print()
    print('Вклад по датчикам (сумма |coef| окон и базового признака):')
    print(group_share.round(3).head(10).to_string())
    print('сохранено:', out_path)


if __name__ == '__main__':
    main()