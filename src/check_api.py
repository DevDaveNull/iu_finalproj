"""Проверка корректности работы API с моделью на строке features.train_fd001."""
import os

import pandas as pd
from sqlalchemy import create_engine

from api.main import model, feats, predict, PredictRequest, Reading

engine = create_engine(os.getenv(
    'DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db'))
raw = pd.read_sql_table('train_fd001', engine, schema='raw')
feat = pd.read_sql_table('train_fd001', engine, schema='features')

uid, cyc = int(raw['unit_id'].min()), 50
hist = raw[(raw['unit_id'] == uid) & (raw['cycle'] <= cyc)]

req = PredictRequest(engine_id=uid, readings=[
    Reading(cycle=int(r.cycle),
            op_settings=[r.op_setting_1, r.op_setting_2, r.op_setting_3],
            sensors=[getattr(r, f'sensor_{i}') for i in range(1, 22)])
    for r in hist.itertuples()
])
api_p = predict(req)['probability']

row = feat[(feat['unit_id'] == uid) & (feat['cycle'] == cyc)][feats]
ref_p = float(model.predict_proba(row)[:, 1][0])

print(f'API {api_p:.6f}, модель на features {ref_p:.6f}, разница {abs(api_p - ref_p):.2e}')
assert abs(api_p - ref_p) < 1e-6, 'API расходится с обучением'
print('согласованность признаков на обучении и в реализованном API подтверждена')