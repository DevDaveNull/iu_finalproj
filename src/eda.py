"""разведочный анализ данных

"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db',
)
KEY = ['unit_id', 'cycle']
HORIZON = 7        # как в build_features.py отказ в ближайшие 7 циклов
CORR_THR = 0.95
DOCS = ROOT / 'docs'
FIG_DIR = DOCS / 'figures'


def structure_summary(df):
    """Размер, типы, пропуски, дубликаты ключа, число циклов на двигатель."""
    cycles = df.groupby('unit_id')['cycle'].max()
    return {
        'rows': int(len(df)),
        'columns': int(df.shape[1]),
        'engines': int(df['unit_id'].nunique()),
        'max_cycle_per_engine': {
            'min': int(cycles.min()),
            'median': float(cycles.median()),
            'max': int(cycles.max()),
        },
        'dtypes': {c: str(t) for c, t in df.dtypes.items()},
        'nulls_total': int(df.isna().sum().sum()),
        'duplicate_keys': int(df.duplicated(KEY).sum()),
        'memory_mb': round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
    }


def numeric_summary(df, cols):
    """Описательная статистика, асимметрия и эксцесс для числовых признаков."""
    d = df[cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    d['skew'] = df[cols].skew()
    d['kurtosis'] = df[cols].kurt()
    d['nunique'] = df[cols].nunique()
    return d.round(6)


def categorical_summary(df):
    """Категориальные признаки. В C-MAPSS их нет, функция фиксирует это явно."""
    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    if not cat_cols:
        return {'columns': [], 'note': 'категориальных признаков нет, все признаки числовые'}
    detail = {}
    for c in cat_cols:
        vc = df[c].value_counts(normalize=True, dropna=False)
        detail[c] = {'nunique': int(df[c].nunique()), 'top': str(vc.index[0]),
                     'top_share': round(float(vc.iloc[0]), 4)}
    return {'columns': cat_cols, 'detail': detail}


def high_corr_pairs(corr, thr=CORR_THR):
    """Пары признаков с |r| выше порога, каждая пара один раз (верхний треугольник)."""
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    s = corr.abs().where(mask).stack()
    s = s[s > thr].sort_values(ascending=False)
    return pd.DataFrame({
        'feature_1': [i[0] for i in s.index],
        'feature_2': [i[1] for i in s.index],
        'abs_r': s.values.round(4),
    })


def target_correlation(df, feats, target='target'):
    """Корреляция каждого признака с целевой переменной, по убыванию |r|."""
    r = df[feats].corrwith(df[target])
    return r.reindex(r.abs().sort_values(ascending=False).index).round(4)


def iqr_outliers(df, cols, k=1.5):
    """Выбросы по правилу IQR. Только подсчёт, данные не меняются."""
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({'feature': c, 'q1': round(float(q1), 6), 'q3': round(float(q3), 6),
                     'lower': round(float(lo), 6), 'upper': round(float(hi), 6),
                     'n_outliers': n, 'share': round(n / len(df), 4)})
    return pd.DataFrame(rows).set_index('feature')


def class_balance(df, target='target'):
    """Баланс классов по строкам и по двигателям."""
    n_pos = int(df[target].sum())
    engines_pos = int(df.groupby('unit_id')[target].max().sum())
    return {
        'rows_positive': n_pos,
        'rows_negative': int(len(df) - n_pos),
        'share_positive': round(n_pos / len(df), 4),
        'engines_with_positive': engines_pos,
        'engines_total': int(df['unit_id'].nunique()),
    }

def outliers_by_rul_zone(df, cols, bins=(-1, 7, 30, 100, 10_000),
                         labels=('0-7', '8-30', '31-100', '101+')):
    """Доля выбросов IQR по зонам оставшегося ресурса. Границы IQR берутся по всему df."""
    zone = pd.cut(df['rul'], bins=list(bins), labels=list(labels))
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        out = (df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)
        share = out.groupby(zone, observed=False).mean().round(4)
        row = {'feature': c}
        row.update({str(k): float(v) for k, v in share.items()})
        row['all'] = round(float(out.mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows).set_index('feature')


def _print_table(title, df):
    print(f'\n== {title}')
    print(df.to_string())
    
def save_figures(corr, balance, outliers):  # pragma: no cover
    """Графики. Нужен matplotlib; если его нет, графики пропускаются с сообщением."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib не установлен, графики пропущены')
        return []

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1. Баланс классов
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ['без отказа в 7 циклов (0)', 'отказ в 7 циклов (1)']
    values = [balance['rows_negative'], balance['rows_positive']]
    ax.bar(labels, values, color=['#7FB07A', '#CF8A8A'])
    for i, v in enumerate(values):
        ax.text(i, v, f'{v}', ha='center', va='bottom')
    ax.set_title('Баланс целевой переменной (train, строки)')
    ax.set_ylabel('строк')
    fig.tight_layout()
    p = FIG_DIR / 'target_balance.png'
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p.name)

    # 2. Матрица корреляций
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title('Корреляция признаков (train, после очистки)')
    fig.tight_layout()
    p = FIG_DIR / 'corr_heatmap.png'
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p.name)

    # 3. Доля выбросов по признакам
    fig, ax = plt.subplots(figsize=(10, 4))
    outliers['share'].sort_values(ascending=False).plot.bar(ax=ax)
    ax.set_ylabel('доля строк вне 1.5·IQR')
    ax.set_title('Выбросы по признакам (train, не удалялись)')
    fig.tight_layout()
    p = FIG_DIR / 'outliers_share.png'
    fig.savefig(p, dpi=120)
    plt.close(fig)
    saved.append(p.name)

    return saved


def _to_json_value(o):
    if hasattr(o, 'item'):
        return o.item()
    return str(o)


def main(quiet=False):  # pragma: no cover
    engine = create_engine(DATABASE_URL)
    raw = pd.read_sql_table('train_fd001', engine, schema='raw')
    cleaned = pd.read_sql_table('train_fd001', engine, schema='cleaned')
    engine.dispose()

    feats = [c for c in cleaned.columns if c not in KEY]

    # Целевая переменная, как в build_features.py: отказ наступает в последнем цикле
    cleaned['rul'] = cleaned.groupby('unit_id')['cycle'].transform('max') - cleaned['cycle']
    cleaned['target'] = (cleaned['rul'] <= HORIZON).astype(int)

    dropped = [c for c in raw.columns if c not in cleaned.columns]
    corr = cleaned[feats].corr()
    high = high_corr_pairs(corr)
    balance = class_balance(cleaned)
    outliers = iqr_outliers(cleaned, feats)
    describe = numeric_summary(cleaned, feats)
    tcorr = target_correlation(cleaned, feats)
    zones = outliers_by_rul_zone(cleaned, feats)

    DOCS.mkdir(parents=True, exist_ok=True)
    describe.to_csv(DOCS / 'eda_describe.csv')
    high.to_csv(DOCS / 'eda_corr_high.csv', index=False)
    figures = save_figures(corr, balance, outliers)

    raw_s = structure_summary(raw)
    clean_s = structure_summary(cleaned)
    result = {
        'horizon_cycles': HORIZON,
        'raw_structure': raw_s,
        'cleaned_structure': clean_s,
        'dropped_columns_raw_to_cleaned': dropped,
        'categorical': categorical_summary(cleaned),
        'class_balance': balance,
        'target_correlation_top10': tcorr.head(10).to_dict(),
        'high_correlation_pairs': high.to_dict('records'),
        'outliers_iqr': outliers.reset_index().to_dict('records'),
        'outliers_by_rul_zone': zones.reset_index().to_dict('records'),
        'figures': figures,
    }
    out = DOCS / 'eda.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=_to_json_value),
                   encoding='utf-8')

    if quiet:
        print('сохранено:', out)
        return

    print('== 1. Структура')
    print(f"raw:     {raw_s['rows']} строк, {raw_s['columns']} колонок, "
          f"{raw_s['engines']} двигателей, пропусков {raw_s['nulls_total']}, "
          f"дубликатов ключа {raw_s['duplicate_keys']}")
    print(f"cleaned: {clean_s['rows']} строк, {clean_s['columns']} колонок, "
          f"{clean_s['engines']} двигателей, пропусков {clean_s['nulls_total']}")
    print('циклов на двигатель (raw):', raw_s['max_cycle_per_engine'])
    print('удалены колонки:', dropped)
    print('категориальные признаки:', result['categorical'].get('columns') or 'нет')

    _print_table('2. Описательная статистика (cleaned, признаки)',
                 describe[['mean', 'std', 'min', '50%', 'max', 'skew', 'kurtosis', 'nunique']])

    print('\n== 3. Баланс классов')
    for k, v in balance.items():
        print(f'{k}: {v}')

    _print_table('4. Выбросы IQR (1.5·IQR), доля строк',
                 outliers[['n_outliers', 'share', 'lower', 'upper']])
    _print_table('5. Выбросы по зонам RUL (доля строк в зоне)', zones)

    print(f'\n== 6. Пары с |r| > {CORR_THR}')
    print(high.to_string(index=False) if len(high) else 'нет')

    print('\n== 7. Топ-10 корреляций с target')
    print(tcorr.head(10).to_string())

    print('\n== Графики:', figures or 'не построены')
    print('== Сохранено:', out)


if __name__ == '__main__':
    import sys
    main(quiet='--quiet' in sys.argv)