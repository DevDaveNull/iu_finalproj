"""Загрузка финальной модели с проверкой. Используется перед развёртыванием и в API.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'models'


class ModelLoadError(RuntimeError):
    pass


def load_final_model():
    """Загружает модель и проверяет, что она согласована с файлами проекта."""
    model_path = MODELS / 'final_model.joblib'
    feats_path = MODELS / 'final_model_features.json'
    env_path = MODELS / 'environment.json'
    for p in [model_path, feats_path, env_path]:
        if not p.exists():
            raise ModelLoadError(f'нет файла: {p.relative_to(ROOT)}')

    model = joblib.load(model_path)
    feats = json.loads(feats_path.read_text(encoding='utf-8'))

    expected = list(getattr(model, 'feature_names_in_', feats))
    if expected != feats:
        raise ModelLoadError('список признаков не совпадает с обученной моделью')

    return model, feats


def smoke_test(model, feats):
    """Модель должна отработать на случайном входе и вернуть вероятности в [0, 1]."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, len(feats)))
    import pandas as pd
    proba = model.predict_proba(pd.DataFrame(x, columns=feats))[:, 1]
    if not np.all((proba >= 0) & (proba <= 1)):
        raise ModelLoadError('вероятности вне диапазона [0, 1]')
    return proba


def check_versions():
    env = json.loads((MODELS / 'environment.json').read_text(encoding='utf-8'))
    diffs = []
    for pkg, trained in env['packages'].items():
        current = version(pkg)
        if current != trained:
            diffs.append(f'{pkg} обучение {trained}, сейчас {current}')
    return diffs


def main():
    try:
        model, feats = load_final_model()
        smoke_test(model, feats)
    except ModelLoadError as e:
        print('ОШИБКА ', e)
        sys.exit(1)

    print('модель успешно загружена', type(model).__name__)
    print('признаков ', len(feats))
    diffs = check_versions()
    if diffs:
        print('версии библиотек отличаются от обучения')
        for d in diffs:
            print('  ', d)
    else:
        print('версии библиотек совпадают с версиями, испорльзуемых при обучении')
    print('ПРОВЕРКА УСПЕШНО ПРОЙДЕНА')


if __name__ == '__main__':
    main()