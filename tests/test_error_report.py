import pandas as pd

from src.models.error_report import recall_and_fp_by_rul


def test_recall_and_fp_by_rul_known_values():
    oof = pd.DataFrame({
        'rul': [0, 1, 5, 9, 20],
        'target': [1, 1, 0, 0, 0],
        'proba': [0.9, 0.1, 0.95, 0.95, 0.2],
    })
    recall, fp = recall_and_fp_by_rul(oof, 0.87)
    assert recall.loc[0] == 1.0
    assert recall.loc[1] == 0.0
    assert fp.to_dict() == {5: 1, 9: 1}
