import pandas as pd

from src.eda import outliers_by_rul_zone


def test_outliers_by_rul_zone_known_share():
    df = pd.DataFrame({'rul': list(range(10)), 'v': [1.0] * 10})
    df.loc[0, 'v'] = 100.0
    zones = outliers_by_rul_zone(df, ['v'])
    assert zones.loc['v', '0-7'] == 0.125
    assert zones.loc['v', '8-30'] == 0.0
    assert zones.loc['v', 'all'] == 0.1
