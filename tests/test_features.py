import pandas as pd
from src.feature_engineering import engineer_features

def test_engineered_features_are_created():
    sample = pd.DataFrame({"Year":[2020], "city mpg":[20], "highway MPG":[30],
                           "Engine HP":[200], "Engine Cylinders":[4]})
    result, ref_year = engineer_features(sample, 2022)
    assert ref_year == 2022
    assert result.loc[0, "Vehicle_Age"] == 2
    assert result.loc[0, "Average_MPG"] == 25
    assert result.loc[0, "HP_per_Cylinder"] == 50
