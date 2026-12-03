import numpy as np
import pandas as pd
from src.config import TARGET

def engineer_features(df, reference_year=None):
    data = df.copy()
    if reference_year is None:
        reference_year = int(pd.to_numeric(data["Year"], errors="coerce").max())
    data["Vehicle_Age"] = reference_year - pd.to_numeric(data["Year"], errors="coerce")
    data["Average_MPG"] = (
        pd.to_numeric(data["city mpg"], errors="coerce")
        + pd.to_numeric(data["highway MPG"], errors="coerce")
    ) / 2
    cylinders = pd.to_numeric(data["Engine Cylinders"], errors="coerce").replace(0, np.nan)
    data["HP_per_Cylinder"] = pd.to_numeric(data["Engine HP"], errors="coerce") / cylinders
    return data, reference_year

def split_features_target(df):
    X = df.drop(columns=[TARGET])
    y = pd.to_numeric(df[TARGET], errors="coerce")
    return X, y
