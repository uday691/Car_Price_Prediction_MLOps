import pandas as pd
from src.config import DATA_RAW, TARGET

def test_raw_dataset_exists():
    assert DATA_RAW.exists()

def test_raw_dataset_schema():
    df = pd.read_csv(DATA_RAW)
    assert TARGET in df.columns
    assert "Make" in df.columns
    assert "Year" in df.columns
