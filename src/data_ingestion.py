import pandas as pd
from src.config import DATA_RAW, DATA_INGESTED, TARGET

REQUIRED_COLUMNS = [
    "Make", "Model", "Year", "Engine Fuel Type", "Engine HP",
    "Engine Cylinders", "Transmission Type", "Driven_Wheels",
    "Number of Doors", "Market Category", "Vehicle Size", "Vehicle Style",
    "highway MPG", "city mpg", "Popularity", TARGET
]

def ingest_data(source=DATA_RAW, destination=DATA_INGESTED):
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    df = pd.read_csv(source)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df[REQUIRED_COLUMNS].copy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False)
    print(f"Ingested {len(df)} rows -> {destination}")
    return df

if __name__ == "__main__":
    ingest_data()
