import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_INGESTED, TRAIN_PATH, TEST_PATH, TARGET, RANDOM_STATE

def preprocess_data(source=DATA_INGESTED):
    if not source.exists():
        raise FileNotFoundError(f"Run data ingestion first: {source}")
    df = pd.read_csv(source)
    before = len(df)
    df = df.drop_duplicates().dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    train, test = train_test_split(df, test_size=0.20, random_state=RANDOM_STATE)
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    print(f"Rows: {before}; after cleaning: {len(df)}; train: {len(train)}; test: {len(test)}")
    return train, test

if __name__ == "__main__":
    preprocess_data()
