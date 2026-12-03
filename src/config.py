from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "car_MSRP.csv"
DATA_INGESTED = ROOT / "data" / "ingested" / "car_msrp.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42
TARGET = "MSRP (Manufacturer's suggested retail Price)"
