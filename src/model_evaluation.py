import json
import joblib
import pandas as pd
from src.config import MODEL_PATH, TEST_PATH, REPORTS_DIR, TARGET
from src.feature_engineering import engineer_features
from src.model_building import metrics

def evaluate_model():
    artifact = joblib.load(MODEL_PATH)
    test = pd.read_csv(TEST_PATH)
    test, _ = engineer_features(test, artifact["reference_year"])
    X = test.drop(columns=[TARGET])
    y = test[TARGET]
    pred = artifact["model"].predict(X)
    result = metrics(y, pred)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(result, indent=2))
    details = pd.DataFrame({"actual_msrp": y, "predicted_msrp": pred})
    details["absolute_error"] = (details.actual_msrp - details.predicted_msrp).abs()
    details.to_csv(REPORTS_DIR / "evaluation_details.csv", index=False)
    print(result)
    return result

if __name__ == "__main__":
    evaluate_model()
