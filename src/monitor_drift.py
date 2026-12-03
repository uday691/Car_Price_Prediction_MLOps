import argparse
import json
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from src.config import TRAIN_PATH, REPORTS_DIR, TARGET


def monitor_drift(reference_path=TRAIN_PATH, current_path=None):
    """Compare reference training features with recent production inputs."""
    if current_path is None:
        raise ValueError("Provide a current inference CSV using --current.")

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    results = {"numeric": {}, "categorical": {}, "summary": {}}

    ignored = {TARGET, "predicted_msrp", "prediction_time"}
    for col in reference.columns.intersection(current.columns):
        if col in ignored:
            continue
        if pd.api.types.is_numeric_dtype(reference[col]):
            a = pd.to_numeric(reference[col], errors="coerce").dropna()
            b = pd.to_numeric(current[col], errors="coerce").dropna()
            if len(a) >= 2 and len(b) >= 2:
                statistic, p_value = ks_2samp(a, b)
                results["numeric"][col] = {
                    "ks_statistic": float(statistic),
                    "p_value": float(p_value),
                    "drift": bool(p_value < 0.05),
                }
        else:
            a = reference[col].fillna("Missing").astype(str)
            b = current[col].fillna("Missing").astype(str)
            categories = sorted(set(a.unique()) | set(b.unique()))
            if len(categories) > 1:
                table = pd.DataFrame({
                    "reference": a.value_counts().reindex(categories, fill_value=0),
                    "current": b.value_counts().reindex(categories, fill_value=0),
                }).T
                try:
                    statistic, p_value, _, _ = chi2_contingency(table.values)
                    results["categorical"][col] = {
                        "chi2_statistic": float(statistic),
                        "p_value": float(p_value),
                        "drift": bool(p_value < 0.05),
                    }
                except ValueError:
                    continue

    numeric_drift = sum(item["drift"] for item in results["numeric"].values())
    categorical_drift = sum(item["drift"] for item in results["categorical"].values())
    results["summary"] = {
        "numeric_features_checked": len(results["numeric"]),
        "categorical_features_checked": len(results["categorical"]),
        "features_with_drift": numeric_drift + categorical_drift,
        "drift_threshold": 0.05,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "drift_report.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Drift report saved to: {report_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", required=True, help="CSV containing recent production inputs")
    parser.add_argument("--reference", default=str(TRAIN_PATH), help="Reference training CSV")
    args = parser.parse_args()
    monitor_drift(reference_path=args.reference, current_path=args.current)
