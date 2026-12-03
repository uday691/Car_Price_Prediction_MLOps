
import json
import time
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    TRAIN_PATH,
    TEST_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    RANDOM_STATE
)

from src.feature_engineering import (
    engineer_features,
    split_features_target
)


# --------------------------------------------------
# 1. CREATE PREPROCESSING AND MODEL PIPELINE
# --------------------------------------------------

def make_pipeline(X, estimator):

    numeric = X.select_dtypes(include=np.number).columns.tolist()

    categorical = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

    return Pipeline([
        ("preprocessor", prep),
        ("model", estimator)
    ])


# --------------------------------------------------
# 2. EVALUATION METRICS
# --------------------------------------------------

def metrics(y_true, pred):

    mse = mean_squared_error(y_true, pred)

    return {
        "mae": float(mean_absolute_error(y_true, pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, pred))
    }


# --------------------------------------------------
# 3. BUILD DIFFERENT MODELS
# --------------------------------------------------

def build_models():

    return {
        "Ridge": Ridge(),

        "RandomForest": RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "ExtraTrees": ExtraTreesRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "GradientBoosting": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            random_state=RANDOM_STATE
        )
    }


# --------------------------------------------------
# 4. TRAIN AND COMPARE MODELS
# --------------------------------------------------

def train_models():

    print("\nLoading training and testing datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    ref_year = int(
        pd.to_numeric(
            train_df["Year"],
            errors="coerce"
        ).max()
    )

    train_df, _ = engineer_features(
        train_df,
        ref_year
    )

    test_df, _ = engineer_features(
        test_df,
        ref_year
    )

    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    mlflow.set_experiment("Car-Price-Prediction")

    rows = []
    candidates = {}

    # Train all models
    for name, estimator in build_models().items():

        print(f"\nTraining {name}...")

        pipe = make_pipeline(X_train, estimator)

        start = time.time()

        with mlflow.start_run(run_name=name):

            pipe.fit(X_train, y_train)

            elapsed = time.time() - start

            pred = pipe.predict(X_test)

            result = metrics(y_test, pred)

            mlflow.log_params({
                "model": name,
                "random_state": RANDOM_STATE
            })

            mlflow.log_metrics({
                **result,
                "training_seconds": elapsed
            })

            # Save model using cloudpickle serialization
            mlflow.sklearn.log_model(
                pipe,
                artifact_path="model",
                serialization_format="cloudpickle"
            )

        candidates[name] = pipe

        rows.append({
            "model": name,
            **result,
            "training_seconds": elapsed
        })

        print(f"{name} completed.")
        print("Metrics:", result)

    # Compare models
    comparison = (
        pd.DataFrame(rows)
        .sort_values("rmse")
        .reset_index(drop=True)
    )

    print("\nModel Comparison:")
    print(comparison.to_string(index=False))


    # --------------------------------------------------
    # 5. HYPERPARAMETER TUNING
    # --------------------------------------------------

    print("\nStarting Random Forest Hyperparameter Tuning...")

    tune_pipe = make_pipeline(
        X_train,
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )

    search = RandomizedSearchCV(
        tune_pipe,

        param_distributions={
            "model__n_estimators": [100, 150, 250],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]
        },

        n_iter=8,

        scoring="neg_root_mean_squared_error",

        cv=KFold(
            n_splits=3,
            shuffle=True,
            random_state=RANDOM_STATE
        ),

        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    tuned_model = search.best_estimator_

    tuned_pred = tuned_model.predict(X_test)

    tuned_metrics = metrics(y_test, tuned_pred)

    print("\nTuned Random Forest Metrics:")
    print(tuned_metrics)

    print("\nBest Parameters:")
    print(search.best_params_)


    # --------------------------------------------------
    # 6. SELECT BEST MODEL
    # --------------------------------------------------

    if tuned_metrics["rmse"] < comparison.iloc[0]["rmse"]:

        champion = tuned_model
        champion_name = "TunedRandomForest"

    else:

        champion_name = comparison.iloc[0]["model"]
        champion = candidates[champion_name]

    print("\nSelected Best Model:", champion_name)


    # --------------------------------------------------
    # 7. SAVE FINAL MODEL
    # --------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_metrics = metrics(
        y_test,
        champion.predict(X_test)
    )

    model_data = {
        "model": champion,
        "model_name": champion_name,
        "reference_year": ref_year,
        "input_columns": X_train.columns.tolist(),
        "metrics": final_metrics,
        "best_params": (
            search.best_params_
            if champion_name == "TunedRandomForest"
            else {}
        )
    }

    joblib.dump(
        model_data,
        MODEL_PATH
    )

    print("\nFinal model saved successfully!")
    print("Model path:", MODEL_PATH)


    # --------------------------------------------------
    # 8. SAVE REPORTS
    # --------------------------------------------------

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False
    )

    summary = {
        "champion": champion_name,
        "metrics": final_metrics,
        "tuned_random_forest_metrics": tuned_metrics,
        "best_params": {
            k: str(v)
            for k, v in search.best_params_.items()
        }
    }

    (
        REPORTS_DIR / "model_selection.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    print("\nReports saved successfully!")

    print("\nFinal Results:")
    print("Champion:", champion_name)
    print("Metrics:", final_metrics)

    return summary


# --------------------------------------------------
# 9. MAIN FUNCTION
# --------------------------------------------------

if __name__ == "__main__":

    train_models()
