# Car Price Prediction — End-to-End MLOps Project

A regression-based adaptation of the reference Bank Marketing MLOps repository. It preserves the reference's modular layout and lifecycle ideas while using the Car MSRP dataset and price-regression metrics.

## Project structure

```text
Car_Price_Prediction_MLOps/
├── .github/workflows/       # CI tests and scheduled refresh workflow
├── data/
│   ├── raw/                 # Original car_MSRP.csv
│   ├── ingested/            # Schema-validated dataset
│   ├── processed/           # Train/test split
│   └── monitoring/          # Production input samples for drift checks
├── models/                  # Champion model artifact
├── notebooks/               # EDA and experimentation notebooks
├── reports/                 # Metrics, comparisons and drift report
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
├── tests/
├── app.py
├── dvc.yaml
├── params.yaml
├── Dockerfile
├── requirements.txt
└── requirements-dvc.txt
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dvc.txt
```

Place the original dataset at `data/raw/car_MSRP.csv`. The source dataset must contain the MSRP target column exactly as named in the original CSV.

## Run the complete pipeline

```powershell
dvc repro
```

Without DVC, run each stage:

```powershell
python -m src.data_ingestion
python -m src.data_preprocessing
python -m src.model_building
python -m src.model_evaluation
```

## Run tests and app

```powershell
pytest tests/ -v
streamlit run app.py
```

The Streamlit dashboard contains three tabs:

- **Live Inference:** enter vehicle details, predict MSRP, and save the input and prediction to `logs/predictions.csv`.
- **Model Lineage and Metrics:** view the champion model, training details, evaluation metrics, model comparison, and available MLflow runs.
- **Data Drift and Monitoring:** compare recorded inference inputs with the training data using KS tests for numeric features and chi-square tests for categorical features.

Make at least one prediction in Live Inference to populate the monitoring history. The app creates the `logs` folder automatically.

## MLflow

Training runs are recorded in the `Car-Price-Prediction` experiment. Start the MLflow UI with:

```powershell
mlflow ui
```

## Data drift

Provide a CSV of recent prediction input rows using the same feature columns as the training data:

```powershell
python -m src.monitor_drift --current data/monitoring/recent_inputs.csv
```

The KS test is used for numeric columns and a chi-square test for categorical columns. A p-value below 0.05 is flagged as a possible distribution shift.

## Docker

```powershell
docker build -t car-price-prediction .
docker run -p 8501:8501 car-price-prediction
```

## Notes

- This is a regression task, so model selection uses RMSE, MAE and R² rather than classification accuracy.
- The final model is saved to `models/model.joblib`.
- The original `myenv` virtual environment and MLflow database are intentionally excluded; recreate the environment using the requirements files.
- DVC tracking and remote storage need to be initialized in your own repository (`dvc init`, then configure a remote if desired).
