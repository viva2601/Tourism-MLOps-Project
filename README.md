# Wellness Tourism Package Prediction - MLOps Pipeline

"Visit with Us" wants to know, before contacting a customer, whether that customer will buy the new
**Wellness Tourism Package**. This repository holds an automated end-to-end ML workflow that answers that question.

## Repository structure

```
.
|-- .github/workflows/pipeline.yml        # GitHub Actions pipeline (register -> prepare -> train -> commit model)
|-- README.md
`-- tourism_project/
    |-- requirements.txt                  # dependencies used by the pipeline
    |-- data/
    |   `-- tourism.csv                   # registered dataset
    |-- model_building/
    |   |-- data_register.py              # validates expected columns, prints a summary
    |   |-- prep.py                       # cleaning, column removal, train/test split
    |   `-- train.py                      # XGBoost tuning, MLflow tracking, saves best model
    `-- deployment/
        |-- app.py                        # Streamlit app
        |-- requirements.txt              # dependencies used by the deployed app
        `-- best_tourism_model_v1.joblib  # trained model, committed by the pipeline
```

## Pipeline (`.github/workflows/pipeline.yml`)

Runs on every push to `main` (and manually from the Actions tab):

1. **register-dataset** - validates `tourism.csv` against the expected columns.
2. **data-prep** - cleans the data, drops unnecessary columns, creates the train/test split and uploads it as a workflow artifact.
3. **model-training** - downloads the split artifact, tunes an XGBoost model (GridSearchCV, 5-fold CV, F1 score), logs every trial to MLflow and commits the best model back to `main`.

## Model

XGBoost classifier inside a scikit-learn pipeline (imputation, scaling, one-hot encoding), tuned for F1 because only about 19% of customers buy.

## Run the app locally

```
pip install -r tourism_project/deployment/requirements.txt
streamlit run tourism_project/deployment/app.py
```
