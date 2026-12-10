"""Model building: tune an XGBoost pipeline, track everything in MLflow, save the best model."""
import logging
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

MODEL_PATH = Path("tourism_project/deployment/best_tourism_model_v1.joblib")
RANDOM_STATE = 42

# ---- 1. Load the train/test splits produced by the data-prep job ----
Xtrain, Xtest = pd.read_csv("Xtrain.csv"), pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze("columns")
ytest = pd.read_csv("ytest.csv").squeeze("columns")

numeric_cols = Xtrain.select_dtypes(include="number").columns.tolist()
categorical_cols = Xtrain.select_dtypes(exclude="number").columns.tolist()

# ---- 2. Model + preprocessing ----
# Imbalance: weight buyers (class 1) by (#non-buyers / #buyers) in the training data
class_weight_ratio = float((ytrain == 0).sum() / (ytrain == 1).sum())

preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_cols),
    (make_pipeline(SimpleImputer(strategy="most_frequent"),
                   OneHotEncoder(handle_unknown="ignore")), categorical_cols),
)
model = make_pipeline(
    preprocessor,
    XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1),
)

# ---- 3. Hyperparameter grid (3 x 4 x 2 x 2 = 48 combinations, 5-fold CV each) ----
param_grid = {
    "xgbclassifier__n_estimators": [100, 200, 300],
    "xgbclassifier__max_depth": [3, 5, 7, 9],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__scale_pos_weight": [1, class_weight_ratio],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(model, param_grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)

# ---- 4. Tune + track with MLflow ----
logging.disable(logging.INFO)  # silence one-off database-migration messages
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("tourism-wellness-package")
logging.disable(logging.NOTSET)

with mlflow.start_run(run_name="xgboost-gridsearch"):
    grid.fit(Xtrain, ytrain)

    # log every tuned parameter combination as a child run
    res = grid.cv_results_
    for i, params in enumerate(res["params"]):
        with mlflow.start_run(run_name=f"trial-{i:02d}", nested=True):
            mlflow.log_params({k.split("__")[1]: v for k, v in params.items()})
            mlflow.log_metric("cv_mean_f1", float(res["mean_test_score"][i]))
            mlflow.log_metric("cv_std_f1", float(res["std_test_score"][i]))

    best = grid.best_estimator_
    mlflow.log_params({f"best_{k.split('__')[1]}": v for k, v in grid.best_params_.items()})
    mlflow.log_param("class_weight_ratio", class_weight_ratio)
    mlflow.log_metric("best_cv_f1", float(grid.best_score_))

    # ---- 5. Evaluate on train and test ----
    for name, X, y in [("train", Xtrain, ytrain), ("test", Xtest, ytest)]:
        pred = best.predict(X)
        proba = best.predict_proba(X)[:, 1]
        metrics = {
            f"{name}_accuracy": accuracy_score(y, pred),
            f"{name}_precision": precision_score(y, pred),
            f"{name}_recall": recall_score(y, pred),
            f"{name}_f1": f1_score(y, pred),
            f"{name}_roc_auc": roc_auc_score(y, proba),
        }
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        print(f"\n=== {name.upper()} classification report ===")
        print(classification_report(y, pred, target_names=["No purchase", "Purchase"], digits=4))
        print(f"ROC-AUC: {metrics[f'{name}_roc_auc']:.4f}")

    # ---- 6. Save the best model so the pipeline can commit it to the repo ----
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    mlflow.log_artifact(str(MODEL_PATH))

print("\nBest parameters:", grid.best_params_)
print(f"Best CV F1: {grid.best_score_:.4f}")
print(f"Model saved to: {MODEL_PATH}")
