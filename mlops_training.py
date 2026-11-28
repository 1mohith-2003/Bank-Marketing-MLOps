"""
Bank Marketing MLOps: Combined Sprint 2 + Sprint 3 Pipeline

Runs two separate workflows:
1. Assignment Model: includes the "duration" feature.
2. Operational Model: excludes "duration" because it is not known before a call.

Sprint 2:
- Logistic Regression
- Decision Tree
- Random Forest
- Linear SVM (calibrated to provide probabilities)
- Gaussian Naive Bayes

Sprint 3:
- Optuna hyperparameter optimization for Random Forest
- Stratified K-fold cross-validation
- Final validation and external-test evaluation

MLflow:
- Uses SQLite tracking: sqlite:///mlflow.db
- Logs parameters, metrics, model artifacts, and reports.

Run from the project root:
    python mlops_training.py

Expected data files:
    data/train.csv
    data/test.csv
"""

import json
import os
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd

from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

RANDOM_STATE = 42
N_TRIALS = 15
CV_SPLITS = 3
TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"


# ---------------------------------------------------------------------
# Data loading and feature engineering
# ---------------------------------------------------------------------

def load_data():
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Could not find data/train.csv and data/test.csv.\n"
            "Expected project structure:\n"
            "mlops_training.py\n"
            "data/train.csv\n"
            "data/test.csv"
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df.columns = train_df.columns.str.strip().str.lower()
    test_df.columns = test_df.columns.str.strip().str.lower()

    if "y" not in train_df.columns or "y" not in test_df.columns:
        raise ValueError("Both CSV files must contain the target column 'y'.")

    train_targets = set(train_df["y"].dropna().astype(str).str.lower().unique())
    test_targets = set(test_df["y"].dropna().astype(str).str.lower().unique())

    if not train_targets.issubset({"yes", "no"}):
        raise ValueError(f"Unexpected training target values: {train_targets}")
    if not test_targets.issubset({"yes", "no"}):
        raise ValueError(f"Unexpected test target values: {test_targets}")

    # Normalize target text and remove duplicate training rows.
    train_df["y"] = train_df["y"].astype(str).str.strip().str.lower()
    test_df["y"] = test_df["y"].astype(str).str.strip().str.lower()
    train_df = train_df.drop_duplicates().reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError("Training or test dataset is empty.")

    return train_df, test_df


def add_features(frame):
    """Feature engineering: whether the client was contacted previously."""
    frame = frame.copy()

    if "pdays" not in frame.columns:
        raise ValueError("Required feature 'pdays' is missing.")

    frame["was_previously_contacted"] = (frame["pdays"] != -1).astype(int)
    return frame


# ---------------------------------------------------------------------
# Preprocessing and models
# ---------------------------------------------------------------------

def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # sparse_threshold=0.0 makes the combined transformed output dense.
    # This is required by GaussianNB.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        sparse_threshold=0.0,
    )

    return preprocessor


def make_baseline_models():
    # Calibrated Linear SVM provides predict_proba for ROC-AUC calculation.
    svm = CalibratedClassifierCV(
        estimator=LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        cv=3,
    )

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Linear SVM": svm,
        "Naive Bayes": GaussianNB(),
    }


# ---------------------------------------------------------------------
# Evaluation and MLflow helpers
# ---------------------------------------------------------------------

def calculate_metrics(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
    }


def log_metrics(prefix, metrics):
    for metric_name, value in metrics.items():
        mlflow.log_metric(f"{prefix}_{metric_name}", float(value))


def log_sklearn_model(model, artifact_path, input_example, signature):
    """
    Log using cloudpickle serialization.

    This avoids the skops trusted-type audit error encountered with the
    installed MLflow/skops combination. Only load model artifacts from
    sources you trust because pickle-based formats can execute code.
    """
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path=artifact_path,
        input_example=input_example,
        signature=signature,
        serialization_format="cloudpickle",
    )
    return model_info


# ---------------------------------------------------------------------
# One complete workflow: Assignment or Operational
# ---------------------------------------------------------------------

def run_project_model(train_df, test_df, include_duration):
    model_folder = (
        "assignment_model" if include_duration else "operational_model"
    )
    model_name = "Assignment Model" if include_duration else "Operational Model"

    print("\n" + "=" * 75)
    print(f"STARTING: {model_name}")
    print(f"Duration included: {include_duration}")
    print("=" * 75)

    X_all = add_features(train_df.drop(columns="y"))
    X_external = add_features(test_df.drop(columns="y"))

    y_all = train_df["y"].map({"no": 0, "yes": 1}).astype(int)
    y_external = test_df["y"].map({"no": 0, "yes": 1}).astype(int)

    if not include_duration:
        if "duration" not in X_all.columns:
            raise ValueError("Expected 'duration' column is missing.")
        X_all = X_all.drop(columns="duration")
        X_external = X_external.drop(columns="duration")

    if list(X_all.columns) != list(X_external.columns):
        raise ValueError(
            "Training and external test feature columns do not match."
        )

    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_all,
        y_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )

    preprocessor = build_preprocessor(X_all)
    experiment_name = f"Bank Marketing - {model_name}"
    mlflow.set_experiment(experiment_name)

    # ---------------- Sprint 2: baseline comparison ----------------
    baseline_results = []
    best_baseline_f1 = -1.0
    best_baseline_name = None

    for name, estimator in make_baseline_models().items():
        print(f"\nTraining baseline: {name}")

        with mlflow.start_run(run_name=f"Sprint2 - {name}"):
            pipe = Pipeline(
                steps=[
                    ("preprocess", clone(preprocessor)),
                    ("model", estimator),
                ]
            )

            # Measure training time.
            train_start = time.perf_counter()
            pipe.fit(X_fit, y_fit)
            train_time_seconds = time.perf_counter() - train_start

            # Measure evaluation time on the validation split.
            test_start = time.perf_counter()
            valid_metrics = calculate_metrics(pipe, X_valid, y_valid)
            test_time_seconds = time.perf_counter() - test_start

            # Log run information and model hyperparameters.
            mlflow.log_param("sprint", "Sprint 2 - Model comparison")
            mlflow.log_param("model_name", name)
            mlflow.log_param("algorithm", estimator.__class__.__name__)
            mlflow.log_param("duration_included", include_duration)
            mlflow.log_param("feature_count", int(X_all.shape[1]))
            mlflow.log_params({
                f"model_{key}": str(value)[:500]
                for key, value in estimator.get_params(deep=False).items()
            })

            # Log timing and validation metrics.
            mlflow.log_metric("train_time_seconds", float(train_time_seconds))
            mlflow.log_metric("test_time_seconds", float(test_time_seconds))
            log_metrics("validation", valid_metrics)

            signature = infer_signature(
                X_fit.iloc[:5],
                pipe.predict(X_fit.iloc[:5]),
            )

            model_info = log_sklearn_model(
                model=pipe,
                artifact_path="model",
                input_example=X_fit.iloc[:3],
                signature=signature,
            )
            if model_info is not None and getattr(model_info, "model_id", None):
                mlflow.set_tag("logged_model_id", model_info.model_id)
                print("Logged Model ID:", model_info.model_id)

            baseline_results.append(
                {
                    "model": name,
                    **valid_metrics,
                }
            )

            if valid_metrics["f1"] > best_baseline_f1:
                best_baseline_f1 = valid_metrics["f1"]
                best_baseline_name = name

            print(
                f"{name} | "
                f"F1: {valid_metrics['f1']:.4f} | "
                f"ROC-AUC: {valid_metrics['roc_auc']:.4f}"
            )

    baseline_df = pd.DataFrame(baseline_results).sort_values(
        by="f1",
        ascending=False,
    )

    print("\nSPRINT 2 MODEL COMPARISON")
    print(baseline_df.to_string(index=False))
    print(f"\nBest baseline model by F1: {best_baseline_name}")

    # ---------------- Sprint 3: Optuna Random Forest tuning ----------------
    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 75, 250, step=25
            ),
            "max_depth": trial.suggest_categorical(
                "max_depth", [8, 12, 16, 20, None]
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", 0.7]
            ),
            "class_weight": "balanced_subsample",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }

        candidate = Pipeline(
            steps=[
                ("preprocess", clone(preprocessor)),
                ("model", RandomForestClassifier(**params)),
            ]
        )

        scores = cross_val_score(
            candidate,
            X_fit,
            y_fit,
            scoring="f1",
            cv=cv,
            n_jobs=1,
        )

        return float(scores.mean())

    with mlflow.start_run(
        run_name="Sprint3 - Optuna RandomForest"
    ) as parent_run:
        mlflow.log_param("sprint", "Sprint 3 - Optuna optimization")
        mlflow.log_param("model_name", "Random Forest")
        mlflow.log_param("algorithm", "RandomForestClassifier")
        mlflow.log_param("duration_included", include_duration)
        mlflow.log_param("optuna_trials", N_TRIALS)
        mlflow.log_param("cv_splits", CV_SPLITS)
        mlflow.log_param("optimization_metric", "f1")

        study = optuna.create_study(
            direction="maximize",
            study_name=f"bank_marketing_{model_folder}",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )

        print(f"\nStarting Optuna optimization: {N_TRIALS} trials")
        study.optimize(
            objective,
            n_trials=N_TRIALS,
            show_progress_bar=False,
        )

        best_params = study.best_params
        print("\nBest Optuna parameters:", best_params)
        print("Best cross-validation F1:", round(study.best_value, 4))

        final_rf_params = {
            **best_params,
            "class_weight": "balanced_subsample",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }

        final_model = Pipeline(
            steps=[
                ("preprocess", clone(preprocessor)),
                ("model", RandomForestClassifier(**final_rf_params)),
            ]
        )

        # Measure final model training time.
        train_start = time.perf_counter()
        final_model.fit(X_fit, y_fit)
        train_time_seconds = time.perf_counter() - train_start

        # Measure validation evaluation time.
        validation_start = time.perf_counter()
        validation_metrics = calculate_metrics(
            final_model,
            X_valid,
            y_valid,
        )
        validation_time_seconds = time.perf_counter() - validation_start

        # Measure external test evaluation time.
        external_test_start = time.perf_counter()
        external_metrics = calculate_metrics(
            final_model,
            X_external,
            y_external,
        )
        external_test_time_seconds = time.perf_counter() - external_test_start

        print("\nOPTUNA MODEL - VALIDATION METRICS")
        print(json.dumps(validation_metrics, indent=4))
        print("\nOPTUNA MODEL - EXTERNAL TEST METRICS")
        print(json.dumps(external_metrics, indent=4))
        print(f"Training time: {train_time_seconds:.4f} seconds")
        print(f"Validation evaluation time: {validation_time_seconds:.4f} seconds")
        print(f"External test evaluation time: {external_test_time_seconds:.4f} seconds")

        mlflow.log_params(
            {f"best_{key}": str(value) for key, value in best_params.items()}
        )
        mlflow.log_metric("best_cv_f1", float(study.best_value))
        mlflow.log_metric("train_time_seconds", float(train_time_seconds))
        mlflow.log_metric("validation_time_seconds", float(validation_time_seconds))
        mlflow.log_metric("test_time_seconds", float(external_test_time_seconds))
        mlflow.log_metric("external_test_time_seconds", float(external_test_time_seconds))
        log_metrics("validation", validation_metrics)
        log_metrics("external_test", external_metrics)

        external_predictions = final_model.predict(X_external)

        report_text = classification_report(
            y_external,
            external_predictions,
            target_names=["no", "yes"],
            zero_division=0,
        )
        confusion = confusion_matrix(y_external, external_predictions)

        report_dir = PROJECT_ROOT / model_folder / "reports"
        model_dir = PROJECT_ROOT / model_folder / "models"
        report_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        model_filename = (
            "assignment_model.joblib"
            if include_duration
            else "operational_model.joblib"
        )
        metrics_filename = (
            "assignment_metrics.json"
            if include_duration
            else "operational_metrics.json"
        )

        model_path = model_dir / model_filename
        metrics_path = report_dir / metrics_filename
        comparison_path = report_dir / "sprint2_model_comparison.csv"
        classification_path = report_dir / "external_test_classification_report.txt"
        confusion_path = report_dir / "external_test_confusion_matrix.csv"
        params_path = report_dir / "optuna_best_params.json"

        # Save local model and reports.
        joblib.dump(final_model, model_path)
        baseline_df.to_csv(comparison_path, index=False)
        classification_path.write_text(report_text, encoding="utf-8")
        pd.DataFrame(
            confusion,
            index=["actual_no", "actual_yes"],
            columns=["predicted_no", "predicted_yes"],
        ).to_csv(confusion_path)

        params_path.write_text(
            json.dumps(best_params, indent=4),
            encoding="utf-8",
        )

        report = {
            "model_name": model_name,
            "duration_included": include_duration,
            "feature_count": int(X_all.shape[1]),
            "features": X_all.columns.tolist(),
            "sprint2_best_baseline_model_by_f1": best_baseline_name,
            "sprint2_baseline_results": baseline_results,
            "sprint3_best_parameters": best_params,
            "sprint3_best_cv_f1": float(study.best_value),
            "train_time_seconds": float(train_time_seconds),
            "validation_time_seconds": float(validation_time_seconds),
            "external_test_time_seconds": float(external_test_time_seconds),
            "validation": validation_metrics,
            "external_test": external_metrics,
            "external_test_classification_report": report_text,
            "external_test_confusion_matrix": confusion.tolist(),
        }

        metrics_path.write_text(
            json.dumps(report, indent=4),
            encoding="utf-8",
        )

        # Log reports and model files to this Optuna MLflow run.
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(comparison_path))
        mlflow.log_artifact(str(classification_path))
        mlflow.log_artifact(str(confusion_path))
        mlflow.log_artifact(str(params_path))

        signature = infer_signature(
            X_fit.iloc[:5],
            final_model.predict(X_fit.iloc[:5]),
        )

        model_info = log_sklearn_model(
            model=final_model,
            artifact_path="optimized_model",
            input_example=X_fit.iloc[:3],
            signature=signature,
        )
        if model_info is not None and getattr(model_info, "model_id", None):
            mlflow.set_tag("logged_model_id", model_info.model_id)
            print("Logged Model ID:", model_info.model_id)

        print("\nSaved model:", model_path)
        print("Saved metrics:", metrics_path)
        print("MLflow run ID:", parent_run.info.run_id)

    # ---------------- Reload check ----------------
    loaded_model = joblib.load(model_path)
    sample = X_external.iloc[[0]]

    sample_prediction = int(loaded_model.predict(sample)[0])
    sample_probability = float(
        loaded_model.predict_proba(sample)[0, 1]
    )

    print("\nRELOADED MODEL CHECK")
    print("Prediction (0=no, 1=yes):", sample_prediction)
    print("Subscription probability:", f"{sample_probability:.2%}")

    if ("duration" in sample.columns) != include_duration:
        raise AssertionError("Duration feature validation failed.")

    print("Feature validation passed.")

    return {
        "model": model_name,
        "baseline_best_model": best_baseline_name,
        "best_cv_f1": float(study.best_value),
        "validation": validation_metrics,
        "external_test": external_metrics,
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    mlflow.set_tracking_uri(TRACKING_URI)

    train_df, test_df = load_data()

    print("Training dataset:", train_df.shape)
    print("External test dataset:", test_df.shape)
    print("MLflow tracking database:", TRACKING_URI)

    results = []

    results.append(
        run_project_model(
            train_df,
            test_df,
            include_duration=True,
        )
    )

    results.append(
        run_project_model(
            train_df,
            test_df,
            include_duration=False,
        )
    )

    summary_dir = PROJECT_ROOT / "reports"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "mlops_summary.json"

    summary_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("BOTH MLOPS PIPELINES COMPLETED")
    print("Summary saved:", summary_path)
    print("\nTo open the MLflow dashboard, run in another terminal:")
    print("mlflow ui --backend-store-uri", TRACKING_URI)
    print("Then open http://127.0.0.1:5000")
    print("=" * 75)


if __name__ == "__main__":
    main()
