from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.data_loader import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "ckd_model.joblib"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


def _split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols = []
    categorical_cols = []
    for col in df.columns:
        if col == "target":
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def build_model_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_cols, categorical_cols = _split_columns(X)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_cols),
            ("categorical", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    estimators = [
        (
            "rf",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=4,
                random_state=42,
                class_weight="balanced",
            ),
        ),
        (
            "svc",
            SVC(
                C=2.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                random_state=42,
                class_weight="balanced",
            ),
        ),
        (
            "knn",
            KNeighborsClassifier(
                n_neighbors=7,
                weights="distance",
            ),
        ),
    ]

    stack_model = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
        cv=3,
        stack_method="predict_proba",
        n_jobs=None,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", stack_model),
        ]
    )
    return pipeline


def _prepare_training_features(X: pd.DataFrame) -> pd.DataFrame:
    prepared = X.copy()
    for col in prepared.columns:
        series = prepared[col]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            prepared[col] = series.astype(str).str.strip()
            prepared[col] = prepared[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})
        else:
            prepared[col] = pd.to_numeric(series, errors="coerce")
    return prepared


def _metric_values(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
    }


def _evaluate_models(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> list[dict[str, object]]:
    classifier = model.named_steps["classifier"]
    transformed_test = model.named_steps["preprocessor"].transform(X_test)
    comparison = []

    model_names = {
        "rf": "Random Forest",
        "svc": "Support Vector Machine",
        "knn": "K-Nearest Neighbors",
    }
    for name, estimator in zip(classifier.named_estimators, classifier.estimators_):
        comparison.append(
            {
                "name": model_names[name],
                **_metric_values(y_test, estimator.predict(transformed_test)),
            }
        )

    comparison.append(
        {
            "name": "Stacking Ensemble",
            **_metric_values(y_test, model.predict(X_test)),
        }
    )
    return comparison


def get_feature_importance(bundle: dict) -> list[dict[str, object]]:
    model = bundle["model"]
    classifier = model.named_steps["classifier"]
    random_forest = next(
        estimator
        for name, estimator in zip(classifier.named_estimators, classifier.estimators_)
        if name == "rf"
    )
    encoded_features = model.named_steps["preprocessor"].get_feature_names_out()
    source_features = bundle["feature_order"]
    importance_by_feature = {feature: 0.0 for feature in source_features}

    for encoded_feature, importance in zip(encoded_features, random_forest.feature_importances_):
        transformed_name = str(encoded_feature).split("__", 1)[-1]
        source_feature = next(
            (
                feature
                for feature in source_features
                if transformed_name == feature or transformed_name.startswith(f"{feature}_")
            ),
            None,
        )
        if source_feature is not None:
            importance_by_feature[source_feature] += float(importance)

    total_importance = sum(importance_by_feature.values())
    if total_importance == 0:
        return []

    return [
        {"name": feature, "importance": round(value / total_importance * 100, 2)}
        for feature, value in sorted(
            importance_by_feature.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        if value > 0
    ]


def train_and_save_model() -> dict:
    df = load_dataset()
    X = _prepare_training_features(df.drop(columns=["target"]))
    y = df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = build_model_pipeline(X_train)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        **_metric_values(y_test, predictions),
        "classification_report": classification_report(y_test, predictions, target_names=["not_ckd", "ckd"]),
    }
    comparison_metrics = _evaluate_models(model, X_test, y_test)

    bundle = {
        "model": model,
        "feature_order": list(X.columns),
        "target_label": "target",
        "metrics": metrics,
        "comparison_metrics": comparison_metrics,
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def load_model_bundle() -> dict:
    if not MODEL_PATH.exists():
        return train_and_save_model()
    bundle = joblib.load(MODEL_PATH)
    if "comparison_metrics" not in bundle:
        df = load_dataset()
        X = _prepare_training_features(df.drop(columns=["target"]))
        y = df["target"].astype(int)
        _, X_test, _, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        bundle["comparison_metrics"] = _evaluate_models(bundle["model"], X_test, y_test)
        joblib.dump(bundle, MODEL_PATH)
    return bundle


def prepare_prediction_input(payload: dict) -> pd.DataFrame:
    bundle = load_model_bundle()
    feature_order = bundle["feature_order"]
    row = {}
    for col in feature_order:
        value = payload.get(col, "")
        if value is None:
            row[col] = np.nan
        elif isinstance(value, str):
            clean = value.strip()
            row[col] = np.nan if clean.lower() in {"", "na", "n/a", "none", "null", "nan"} else clean
        else:
            row[col] = value

    df = pd.DataFrame([row], columns=feature_order)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})
    return df


def predict_from_input(payload: dict) -> tuple[int, float, str, dict[str, float]]:
    bundle = load_model_bundle()
    model = bundle["model"]
    features = prepare_prediction_input(payload)
    prediction = int(model.predict(features)[0])
    class_scores = model.predict_proba(features)[0]
    class_probabilities = {
        str(int(class_label)): float(score)
        for class_label, score in zip(model.classes_, class_scores)
    }
    probability = class_probabilities[str(prediction)]
    label = "CKD" if prediction == 1 else "No CKD"
    return prediction, probability, label, class_probabilities
