import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
except ModuleNotFoundError:
    from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
LABELS = ["A", "D", "H"]
REPORT_LABELS = ["H", "D", "A"]
HOLDOUT_FRACTION = 0.2
CV_SPLITS = 5

print("=" * 60)
print("       FOOT PREDICT AI - MODEL TRAINING")
print("=" * 60)

data = pd.read_csv(INPUT_FILE)
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data = data.dropna(subset=["Date", "FTR"]).copy()
data = data[data["FTR"].isin(LABELS)].copy()
data = data.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

missing_columns = [column for column in FEATURE_COLUMNS if column not in data.columns]
if missing_columns:
    raise ValueError(f"Kolom fitur tidak ditemukan: {missing_columns}")

X = data[FEATURE_COLUMNS]
y = data["FTR"]

split_index = int(len(data) * (1 - HOLDOUT_FRACTION))

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nDataset:", len(data), "pertandingan")
print("Training:", len(X_train), "| Testing:", len(X_test))
print("Periode training:", data["Date"].iloc[0].date(), "->", data["Date"].iloc[split_index - 1].date())
print("Periode testing :", data["Date"].iloc[split_index].date(), "->", data["Date"].iloc[-1].date())
print("\nDistribusi target training:")
print(y_train.value_counts())
print("\nDistribusi target testing:")
print(y_test.value_counts())


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
        ]
    )


def build_pipeline(estimator):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


MODEL_CANDIDATES = {
    "Logistic Regression": LogisticRegression(
        max_iter=5000,
        C=0.5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    ),
}


def aligned_probabilities(model, features):
    raw = model.predict_proba(features)
    aligned = np.zeros((len(features), len(LABELS)))

    for index, label in enumerate(model.classes_):
        aligned[:, LABELS.index(label)] = raw[:, index]

    aligned = np.clip(aligned, 1e-6, 1.0)
    aligned = aligned / aligned.sum(axis=1, keepdims=True)

    return aligned


def multiclass_brier(y_true, probabilities):
    onehot = np.zeros_like(probabilities)

    for index, label in enumerate(y_true):
        onehot[index, LABELS.index(label)] = 1.0

    return float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))


def evaluate(model, features, target):
    predictions = model.predict(features)
    probabilities = aligned_probabilities(model, features)

    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision_macro": float(
            precision_score(target, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(target, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(target, predictions, average="macro", zero_division=0)
        ),
        "log_loss": float(log_loss(target, probabilities, labels=LABELS)),
        "brier": multiclass_brier(target, probabilities),
    }


def cross_validate(pipeline, features, target, n_splits=CV_SPLITS):
    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []

    for train_idx, validation_idx in splitter.split(features):
        fold_model = clone(pipeline)
        fold_model.fit(features.iloc[train_idx], target.iloc[train_idx])
        fold_metrics.append(
            evaluate(
                fold_model,
                features.iloc[validation_idx],
                target.iloc[validation_idx],
            )
        )

    return {
        metric: {
            "mean": float(np.mean([fold[metric] for fold in fold_metrics])),
            "std": float(np.std([fold[metric] for fold in fold_metrics])),
        }
        for metric in fold_metrics[0]
    }


print("\n" + "=" * 60)
print("CROSS-VALIDATION (TimeSeriesSplit) PADA DATA TRAINING")
print("=" * 60)

cv_results = {}
for name, estimator in MODEL_CANDIDATES.items():
    pipeline = build_pipeline(estimator)
    cv_results[name] = cross_validate(pipeline, X_train, y_train)
    print(
        f"{name:26s} F1={cv_results[name]['f1_macro']['mean']:.4f} "
        f"(+/- {cv_results[name]['f1_macro']['std']:.4f}) "
        f"Acc={cv_results[name]['accuracy']['mean']:.4f}"
    )

print("\n" + "=" * 60)
print("EVALUASI HOLDOUT (20% DATA TERAKHIR)")
print("=" * 60)

test_results = {}
trained_models = {}

for name, estimator in MODEL_CANDIDATES.items():
    pipeline = build_pipeline(estimator)
    pipeline.fit(X_train, y_train)
    trained_models[name] = pipeline
    test_results[name] = evaluate(pipeline, X_test, y_test)

    print("\n" + "-" * 60)
    print("MODEL:", name)
    print("-" * 60)
    for metric, value in test_results[name].items():
        print(f"{metric:18s}: {value:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            pipeline.predict(X_test),
            labels=REPORT_LABELS,
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, pipeline.predict(X_test), labels=REPORT_LABELS))

majority_label = y_train.value_counts().idxmax()
baselines = {
    "majority_class": {
        "label": majority_label,
        "accuracy": float(accuracy_score(y_test, [majority_label] * len(y_test))),
    },
    "always_home": {
        "label": "H",
        "accuracy": float(accuracy_score(y_test, ["H"] * len(y_test))),
    },
}

print("\n" + "=" * 60)
print("BASELINE NAIF")
print("=" * 60)
for name, result in baselines.items():
    print(f"{name:18s}: akurasi {result['accuracy']:.4f} (label={result['label']})")

best_name = max(
    cv_results,
    key=lambda name: cv_results[name]["f1_macro"]["mean"],
)
best_pipeline = trained_models[best_name]

print("\n" + "=" * 60)
print("MODEL TERBAIK (dipilih dari CV F1-macro)")
print("=" * 60)
print("Algoritma:", best_name)

calibration_info = {
    "applied": False,
    "raw_log_loss": test_results[best_name]["log_loss"],
    "calibrated_log_loss": None,
}

try:
    calibrated = CalibratedClassifierCV(
        clone(best_pipeline),
        method="sigmoid",
        cv=TimeSeriesSplit(n_splits=3),
    )
    calibrated.fit(X_train, y_train)
    calibrated_metrics = evaluate(calibrated, X_test, y_test)
    calibration_info["calibrated_log_loss"] = calibrated_metrics["log_loss"]

    if calibrated_metrics["log_loss"] < test_results[best_name]["log_loss"]:
        calibration_info["applied"] = True
        test_results[best_name + " (calibrated)"] = calibrated_metrics
        print(
            "Kalibrasi diterapkan (log loss membaik: "
            f"{test_results[best_name]['log_loss']:.4f} -> "
            f"{calibrated_metrics['log_loss']:.4f})"
        )
    else:
        print("Kalibrasi tidak diterapkan (log loss tidak membaik).")
except Exception as error:
    print("Kalibrasi dilewati:", error)

print("\n" + "=" * 60)
print("PERMUTATION IMPORTANCE (holdout)")
print("=" * 60)

importance_frame = X_test
importance_target = y_test

if len(importance_frame) > 300:
    importance_frame = importance_frame.sample(n=300, random_state=RANDOM_STATE)
    importance_target = y_test.loc[importance_frame.index]

importance = permutation_importance(
    best_pipeline,
    importance_frame,
    importance_target,
    n_repeats=5,
    random_state=RANDOM_STATE,
    scoring="f1_macro",
    n_jobs=-1,
)

importance_values = sorted(
    zip(FEATURE_COLUMNS, importance.importances_mean),
    key=lambda item: item[1],
    reverse=True,
)

top_features = [
    {"feature": feature, "importance": float(value)}
    for feature, value in importance_values[:15]
]

for item in top_features:
    print(f"{item['feature']:26s}: {item['importance']:.4f}")

print("\n" + "=" * 60)
print("MELATIH ULANG MODEL FINAL PADA SELURUH DATA")
print("=" * 60)

final_pipeline = build_pipeline(clone(MODEL_CANDIDATES[best_name]))

if calibration_info["applied"]:
    final_model = CalibratedClassifierCV(
        final_pipeline,
        method="sigmoid",
        cv=TimeSeriesSplit(n_splits=3),
    )
else:
    final_model = final_pipeline

final_model.fit(X, y)

model_path = MODEL_DIR / "best_model.pkl"
joblib.dump(final_model, model_path)

comparison_rows = []
for name in MODEL_CANDIDATES:
    comparison_rows.append({
        "Model": name,
        "Accuracy": test_results[name]["accuracy"],
        "Precision": test_results[name]["precision_macro"],
        "Recall": test_results[name]["recall_macro"],
        "F1-Score": test_results[name]["f1_macro"],
        "LogLoss": test_results[name]["log_loss"],
        "Brier": test_results[name]["brier"],
        "CV_F1_Mean": cv_results[name]["f1_macro"]["mean"],
        "CV_F1_Std": cv_results[name]["f1_macro"]["std"],
    })

comparison_df = pd.DataFrame(comparison_rows).sort_values(
    by="CV_F1_Mean", ascending=False
).reset_index(drop=True)
comparison_df.to_csv(MODEL_DIR / "model_comparison.csv", index=False)

metrics = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "dataset": {
        "rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_start": str(data["Date"].iloc[0].date()),
        "train_end": str(data["Date"].iloc[split_index - 1].date()),
        "test_start": str(data["Date"].iloc[split_index].date()),
        "test_end": str(data["Date"].iloc[-1].date()),
        "class_distribution": {
            label: int(count) for label, count in y.value_counts().items()
        },
    },
    "holdout_metrics": test_results,
    "cross_validation": cv_results,
    "baselines": baselines,
    "best_model": best_name,
    "calibration": calibration_info,
    "top_features": top_features,
    "feature_count": len(FEATURE_COLUMNS),
}

with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2, ensure_ascii=False)

print("\nModel final disimpan di:", model_path)
print("Perbandingan model disimpan di:", MODEL_DIR / "model_comparison.csv")
print("Metrik disimpan di:", MODEL_DIR / "metrics.json")
print("\nMODEL TRAINING SELESAI!")
print("=" * 60)
