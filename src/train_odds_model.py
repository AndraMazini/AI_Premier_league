"""Eksperimen Fase 1: model + odds bandar vs baseline pasar.

Script ini melatih ulang kandidat model dengan fitur pasar (odds) dan
membandingkannya dengan:
    1. baseline naif (selalu kelas mayoritas),
    2. baseline pasar (favorit odds rata-rata closing),
    3. model tanpa odds (diambil dari metrics.json hasil train_model.py).

Output:
    models/best_model_with_odds.pkl
    models/model_comparison_with_odds.csv
    models/metrics.json  (ditambahkan blok odds_experiment)

Jalankan setelah:
    python src/preprocess_dataset.py
    python src/feature_engineering.py
    python src/train_model.py
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.features import (
        ALL_FEATURES,
        CATEGORICAL_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
    )
except ModuleNotFoundError:
    from features import (
        ALL_FEATURES,
        CATEGORICAL_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
    )


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"
METRICS_FILE = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42
LABELS = ["A", "D", "H"]
HOLDOUT_FRACTION = 0.2
CV_SPLITS = 5

print("=" * 66)
print("       FOOT PREDICT AI - MODEL + ODDS EXPERIMENT")
print("=" * 66)

data = pd.read_csv(INPUT_FILE)
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data = data.dropna(subset=["Date", "FTR"]).copy()
data = data[data["FTR"].isin(LABELS)].copy()
data = data.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

missing = [column for column in ALL_FEATURES if column not in data.columns]
if missing:
    raise ValueError(f"Kolom fitur tidak ditemukan: {missing}")

X_base = data[FEATURE_COLUMNS]
X_odds = data[ALL_FEATURES]
y = data["FTR"]

split_index = int(len(data) * (1 - HOLDOUT_FRACTION))

X_train_base = X_base.iloc[:split_index]
X_test_base = X_base.iloc[split_index:]
X_train_odds = X_odds.iloc[:split_index]
X_test_odds = X_odds.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

odds_coverage = int(data["market_prob_home"].notna().sum())

print("\nDataset:", len(data), "pertandingan")
print("Training:", len(X_train_odds), "| Testing:", len(X_test_odds))
print(f"Laga dengan odds: {odds_coverage}/{len(data)}")
print(
    "Periode training:",
    data["Date"].iloc[0].date(),
    "->",
    data["Date"].iloc[split_index - 1].date(),
)
print(
    "Periode testing :",
    data["Date"].iloc[split_index].date(),
    "->",
    data["Date"].iloc[-1].date(),
)


def build_preprocessor(numeric_features):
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
                numeric_features,
            ),
        ]
    )


def build_pipeline(estimator, numeric_features):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features)),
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


def multiclass_brier(target, probabilities):
    onehot = np.zeros_like(probabilities)

    for index, label in enumerate(target):
        onehot[index, LABELS.index(label)] = 1.0

    return float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))


def evaluate_probabilities(target, probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.clip(probabilities, 1e-6, 1.0)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predictions = [LABELS[index] for index in np.argmax(probabilities, axis=1)]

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


def evaluate_model(model, features, target):
    return evaluate_probabilities(target, aligned_probabilities(model, features))


def cross_validate(pipeline, features, target, n_splits=CV_SPLITS):
    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []

    for train_idx, validation_idx in splitter.split(features):
        fold_model = clone(pipeline)
        fold_model.fit(features.iloc[train_idx], target.iloc[train_idx])
        fold_metrics.append(
            evaluate_model(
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


def market_probabilities(frame):
    columns = ["market_prob_away", "market_prob_draw", "market_prob_home"]
    values = frame[columns].to_numpy(dtype=float)
    complete = ~np.isnan(values).any(axis=1)
    return values[complete], frame.index[complete], complete


# ============================================================
# 1. MODEL TANPA ODDS (dari run train_model.py)
# ============================================================

base_metrics = {}
base_model_name = None

if METRICS_FILE.exists():
    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        existing_metrics = json.load(file)

    base_model_name = existing_metrics.get("best_model")
    base_metrics = existing_metrics.get("holdout_metrics", {}).get(
        base_model_name, {}
    )
    if base_metrics:
        print(f"\nModel tanpa odds (dari metrics.json): {base_model_name}")
else:
    existing_metrics = {}
    print("\nPeringatan: metrics.json belum ada. Jalankan train_model.py dulu.")

# ============================================================
# 2. BASELINE PASAR (ODDS)
# ============================================================

market_values, market_index, _ = market_probabilities(X_test_odds)
market_target = y_test.loc[market_index]
market_metrics = evaluate_probabilities(market_target, market_values)
market_coverage = len(market_index) / len(y_test)

print("\n" + "=" * 66)
print("BASELINE PASAR (favorit odds rata-rata closing)")
print("=" * 66)
print(f"Cakupan holdout: {len(market_index)}/{len(y_test)} laga")
for metric, value in market_metrics.items():
    print(f"{metric:18s}: {value:.4f}")

# ============================================================
# 3. BASELINE NAIF
# ============================================================

majority_label = y_train.value_counts().idxmax()
baseline_probs = np.zeros((len(y_test), len(LABELS)))
baseline_probs[:, LABELS.index(majority_label)] = 1.0
baseline_metrics = evaluate_probabilities(y_test, baseline_probs)
baseline_metrics["label"] = majority_label

# ============================================================
# 4. CROSS-VALIDATION + HOLDOUT MODEL DENGAN ODDS
# ============================================================

print("\n" + "=" * 66)
print("CROSS-VALIDATION (TimeSeriesSplit) - MODEL + ODDS")
print("=" * 66)

cv_results = {}

for name, estimator in MODEL_CANDIDATES.items():
    pipeline = build_pipeline(estimator, NUMERIC_FEATURES + ODDS_FEATURES)
    cv_results[name] = cross_validate(pipeline, X_train_odds, y_train)
    print(
        f"{name:26s} F1={cv_results[name]['f1_macro']['mean']:.4f} "
        f"(+/- {cv_results[name]['f1_macro']['std']:.4f}) "
        f"Acc={cv_results[name]['accuracy']['mean']:.4f}"
    )

print("\n" + "=" * 66)
print("EVALUASI HOLDOUT - MODEL + ODDS")
print("=" * 66)

test_results = {}
trained_models = {}

for name, estimator in MODEL_CANDIDATES.items():
    pipeline = build_pipeline(estimator, NUMERIC_FEATURES + ODDS_FEATURES)
    pipeline.fit(X_train_odds, y_train)
    trained_models[name] = pipeline
    test_results[name] = evaluate_model(pipeline, X_test_odds, y_test)

    print("\n" + "-" * 66)
    print("MODEL:", name)
    print("-" * 66)
    for metric, value in test_results[name].items():
        print(f"{metric:18s}: {value:.4f}")

best_name = max(
    cv_results,
    key=lambda name: cv_results[name]["f1_macro"]["mean"],
)
best_pipeline = trained_models[best_name]

print("\nModel terbaik + odds (CV F1-macro):", best_name)

# ============================================================
# 5. PERMUTATION IMPORTANCE PADA MODEL + ODDS
# ============================================================

print("\n" + "=" * 66)
print("PERMUTATION IMPORTANCE - MODEL + ODDS")
print("=" * 66)

importance_frame = X_test_odds
importance_target = y_test

if len(importance_frame) > 300:
    importance_frame = importance_frame.sample(
        n=300, random_state=RANDOM_STATE
    )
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
    zip(ALL_FEATURES, importance.importances_mean),
    key=lambda item: item[1],
    reverse=True,
)

top_features = [
    {"feature": feature, "importance": float(value)}
    for feature, value in importance_values[:15]
]

for item in top_features:
    print(f"{item['feature']:26s}: {item['importance']:.4f}")

# ============================================================
# 6. LATIH ULANG MODEL + ODDS PADA SELURUH DATA
# ============================================================

print("\n" + "=" * 66)
print("MELATIH ULANG MODEL + ODDS PADA SELURUH DATA")
print("=" * 66)

final_pipeline = build_pipeline(
    clone(MODEL_CANDIDATES[best_name]), NUMERIC_FEATURES + ODDS_FEATURES
)
final_pipeline.fit(X_odds, y)

odds_model_path = MODEL_DIR / "best_model_with_odds.pkl"
joblib.dump(final_pipeline, odds_model_path)

# ============================================================
# 7. TABEL PERBANDINGAN
# ============================================================

comparison_rows = []

comparison_rows.append({
    "Model": f"Baseline naif ({majority_label})",
    "Accuracy": baseline_metrics["accuracy"],
    "Precision": baseline_metrics["precision_macro"],
    "Recall": baseline_metrics["recall_macro"],
    "F1-Score": baseline_metrics["f1_macro"],
    "LogLoss": baseline_metrics["log_loss"],
    "Brier": baseline_metrics["brier"],
    "CV_F1_Mean": None,
    "CV_F1_Std": None,
})

comparison_rows.append({
    "Model": "Pasar (Avg closing)",
    "Accuracy": market_metrics["accuracy"],
    "Precision": market_metrics["precision_macro"],
    "Recall": market_metrics["recall_macro"],
    "F1-Score": market_metrics["f1_macro"],
    "LogLoss": market_metrics["log_loss"],
    "Brier": market_metrics["brier"],
    "CV_F1_Mean": None,
    "CV_F1_Std": None,
})

if base_metrics:
    comparison_rows.append({
        "Model": f"{base_model_name} (tanpa odds)",
        "Accuracy": base_metrics.get("accuracy"),
        "Precision": base_metrics.get("precision_macro"),
        "Recall": base_metrics.get("recall_macro"),
        "F1-Score": base_metrics.get("f1_macro"),
        "LogLoss": base_metrics.get("log_loss"),
        "Brier": base_metrics.get("brier"),
        "CV_F1_Mean": None,
        "CV_F1_Std": None,
    })

for name in MODEL_CANDIDATES:
    comparison_rows.append({
        "Model": f"{name} + odds",
        "Accuracy": test_results[name]["accuracy"],
        "Precision": test_results[name]["precision_macro"],
        "Recall": test_results[name]["recall_macro"],
        "F1-Score": test_results[name]["f1_macro"],
        "LogLoss": test_results[name]["log_loss"],
        "Brier": test_results[name]["brier"],
        "CV_F1_Mean": cv_results[name]["f1_macro"]["mean"],
        "CV_F1_Std": cv_results[name]["f1_macro"]["std"],
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv(
    MODEL_DIR / "model_comparison_with_odds.csv", index=False
)

print("\n" + "=" * 66)
print("PERBANDINGAN HOLDOUT")
print("=" * 66)
print(
    comparison_df[
        ["Model", "Accuracy", "F1-Score", "LogLoss", "Brier"]
    ].to_string(index=False)
)

# ============================================================
# 8. SIMPAN METRIK
# ============================================================

existing_metrics.setdefault("odds_experiment", {})
existing_metrics["odds_experiment"].update({
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "odds_features": ODDS_FEATURES,
    "feature_count_with_odds": len(ALL_FEATURES),
    "odds_coverage": {
        "matches_with_odds": odds_coverage,
        "total_matches": int(len(data)),
        "holdout_with_odds": int(len(market_index)),
        "holdout_total": int(len(y_test)),
    },
    "market_baseline_holdout": market_metrics,
    "market_baseline_coverage": float(market_coverage),
    "naive_baseline_holdout": baseline_metrics,
    "with_odds_holdout": test_results,
    "with_odds_cross_validation": cv_results,
    "best_model_with_odds": best_name,
    "top_features_with_odds": top_features,
    "comparison": comparison_rows,
})

with open(METRICS_FILE, "w", encoding="utf-8") as file:
    json.dump(existing_metrics, file, indent=2, ensure_ascii=False)

print("\nModel + odds disimpan di:", odds_model_path)
print("Perbandingan disimpan di:", MODEL_DIR / "model_comparison_with_odds.csv")
print("Metrik diperbarui di:", METRICS_FILE)
print("\nEKSPERIMEN ODDS SELESAI!")
print("=" * 66)
