"""Backtest lintas musim untuk eksperimen Phase 2.

Protokol:
    - Expanding window: latih pada semua musim sebelum musim uji.
    - Uji pada 3 musim terakhir secara bergantian (2023/24, 2024/25, 2025/26).
    - Bandingkan model lama, fitur tim tambahan, fitur odds lanjutan, dan
      baseline pasar.
    - Laporkan metrik per fold, metrik gabungan out-of-fold, paired bootstrap,
      dan McNemar test.

Output:
    models/phase2_backtest_folds.csv
    models/phase2_backtest_summary.csv
    models/phase2_backtest.json
    models/phase2_oof_predictions.csv
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.features import (
        ALL_FEATURES,
        ALL_ODDS_FEATURES,
        CATEGORICAL_FEATURES,
        ENHANCED_ALL_FEATURES,
        ENHANCED_FEATURE_COLUMNS,
        ENHANCED_NUMERIC_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
    )
except ModuleNotFoundError:
    from features import (
        ALL_FEATURES,
        ALL_ODDS_FEATURES,
        CATEGORICAL_FEATURES,
        ENHANCED_ALL_FEATURES,
        ENHANCED_FEATURE_COLUMNS,
        ENHANCED_NUMERIC_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
    )


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
LABELS = ["A", "D", "H"]
REPORT_LABELS = ["A", "D", "H"]
METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "log_loss",
    "brier",
    "ece",
    "draw_f1",
    "draw_recall",
]
N_BOOTSTRAP = 500
BOOTSTRAP_METRICS = ["accuracy", "f1_macro", "log_loss", "brier"]

print("=" * 72)
print("       FOOT PREDICT AI - PHASE 2 ROLLING BACKTEST")
print("=" * 72)


def load_data():
    data = pd.read_csv(INPUT_FILE)
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date", "FTR", "Season"]).copy()
    data = data[data["FTR"].isin(LABELS)].copy()
    data = data.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    required = set(ALL_ODDS_FEATURES) | set(ENHANCED_ALL_FEATURES)
    missing = sorted(required - set(data.columns))

    if missing:
        raise ValueError(f"Kolom fitur belum tersedia: {missing}")

    return data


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


def random_forest():
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def hist_gradient_boosting():
    return HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )


def logistic_regression():
    return LogisticRegression(
        max_iter=5000,
        C=0.5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def model_zoo():
    """Kembalikan spesifikasi model: nama -> (factory, fitur, numerik)."""

    return {
        "RF base": (
            random_forest,
            FEATURE_COLUMNS,
            NUMERIC_FEATURES,
        ),
        "RF enhanced": (
            random_forest,
            ENHANCED_FEATURE_COLUMNS,
            ENHANCED_NUMERIC_FEATURES,
        ),
        "RF base+odds": (
            random_forest,
            ALL_FEATURES,
            NUMERIC_FEATURES + ODDS_FEATURES,
        ),
        "RF enhanced+all odds": (
            random_forest,
            ENHANCED_ALL_FEATURES,
            ENHANCED_NUMERIC_FEATURES + ALL_ODDS_FEATURES,
        ),
        "HGB enhanced+all odds": (
            hist_gradient_boosting,
            ENHANCED_ALL_FEATURES,
            ENHANCED_NUMERIC_FEATURES + ALL_ODDS_FEATURES,
        ),
        "LR enhanced+all odds": (
            logistic_regression,
            ENHANCED_ALL_FEATURES,
            ENHANCED_NUMERIC_FEATURES + ALL_ODDS_FEATURES,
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


def market_probabilities(frame, prefix="market"):
    columns = [
        f"{prefix}_prob_away",
        f"{prefix}_prob_draw",
        f"{prefix}_prob_home",
    ]
    values = frame[columns].to_numpy(dtype=float)
    values = np.clip(values, 1e-6, 1.0)
    values = values / values.sum(axis=1, keepdims=True)
    return values


def evaluate_probabilities(target, probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.clip(probabilities, 1e-6, 1.0)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)

    target = np.asarray(target)
    predictions = np.array(LABELS)[np.argmax(probabilities, axis=1)]

    onehot = np.zeros_like(probabilities)
    for index, label in enumerate(target):
        onehot[index, LABELS.index(label)] = 1.0

    confidences = probabilities.max(axis=1)
    correct = (predictions == target).astype(float)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0

    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidences > lower) & (confidences <= upper)

        if mask.any():
            ece += mask.mean() * abs(
                correct[mask].mean() - confidences[mask].mean()
            )

    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision_macro": float(
            precision_score(
                target, predictions, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                target, predictions, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(target, predictions, average="macro", zero_division=0)
        ),
        "log_loss": float(log_loss(target, probabilities, labels=LABELS)),
        "brier": float(
            np.mean(np.sum((probabilities - onehot) ** 2, axis=1))
        ),
        "ece": float(ece),
        "draw_f1": float(
            f1_score(
                target,
                predictions,
                labels=["D"],
                average="macro",
                zero_division=0,
            )
        ),
        "draw_recall": float(
            recall_score(
                target,
                predictions,
                labels=["D"],
                average="macro",
                zero_division=0,
            )
        ),
    }


def metric_value(target, probabilities, metric):
    values = evaluate_probabilities(target, probabilities)
    return values[metric]


def paired_bootstrap(target, probs_a, probs_b, metric, n_boot=N_BOOTSTRAP):
    rng = np.random.default_rng(RANDOM_STATE)
    target = np.asarray(target)
    count = len(target)
    differences = []

    for _ in range(n_boot):
        indices = rng.integers(0, count, count)
        sampled_target = target[indices]
        differences.append(
            metric_value(sampled_target, probs_a[indices], metric)
            - metric_value(sampled_target, probs_b[indices], metric)
        )

    differences = np.asarray(differences)
    lower, upper = np.percentile(differences, [2.5, 97.5])
    p_value = 2.0 * min(
        float(np.mean(differences <= 0.0)),
        float(np.mean(differences >= 0.0)),
    )

    return {
        "mean_diff": float(np.mean(differences)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "p_value": float(min(1.0, p_value)),
    }


def mcnemar_test(target, probs_a, probs_b):
    target = np.asarray(target)
    pred_a = np.array(LABELS)[np.argmax(probs_a, axis=1)]
    pred_b = np.array(LABELS)[np.argmax(probs_b, axis=1)]

    correct_a = pred_a == target
    correct_b = pred_b == target

    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    discordant = only_a + only_b

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = 2.0 * float(
            stats.binom.cdf(min(only_a, only_b), discordant, 0.5)
        )
        p_value = min(1.0, p_value)

    return {
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "p_value": p_value,
    }


def main():
    data = load_data()
    seasons = sorted(data["Season"].unique())

    if len(seasons) < 4:
        raise ValueError("Butuh minimal 4 musim untuk rolling backtest.")

    test_seasons = seasons[-3:]
    zoo = model_zoo()

    print("Dataset:", len(data), "laga")
    print("Musim:", ", ".join(seasons))
    print("Musim uji:", ", ".join(test_seasons))
    print("Model:", ", ".join(zoo))
    print()

    fold_rows = []
    oof_probabilities = {name: [] for name in zoo}
    oof_targets = []
    oof_metadata = []

    for test_season in test_seasons:
        train = data[data["Season"] < test_season].copy()
        test = data[data["Season"] == test_season].copy()

        if train.empty or test.empty:
            continue

        target_train = train["FTR"]
        target_test = test["FTR"]

        print("-" * 72)
        print(
            f"FOLD {test_season} | train {len(train)} | test {len(test)}"
        )
        print("-" * 72)

        for name, (factory, features, numeric_features) in zoo.items():
            pipeline = build_pipeline(factory(), numeric_features)
            pipeline.fit(train[features], target_train)
            probabilities = aligned_probabilities(pipeline, test[features])
            metrics = evaluate_probabilities(target_test, probabilities)

            fold_rows.append({
                "fold": test_season,
                "model": name,
                "n_train": len(train),
                "n_test": len(test),
                **metrics,
            })
            oof_probabilities[name].append(probabilities)
            print(
                f"  {name:28s} acc={metrics['accuracy']:.4f} "
                f"f1={metrics['f1_macro']:.4f} "
                f"ll={metrics['log_loss']:.4f} "
                f"brier={metrics['brier']:.4f}"
            )

        baseline_specs = {
            "Baseline H": np.tile(
                np.array([0.0, 0.0, 1.0]), (len(test), 1)
            ),
            "Market closing": market_probabilities(test, "market"),
            "Market opening": market_probabilities(test, "open"),
        }

        for name, probabilities in baseline_specs.items():
            metrics = evaluate_probabilities(target_test, probabilities)
            fold_rows.append({
                "fold": test_season,
                "model": name,
                "n_train": len(train),
                "n_test": len(test),
                **metrics,
            })
            oof_probabilities.setdefault(name, []).append(probabilities)
            print(
                f"  {name:28s} acc={metrics['accuracy']:.4f} "
                f"f1={metrics['f1_macro']:.4f} "
                f"ll={metrics['log_loss']:.4f} "
                f"brier={metrics['brier']:.4f}"
            )

        oof_targets.append(target_test.to_numpy())
        metadata = test[["Date", "Season", "HomeTeam", "AwayTeam", "FTR"]].copy()
        oof_metadata.append(metadata)

        print()

    fold_df = pd.DataFrame(fold_rows)
    target_oof = np.concatenate(oof_targets)
    metadata_oof = pd.concat(oof_metadata, ignore_index=True)

    # ------------------------------------------------------------
    # Ringkasan per model: mean/std antar fold + metrik gabungan OOF
    # ------------------------------------------------------------
    summary_rows = []
    oof_metrics_by_model = {}

    for name, probability_list in oof_probabilities.items():
        probabilities = np.vstack(probability_list)
        oof_metrics = evaluate_probabilities(target_oof, probabilities)
        oof_metrics_by_model[name] = oof_metrics

        subset = fold_df[fold_df["model"] == name]
        row = {"model": name}

        for metric in METRICS:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=0))
            row[f"{metric}_oof"] = float(oof_metrics[metric])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "f1_macro_oof", ascending=False
    ).reset_index(drop=True)

    # ------------------------------------------------------------
    # Uji signifikansi terhadap model produksi saat ini (RF base)
    # ------------------------------------------------------------
    reference = "RF base"
    reference_probabilities = np.vstack(oof_probabilities[reference])

    bootstrap_results = {}
    mcnemar_results = {}

    for name, probability_list in oof_probabilities.items():
        if name == reference:
            continue

        probabilities = np.vstack(probability_list)
        bootstrap_results[name] = {
            metric: paired_bootstrap(
                target_oof, probabilities, reference_probabilities, metric
            )
            for metric in BOOTSTRAP_METRICS
        }
        mcnemar_results[name] = mcnemar_test(
            target_oof, probabilities, reference_probabilities
        )

    # ------------------------------------------------------------
    # Simpan prediksi OOF untuk eksperimen blending/stacking
    # ------------------------------------------------------------
    oof_frame = metadata_oof.copy()
    for name, probability_list in oof_probabilities.items():
        probabilities = np.vstack(probability_list)
        safe_name = name.lower().replace(" ", "_").replace("+", "plus")
        for index, label in enumerate(LABELS):
            oof_frame[f"{safe_name}__prob_{label.lower()}"] = probabilities[:, index]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(MODEL_DIR / "phase2_backtest_folds.csv", index=False)
    summary_df.to_csv(MODEL_DIR / "phase2_backtest_summary.csv", index=False)
    oof_frame.to_csv(MODEL_DIR / "phase2_oof_predictions.csv", index=False)

    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "seasons": seasons,
            "test_seasons": test_seasons,
            "reference_model": reference,
            "bootstrap_iterations": N_BOOTSTRAP,
            "random_state": RANDOM_STATE,
            "features": {
                "base": len(FEATURE_COLUMNS),
                "enhanced": len(ENHANCED_FEATURE_COLUMNS),
                "odds": len(ALL_ODDS_FEATURES),
                "enhanced_all": len(ENHANCED_ALL_FEATURES),
            },
        },
        "fold_rows": fold_df.to_dict(orient="records"),
        "summary": summary_df.to_dict(orient="records"),
        "oof_metrics": oof_metrics_by_model,
        "bootstrap_vs_reference": bootstrap_results,
        "mcnemar_vs_reference": mcnemar_results,
    }

    with open(MODEL_DIR / "phase2_backtest.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("RINGKASAN OUT-OF-FOLD (3 musim uji)")
    print("=" * 72)
    print(
        summary_df[
            [
                "model",
                "accuracy_oof",
                "f1_macro_oof",
                "log_loss_oof",
                "brier_oof",
                "ece_oof",
                "draw_f1_oof",
                "draw_recall_oof",
            ]
        ].to_string(index=False)
    )

    print("\nBootstrap vs RF base (accuracy, f1_macro, log_loss, brier):")
    for name, metrics in bootstrap_results.items():
        print(f"\n{name}")
        for metric, values in metrics.items():
            print(
                f"  {metric:10s} diff={values['mean_diff']:+.4f} "
                f"CI=[{values['ci_lower']:+.4f}, {values['ci_upper']:+.4f}] "
                f"p={values['p_value']:.4f}"
            )

    print("\nMcNemar vs RF base:")
    for name, values in mcnemar_results.items():
        print(
            f"  {name:28s} only_new={values['only_a_correct']:3d} "
            f"only_base={values['only_b_correct']:3d} "
            f"p={values['p_value']:.4f}"
        )

    print("\nOutput:")
    print("  models/phase2_backtest_folds.csv")
    print("  models/phase2_backtest_summary.csv")
    print("  models/phase2_backtest.json")
    print("  models/phase2_oof_predictions.csv")
    print("\nBACKTEST SELESAI!")
    print("=" * 72)


if __name__ == "__main__":
    main()
