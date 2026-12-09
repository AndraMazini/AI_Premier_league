"""Eksperimen model dua tahap untuk memperbaiki prediksi draw.

Tahap 1: draw vs non-draw.
Tahap 2: home vs away pada laga non-draw.
Probabilitas digabung:
    P(D) = p_draw
    P(H) = (1 - p_draw) * p_home_given_non_draw
    P(A) = (1 - p_draw) * (1 - p_home_given_non_draw)

Output:
    models/phase2_draw_experiments.csv
    models/phase2_draw_experiments.json
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.evaluation import LABELS, evaluate_probabilities
    from src.features import (
        ALL_ODDS_FEATURES,
        CATEGORICAL_FEATURES,
        ENHANCED_ALL_FEATURES,
        ENHANCED_NUMERIC_FEATURES,
    )
except ModuleNotFoundError:
    from evaluation import LABELS, evaluate_probabilities
    from features import (
        ALL_ODDS_FEATURES,
        CATEGORICAL_FEATURES,
        ENHANCED_ALL_FEATURES,
        ENHANCED_NUMERIC_FEATURES,
    )


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
FEATURES = ENHANCED_ALL_FEATURES
NUMERIC_FEATURES = ENHANCED_NUMERIC_FEATURES + ALL_ODDS_FEATURES

print("=" * 72)
print("       FOOT PREDICT AI - PHASE 2 DRAW EXPERIMENT")
print("=" * 72)


def build_pipeline(estimator):
    preprocessor = ColumnTransformer(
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
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def random_forest(weighted=True):
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample" if weighted else None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def binary_probability(model, features, positive_value):
    raw = model.predict_proba(features)
    classes = list(model.classes_)
    index = classes.index(positive_value)
    return raw[:, index]


def two_stage_probabilities(draw_model, result_model, features):
    p_draw = binary_probability(draw_model, features, True)
    p_home_given_non_draw = binary_probability(
        result_model, features, True
    )

    p_home = (1.0 - p_draw) * p_home_given_non_draw
    p_away = (1.0 - p_draw) * (1.0 - p_home_given_non_draw)
    probabilities = np.column_stack([p_away, p_draw, p_home])
    probabilities = np.clip(probabilities, 1e-6, 1.0)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def main():
    data = pd.read_csv(INPUT_FILE)
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.dropna(
        subset=["Date", "FTR", "Season"]
    ).copy()
    data = data[data["FTR"].isin(LABELS)].copy()
    data = data.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    seasons = sorted(data["Season"].unique())
    test_seasons = seasons[-3:]

    print("Dataset:", len(data), "laga")
    print("Musim uji:", ", ".join(test_seasons))
    print()

    fold_rows = []
    method_probabilities = {}

    for test_season in test_seasons:
        train = data[data["Season"] < test_season].copy()
        test = data[data["Season"] == test_season].copy()

        target_train = train["FTR"]
        target_test = test["FTR"]

        # Baseline satu tahap: model probabilitas langsung.
        standard = build_pipeline(random_forest(weighted=True))
        standard.fit(train[FEATURES], target_train)
        standard_raw = standard.predict_proba(test[FEATURES])
        standard_probs = np.zeros((len(test), len(LABELS)))

        for index, label in enumerate(standard.classes_):
            standard_probs[:, LABELS.index(label)] = standard_raw[:, index]

        standard_probs = np.clip(standard_probs, 1e-6, 1.0)
        standard_probs = standard_probs / standard_probs.sum(
            axis=1, keepdims=True
        )

        # Model dua tahap.
        draw_target = (target_train == "D").astype(int)
        draw_model = build_pipeline(random_forest(weighted=True))
        draw_model.fit(train[FEATURES], draw_target)

        non_draw_train = train[target_train != "D"].copy()
        non_draw_target = (
            non_draw_train["FTR"] == "H"
        ).astype(int)
        result_model = build_pipeline(random_forest(weighted=True))
        result_model.fit(
            non_draw_train[FEATURES], non_draw_target
        )

        two_stage_probs = two_stage_probabilities(
            draw_model, result_model, test[FEATURES]
        )

        market_probs = test[
            [
                "market_prob_away",
                "market_prob_draw",
                "market_prob_home",
            ]
        ].to_numpy(dtype=float)
        market_probs = np.clip(market_probs, 1e-6, 1.0)
        market_probs = market_probs / market_probs.sum(
            axis=1, keepdims=True
        )

        methods = {
            "RF standard": standard_probs,
            "RF two-stage": two_stage_probs,
            "Market closing": market_probs,
        }

        print("-" * 72)
        print(
            f"FOLD {test_season} | train {len(train)} | test {len(test)}"
        )
        print("-" * 72)

        for name, probs in methods.items():
            metrics = evaluate_probabilities(target_test, probs)
            fold_rows.append({
                "fold": test_season,
                "method": name,
                "train_rows": len(train),
                "test_rows": len(test),
                **metrics,
            })
            method_probabilities.setdefault(name, []).append(probs)
            print(
                f"  {name:18s} acc={metrics['accuracy']:.4f} "
                f"f1={metrics['f1_macro']:.4f} "
                f"draw_f1={metrics['draw_f1']:.4f} "
                f"draw_rec={metrics['draw_recall']:.4f} "
                f"ll={metrics['log_loss']:.4f}"
            )

        print()

    fold_df = pd.DataFrame(fold_rows)
    target_oof = np.concatenate([
        data[data["Season"] == season]["FTR"].to_numpy()
        for season in test_seasons
    ])

    summary_rows = []

    for name, probability_list in method_probabilities.items():
        probs = np.vstack(probability_list)
        metrics = evaluate_probabilities(target_oof, probs)
        subset = fold_df[fold_df["method"] == name]
        row = {"method": name}

        for metric in [
            "accuracy",
            "f1_macro",
            "draw_f1",
            "draw_recall",
            "log_loss",
            "brier",
            "ece",
        ]:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=0))
            row[f"{metric}_oof"] = float(metrics[metric])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "f1_macro_oof", ascending=False
    ).reset_index(drop=True)

    fold_df.to_csv(
        MODEL_DIR / "phase2_draw_experiments.csv", index=False
    )

    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "test_seasons": test_seasons,
            "features": len(FEATURES),
            "random_state": RANDOM_STATE,
        },
        "fold_rows": fold_df.to_dict(orient="records"),
        "summary": summary_df.to_dict(orient="records"),
    }

    with open(
        MODEL_DIR / "phase2_draw_experiments.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("RINGKASAN OUT-OF-FOLD")
    print("=" * 72)
    print(
        summary_df[
            [
                "method",
                "accuracy_oof",
                "f1_macro_oof",
                "draw_f1_oof",
                "draw_recall_oof",
                "log_loss_oof",
                "brier_oof",
            ]
        ].to_string(index=False)
    )

    print("\nOutput:")
    print("  models/phase2_draw_experiments.csv")
    print("  models/phase2_draw_experiments.json")
    print("\nEKSPERIMEN DRAW SELESAI!")
    print("=" * 72)


if __name__ == "__main__":
    main()
