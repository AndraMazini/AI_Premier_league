"""Ablation fitur Phase 2.

Menguji kelompok fitur mana yang benar-benar menambah nilai:
    - fitur tim lama
    - fitur tim tambahan (season, streak, diff)
    - fitur pasar level + shape (bisa dihitung dari 3 odds)
    - fitur odds lengkap (opening/closing, dispersi, gap)

Output:
    models/phase2_ablation.csv
    models/phase2_ablation.json
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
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
        DIFF_FEATURES,
        ENHANCED_ALL_FEATURES,
        ENHANCED_FEATURE_COLUMNS,
        EXTRA_TEAM_FEATURES,
        FEATURE_COLUMNS,
        MARKET_SHAPE_FEATURES,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
    )
except ModuleNotFoundError:
    from evaluation import LABELS, evaluate_probabilities
    from features import (
        ALL_ODDS_FEATURES,
        CATEGORICAL_FEATURES,
        DIFF_FEATURES,
        ENHANCED_ALL_FEATURES,
        ENHANCED_FEATURE_COLUMNS,
        EXTRA_TEAM_FEATURES,
        FEATURE_COLUMNS,
        MARKET_SHAPE_FEATURES,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
    )


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
MARKET_SHAPE = MARKET_SHAPE_FEATURES

print("=" * 72)
print("       FOOT PREDICT AI - PHASE 2 FEATURE ABLATION")
print("=" * 72)


def build_pipeline(numeric_features):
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
                numeric_features,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def aligned_probabilities(model, features):
    raw = model.predict_proba(features)
    aligned = np.zeros((len(features), len(LABELS)))

    for index, label in enumerate(model.classes_):
        aligned[:, LABELS.index(label)] = raw[:, index]

    aligned = np.clip(aligned, 1e-6, 1.0)
    return aligned / aligned.sum(axis=1, keepdims=True)


def main():
    data = pd.read_csv(INPUT_FILE)
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.dropna(subset=["Date", "FTR", "Season"]).copy()
    data = data[data["FTR"].isin(LABELS)].copy()
    data = data.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    seasons = sorted(data["Season"].unique())
    test_seasons = seasons[-3:]

    extra_team_columns = [
        f"{side}_{name}"
        for side in ["home", "away"]
        for name in EXTRA_TEAM_FEATURES
    ]

    feature_sets = {
        "RF base": FEATURE_COLUMNS,
        "RF + diff": FEATURE_COLUMNS + DIFF_FEATURES,
        "RF + season": FEATURE_COLUMNS + extra_team_columns,
        "RF enhanced": ENHANCED_FEATURE_COLUMNS,
        "RF base + shape": (
            FEATURE_COLUMNS + ODDS_FEATURES + MARKET_SHAPE
        ),
        "RF enhanced + market level": (
            ENHANCED_FEATURE_COLUMNS + ODDS_FEATURES
        ),
        "RF enhanced + level + shape": (
            ENHANCED_FEATURE_COLUMNS + ODDS_FEATURES + MARKET_SHAPE
        ),
        "RF enhanced + all odds": ENHANCED_ALL_FEATURES,
    }

    print("Dataset:", len(data), "laga")
    print("Musim uji:", ", ".join(test_seasons))
    print()

    fold_rows = []
    oof_probs = {name: [] for name in feature_sets}
    oof_targets = []

    for test_season in test_seasons:
        train = data[data["Season"] < test_season].copy()
        test = data[data["Season"] == test_season].copy()
        target_train = train["FTR"]
        target_test = test["FTR"]

        print("-" * 72)
        print(
            f"FOLD {test_season} | train {len(train)} | test {len(test)}"
        )
        print("-" * 72)

        for name, features in feature_sets.items():
            missing = [column for column in features if column not in data.columns]

            if missing:
                raise ValueError(f"{name}: kolom hilang {missing}")

            numeric_features = [
                column
                for column in features
                if column not in CATEGORICAL_FEATURES
            ]
            pipeline = build_pipeline(numeric_features)
            pipeline.fit(train[features], target_train)
            probs = aligned_probabilities(pipeline, test[features])
            metrics = evaluate_probabilities(target_test, probs)

            fold_rows.append({
                "fold": test_season,
                "feature_set": name,
                "n_features": len(features),
                "n_train": len(train),
                "n_test": len(test),
                **metrics,
            })
            oof_probs[name].append(probs)
            print(
                f"  {name:32s} acc={metrics['accuracy']:.4f} "
                f"f1={metrics['f1_macro']:.4f} "
                f"ll={metrics['log_loss']:.4f} "
                f"brier={metrics['brier']:.4f}"
            )

        oof_targets.append(target_test.to_numpy())
        print()

    fold_df = pd.DataFrame(fold_rows)
    target_oof = np.concatenate(oof_targets)

    summary_rows = []

    for name, probability_list in oof_probs.items():
        probs = np.vstack(probability_list)
        metrics = evaluate_probabilities(target_oof, probs)
        subset = fold_df[fold_df["feature_set"] == name]
        row = {
            "feature_set": name,
            "n_features": int(subset["n_features"].iloc[0]),
        }

        for metric in [
            "accuracy",
            "f1_macro",
            "log_loss",
            "brier",
            "ece",
            "draw_f1",
        ]:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=0))
            row[f"{metric}_oof"] = float(metrics[metric])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "log_loss_oof", ascending=True
    ).reset_index(drop=True)

    fold_df.to_csv(MODEL_DIR / "phase2_ablation.csv", index=False)

    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "test_seasons": test_seasons,
            "random_state": RANDOM_STATE,
            "feature_sets": {
                name: len(features) for name, features in feature_sets.items()
            },
        },
        "fold_rows": fold_df.to_dict(orient="records"),
        "summary": summary_df.to_dict(orient="records"),
    }

    with open(
        MODEL_DIR / "phase2_ablation.json", "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("RINGKASAN OUT-OF-FOLD")
    print("=" * 72)
    print(
        summary_df[
            [
                "feature_set",
                "n_features",
                "accuracy_oof",
                "f1_macro_oof",
                "log_loss_oof",
                "brier_oof",
                "ece_oof",
            ]
        ].to_string(index=False)
    )

    print("\nOutput:")
    print("  models/phase2_ablation.csv")
    print("  models/phase2_ablation.json")
    print("\nABLATION SELESAI!")
    print("=" * 72)


if __name__ == "__main__":
    main()
