"""Evaluasi model Phase 2 yang bisa dipakai aplikasi.

Model ini hanya memakai fitur tim tambahan + fitur pasar yang dapat dihitung
dari enam odds desimal (opening dan closing). Protokol sama dengan backtest
utama: expanding window, uji pada tiga musim terakhir.

Output:
    models/phase2_input_folds.csv
    models/phase2_input_experiment.json
    models/phase2_input_oof.csv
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
    from src.evaluation import (
        LABELS,
        evaluate_probabilities,
        mcnemar_test,
        paired_bootstrap,
    )
    from src.features import (
        CATEGORICAL_FEATURES,
        ENHANCED_NUMERIC_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
        PHASE2_INPUT_FEATURES,
        PHASE2_INPUT_ODDS_FEATURES,
    )
except ModuleNotFoundError:
    from evaluation import (
        LABELS,
        evaluate_probabilities,
        mcnemar_test,
        paired_bootstrap,
    )
    from features import (
        CATEGORICAL_FEATURES,
        ENHANCED_NUMERIC_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        ODDS_FEATURES,
        PHASE2_INPUT_FEATURES,
        PHASE2_INPUT_ODDS_FEATURES,
    )


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
N_BOOTSTRAP = 500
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
BOOTSTRAP_METRICS = ["accuracy", "f1_macro", "log_loss", "brier"]

INPUT_NUMERIC = ENHANCED_NUMERIC_FEATURES + PHASE2_INPUT_ODDS_FEATURES

print("=" * 72)
print("       FOOT PREDICT AI - PHASE 2 INPUT-ODDS EXPERIMENT")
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


def market_probabilities(frame):
    values = frame[
        ["market_prob_away", "market_prob_draw", "market_prob_home"]
    ].to_numpy(dtype=float)
    values = np.clip(values, 1e-6, 1.0)
    return values / values.sum(axis=1, keepdims=True)


def main():
    data = pd.read_csv(INPUT_FILE)
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.dropna(subset=["Date", "FTR", "Season"]).copy()
    data = data[data["FTR"].isin(LABELS)].copy()
    data = data.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    test_seasons = sorted(data["Season"].unique())[-3:]

    print("Dataset:", len(data), "laga")
    print("Musim uji:", ", ".join(test_seasons))
    print("Fitur input odds:", len(PHASE2_INPUT_FEATURES))
    print()

    fold_rows = []
    input_oof = []
    base_oof = []
    target_oof = []
    metadata = []

    for season in test_seasons:
        train = data[data["Season"] < season].copy()
        test = data[data["Season"] == season].copy()

        input_model = build_pipeline(INPUT_NUMERIC)
        input_model.fit(train[PHASE2_INPUT_FEATURES], train["FTR"])
        input_probs = aligned_probabilities(
            input_model, test[PHASE2_INPUT_FEATURES]
        )

        base_model = build_pipeline(NUMERIC_FEATURES)
        base_model.fit(train[FEATURE_COLUMNS], train["FTR"])
        base_probs = aligned_probabilities(
            base_model, test[FEATURE_COLUMNS]
        )

        market_probs = market_probabilities(test)

        specs = {
            "RF input odds": input_probs,
            "RF base": base_probs,
            "Market closing": market_probs,
        }

        print("-" * 72)
        print(
            f"FOLD {season} | train {len(train)} | test {len(test)}"
        )
        print("-" * 72)

        for name, probs in specs.items():
            metrics = evaluate_probabilities(test["FTR"], probs)
            fold_rows.append({
                "fold": season,
                "model": name,
                "n_train": len(train),
                "n_test": len(test),
                **metrics,
            })
            print(
                f"  {name:18s} acc={metrics['accuracy']:.4f} "
                f"f1={metrics['f1_macro']:.4f} "
                f"ll={metrics['log_loss']:.4f} "
                f"brier={metrics['brier']:.4f}"
            )

        input_oof.append(input_probs)
        base_oof.append(base_probs)
        target_oof.append(test["FTR"].to_numpy())
        metadata.append(
            test[["Date", "Season", "HomeTeam", "AwayTeam", "FTR"]].copy()
        )
        print()

    fold_df = pd.DataFrame(fold_rows)
    target = np.concatenate(target_oof)
    input_probs = np.vstack(input_oof)
    base_probs = np.vstack(base_oof)

    summary_rows = []
    feature_counts = {
        "RF input odds": len(PHASE2_INPUT_FEATURES),
        "RF base": len(FEATURE_COLUMNS),
        "Market closing": len(ODDS_FEATURES),
    }

    for name in ["RF input odds", "RF base", "Market closing"]:
        subset = fold_df[fold_df["model"] == name]
        if name == "RF input odds":
            probs = input_probs
        elif name == "RF base":
            probs = base_probs
        else:
            probs = np.vstack(
                [
                    market_probabilities(
                        data[data["Season"] == season]
                    )
                    for season in test_seasons
                ]
            )

        metrics = evaluate_probabilities(target, probs)
        row = {"model": name, "n_features": feature_counts[name]}

        for metric in METRICS:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=0))
            row[f"{metric}_oof"] = float(metrics[metric])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "accuracy_oof", ascending=False
    ).reset_index(drop=True)

    bootstrap = {
        metric: paired_bootstrap(
            target,
            input_probs,
            base_probs,
            metric,
            n_boot=N_BOOTSTRAP,
            random_state=RANDOM_STATE,
        )
        for metric in BOOTSTRAP_METRICS
    }
    mcnemar = mcnemar_test(target, input_probs, base_probs)

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "test_seasons": test_seasons,
            "features": len(PHASE2_INPUT_FEATURES),
            "bootstrap_iterations": N_BOOTSTRAP,
            "random_state": RANDOM_STATE,
            "reference": "RF base",
        },
        "summary": summary_df.to_dict(orient="records"),
        "folds": fold_df.to_dict(orient="records"),
        "bootstrap_vs_base": bootstrap,
        "mcnemar_vs_base": mcnemar,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(MODEL_DIR / "phase2_input_folds.csv", index=False)

    oof = pd.concat(metadata, ignore_index=True)
    for index, label in enumerate(LABELS):
        oof[f"input_model__prob_{label.lower()}"] = input_probs[:, index]
        oof[f"rf_base__prob_{label.lower()}"] = base_probs[:, index]
    oof.to_csv(MODEL_DIR / "phase2_input_oof.csv", index=False)

    with open(
        MODEL_DIR / "phase2_input_experiment.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("RINGKASAN OUT-OF-FOLD")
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
            ]
        ].to_string(index=False)
    )

    print("\nBootstrap input odds vs RF base:")
    for metric, values in bootstrap.items():
        print(
            f"  {metric:10s} diff={values['mean_diff']:+.4f} "
            f"CI=[{values['ci_lower']:+.4f}, {values['ci_upper']:+.4f}] "
            f"p={values['p_value']:.4f}"
        )

    print(
        "\nMcNemar: "
        f"only_input={mcnemar['only_a_correct']} "
        f"only_base={mcnemar['only_b_correct']} "
        f"p={mcnemar['p_value']:.4f}"
    )

    print("\nOutput:")
    print("  models/phase2_input_folds.csv")
    print("  models/phase2_input_experiment.json")
    print("  models/phase2_input_oof.csv")
    print("\nEXPERIMENT SELESAI!")
    print("=" * 72)


if __name__ == "__main__":
    main()
