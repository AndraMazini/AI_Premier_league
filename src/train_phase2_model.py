"""Latih dan simpan model Phase 2 pada seluruh data.

Dua artefak:
    1. best_model_phase2.pkl
       Model terbaik dari backtest: RF + fitur tim tambahan + semua fitur odds.
       Memerlukan fitur opening/closing, dispersi, dan gap bookmaker.

    2. best_model_phase2_deployable.pkl
       Model yang bisa dipakai aplikasi dengan input tiga odds desimal:
       RF + fitur tim tambahan + level/shape pasar.

Output:
    models/best_model_phase2.pkl
    models/best_model_phase2_deployable.pkl
    models/phase2_model_metadata.json
    models/phase2_metrics.json
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.evaluation import LABELS
    from src.features import (
        CATEGORICAL_FEATURES,
        DEPLOYABLE_FEATURES,
        ENHANCED_ALL_FEATURES,
        PHASE2_INPUT_FEATURES,
    )
except ModuleNotFoundError:
    from evaluation import LABELS
    from features import (
        CATEGORICAL_FEATURES,
        DEPLOYABLE_FEATURES,
        ENHANCED_ALL_FEATURES,
        PHASE2_INPUT_FEATURES,
    )


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"
BACKTEST_FILE = MODEL_DIR / "phase2_backtest.json"
ABLATION_FILE = MODEL_DIR / "phase2_ablation.json"
INPUT_EXPERIMENT_FILE = MODEL_DIR / "phase2_input_experiment.json"

RANDOM_STATE = 42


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


def numeric_columns(features):
    return [
        column for column in features if column not in CATEGORICAL_FEATURES
    ]


def main():
    data = pd.read_csv(INPUT_FILE)
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.dropna(subset=["Date", "FTR", "Season"]).copy()
    data = data[data["FTR"].isin(LABELS)].copy()
    data = data.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    print("=" * 72)
    print("       FOOT PREDICT AI - TRAIN PHASE 2 MODELS")
    print("=" * 72)
    print("Dataset:", len(data), "laga")

    model_specs = {
        "full": {
            "file": "best_model_phase2.pkl",
            "features": ENHANCED_ALL_FEATURES,
            "description": (
                "RF + enhanced team features + semua fitur odds "
                "(opening/closing, dispersi, gap). Model riset terbaik."
            ),
        },
        "input": {
            "file": "best_model_phase2_input.pkl",
            "features": PHASE2_INPUT_FEATURES,
            "description": (
                "RF + enhanced team features + fitur pasar dari enam odds "
                "desimal (opening & closing). Model yang dipakai aplikasi."
            ),
        },
        "deployable": {
            "file": "best_model_phase2_deployable.pkl",
            "features": DEPLOYABLE_FEATURES,
            "description": (
                "RF + enhanced team features + level/shape pasar; "
                "cukup tiga odds desimal (eksperimen)"
            ),
        },
    }

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(data)),
        "random_state": RANDOM_STATE,
        "models": {},
    }

    for key, spec in model_specs.items():
        features = spec["features"]
        missing = [column for column in features if column not in data.columns]

        if missing:
            raise ValueError(f"{key}: kolom fitur hilang {missing}")

        numeric_features = numeric_columns(features)
        pipeline = build_pipeline(numeric_features)
        pipeline.fit(data[features], data["FTR"])

        output_path = MODEL_DIR / spec["file"]
        joblib.dump(pipeline, output_path)

        metadata["models"][key] = {
            "file": spec["file"],
            "description": spec["description"],
            "rows": int(len(data)),
            "feature_count": len(features),
            "feature_columns": list(features),
            "classes": list(pipeline.classes_),
        }

        print(
            f"[ok] {key:10s} -> {spec['file']} "
            f"({len(features)} fitur)"
        )

    with open(
        MODEL_DIR / "phase2_model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------
    # Ringkasan metrik Phase 2 untuk dashboard
    # ------------------------------------------------------------
    metrics = {
        "generated_at": metadata["generated_at"],
        "models": metadata["models"],
        "backtest": {},
        "ablation": {},
    }

    if BACKTEST_FILE.exists():
        with open(BACKTEST_FILE, "r", encoding="utf-8") as file:
            backtest = json.load(file)

        summary = {
            row["model"]: row for row in backtest.get("summary", [])
        }
        metrics["backtest"] = {
            "best_model": "RF enhanced+all odds",
            "best": summary.get("RF enhanced+all odds", {}),
            "market": summary.get("Market closing", {}),
            "baseline": summary.get("RF base", {}),
            "bootstrap_vs_reference": backtest.get(
                "bootstrap_vs_reference", {}
            ),
            "mcnemar_vs_reference": backtest.get(
                "mcnemar_vs_reference", {}
            ),
        }

    if ABLATION_FILE.exists():
        with open(ABLATION_FILE, "r", encoding="utf-8") as file:
            ablation = json.load(file)

        summary = {
            row["feature_set"]: row
            for row in ablation.get("summary", [])
        }
        metrics["ablation"] = {
            "best": summary.get("RF enhanced + all odds", {}),
            "deployable": summary.get(
                "RF enhanced + level + shape", {}
            ),
            "market_level": summary.get("RF enhanced + market level", {}),
            "base_shape": summary.get("RF base + shape", {}),
        }

    if INPUT_EXPERIMENT_FILE.exists():
        with open(INPUT_EXPERIMENT_FILE, "r", encoding="utf-8") as file:
            input_experiment = json.load(file)

        summary = {
            row["model"]: row
            for row in input_experiment.get("summary", [])
        }
        metrics["backtest"]["input_model"] = summary.get(
            "RF input odds", {}
        )
        metrics["backtest"]["input_base"] = summary.get("RF base", {})
        metrics["backtest"]["input_market"] = summary.get(
            "Market closing", {}
        )
        metrics["backtest"]["input_bootstrap_vs_base"] = (
            input_experiment.get("bootstrap_vs_base", {})
        )
        metrics["backtest"]["input_mcnemar_vs_base"] = (
            input_experiment.get("mcnemar_vs_base", {})
        )

    with open(
        MODEL_DIR / "phase2_metrics.json", "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("Metadata:", MODEL_DIR / "phase2_model_metadata.json")
    print("Metrik  :", MODEL_DIR / "phase2_metrics.json")
    print("\nMODEL PHASE 2 SELESAI!")
    print("=" * 72)


if __name__ == "__main__":
    main()
