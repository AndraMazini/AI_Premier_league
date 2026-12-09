"""Eksperimen Phase 2 berbasis prediksi out-of-fold.

Fokus:
    1. Blend probabilitas model dengan probabilitas pasar.
    2. Stacking meta-model (model + pasar).
    3. Kalibrasi isotonic per kelas.

Semua pemilihan bobot/meta-model hanya memakai musim SEBELUM musim uji
(expanding window), sehingga tidak ada informasi masa depan yang bocor.
Musim uji pertama tidak punya data sebelumnya; untuk fold itu dipakai aturan
fallback tetap (blend alpha=0.5 atau model mentah).

Output:
    models/phase2_experiments.csv
    models/phase2_experiments.json
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

try:
    from src.evaluation import LABELS, evaluate_probabilities
except ModuleNotFoundError:
    from evaluation import LABELS, evaluate_probabilities


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "models" / "phase2_oof_predictions.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_KEY = "rf_enhancedplusall_odds"
MARKET_KEY = "market_closing"
BASE_KEY = "rf_base"

MODEL_COLUMNS = [f"{MODEL_KEY}__prob_{label.lower()}" for label in LABELS]
MARKET_COLUMNS = [f"{MARKET_KEY}__prob_{label.lower()}" for label in LABELS]
BASE_COLUMNS = [f"{BASE_KEY}__prob_{label.lower()}" for label in LABELS]

ALPHA_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)

print("=" * 72)
print("       FOOT PREDICT AI - PHASE 2 EXPERIMENTS")
print("=" * 72)


def probabilities(frame, columns):
    values = frame[columns].to_numpy(dtype=float)
    values = np.clip(values, 1e-6, 1.0)
    return values / values.sum(axis=1, keepdims=True)


def blend(model_probs, market_probs, alpha):
    return alpha * model_probs + (1.0 - alpha) * market_probs


def tune_alpha(model_probs, market_probs, target):
    best_alpha = 0.5
    best_loss = np.inf

    for alpha in ALPHA_GRID:
        values = blend(model_probs, market_probs, alpha)
        loss = evaluate_probabilities(target, values)["log_loss"]

        if loss < best_loss:
            best_loss = loss
            best_alpha = float(alpha)

    return best_alpha, float(best_loss)


def fit_isotonic(probs, target):
    calibrators = []

    for index, label in enumerate(LABELS):
        binary = (np.asarray(target) == label).astype(int)
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(probs[:, index], binary)
        calibrators.append(calibrator)

    return calibrators


def apply_isotonic(probs, calibrators):
    calibrated = np.column_stack([
        calibrator.predict(probs[:, index])
        for index, calibrator in enumerate(calibrators)
    ])
    calibrated = np.clip(calibrated, 1e-6, 1.0)
    return calibrated / calibrated.sum(axis=1, keepdims=True)


def stack_features(model_probs, market_probs, use_logit=False):
    if not use_logit:
        return np.column_stack([model_probs, market_probs])

    def logit(values):
        values = np.clip(values, 1e-6, 1.0 - 1e-6)
        return np.log(values / (1.0 - values))

    return np.column_stack([logit(model_probs), logit(market_probs)])


def fit_stack(train_frame, use_logit=False):
    features = stack_features(
        probabilities(train_frame, MODEL_COLUMNS),
        probabilities(train_frame, MARKET_COLUMNS),
        use_logit=use_logit,
    )
    meta = LogisticRegression(
        max_iter=5000,
        C=1.0,
        random_state=42,
    )
    meta.fit(features, train_frame["FTR"])
    return meta


def apply_stack(meta, test_frame, use_logit=False):
    features = stack_features(
        probabilities(test_frame, MODEL_COLUMNS),
        probabilities(test_frame, MARKET_COLUMNS),
        use_logit=use_logit,
    )
    raw = meta.predict_proba(features)
    aligned = np.zeros((len(test_frame), len(LABELS)))

    for index, label in enumerate(meta.classes_):
        aligned[:, LABELS.index(label)] = raw[:, index]

    aligned = np.clip(aligned, 1e-6, 1.0)
    return aligned / aligned.sum(axis=1, keepdims=True)


def main():
    oof = pd.read_csv(INPUT_FILE)
    oof["Date"] = pd.to_datetime(oof["Date"])
    seasons = sorted(oof["Season"].unique())

    fold_rows = []
    method_probabilities = {}

    print("Musim uji:", ", ".join(seasons))
    print("Model:", MODEL_KEY)
    print()

    for index, season in enumerate(seasons):
        train = oof[oof["Season"].isin(seasons[:index])].copy()
        test = oof[oof["Season"] == season].copy()

        target_train = train["FTR"]
        target_test = test["FTR"]

        model_test = probabilities(test, MODEL_COLUMNS)
        market_test = probabilities(test, MARKET_COLUMNS)
        model_train = probabilities(train, MODEL_COLUMNS)
        market_train = probabilities(train, MARKET_COLUMNS)

        methods = {
            "Model (RF enhanced+all odds)": model_test,
            "Market closing": market_test,
            "Fixed blend 0.5": blend(model_test, market_test, 0.5),
        }

        if len(train) > 0:
            alpha, _ = tune_alpha(model_train, market_train, target_train)
            methods["Tuned blend"] = blend(model_test, market_test, alpha)

            calibrators = fit_isotonic(model_train, target_train)
            calibrated_train = apply_isotonic(model_train, calibrators)
            calibrated_test = apply_isotonic(model_test, calibrators)
            methods["Isotonic model"] = calibrated_test

            calibrated_alpha, _ = tune_alpha(
                calibrated_train, market_train, target_train
            )
            methods["Isotonic + market"] = blend(
                calibrated_test, market_test, calibrated_alpha
            )

            for name, use_logit in [
                ("Stack linear", False),
                ("Stack logit", True),
            ]:
                meta = fit_stack(train, use_logit=use_logit)
                methods[name] = apply_stack(
                    meta, test, use_logit=use_logit
                )
        else:
            alpha = 0.5
            calibrated_alpha = 0.5
            methods["Tuned blend"] = methods["Fixed blend 0.5"]
            methods["Isotonic model"] = model_test
            methods["Isotonic + market"] = methods["Fixed blend 0.5"]
            methods["Stack linear"] = methods["Fixed blend 0.5"]
            methods["Stack logit"] = methods["Fixed blend 0.5"]

        print("-" * 72)
        print(
            f"FOLD {season} | train {len(train)} | test {len(test)} "
            f"| alpha={alpha:.2f} | calibrated_alpha={calibrated_alpha:.2f}"
        )
        print("-" * 72)

        for name, probs in methods.items():
            metrics = evaluate_probabilities(target_test, probs)
            fold_rows.append({
                "fold": season,
                "method": name,
                "train_rows": len(train),
                "test_rows": len(test),
                "alpha": alpha if name in {
                    "Tuned blend", "Isotonic + market"
                } else None,
                **metrics,
            })
            method_probabilities.setdefault(name, []).append(probs)
            print(
                f"  {name:32s} acc={metrics['accuracy']:.4f} "
                f"f1={metrics['f1_macro']:.4f} "
                f"ll={metrics['log_loss']:.4f} "
                f"brier={metrics['brier']:.4f} "
                f"ece={metrics['ece']:.4f}"
            )

        print()

    fold_df = pd.DataFrame(fold_rows)
    target_oof = np.concatenate([
        oof[oof["Season"] == season]["FTR"].to_numpy()
        for season in seasons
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
            "log_loss",
            "brier",
            "ece",
            "draw_f1",
            "draw_recall",
        ]:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=0))
            row[f"{metric}_oof"] = float(metrics[metric])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "log_loss_oof", ascending=True
    ).reset_index(drop=True)

    fold_df.to_csv(MODEL_DIR / "phase2_experiments.csv", index=False)

    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "seasons": seasons,
            "model_key": MODEL_KEY,
            "market_key": MARKET_KEY,
            "alpha_grid": ALPHA_GRID.tolist(),
            "fallback_first_fold": "alpha=0.5 / model mentah",
        },
        "fold_rows": fold_df.to_dict(orient="records"),
        "summary": summary_df.to_dict(orient="records"),
    }

    with open(
        MODEL_DIR / "phase2_experiments.json", "w", encoding="utf-8"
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
                "log_loss_oof",
                "brier_oof",
                "ece_oof",
                "draw_f1_oof",
            ]
        ].to_string(index=False)
    )

    print("\nOutput:")
    print("  models/phase2_experiments.csv")
    print("  models/phase2_experiments.json")
    print("\nEKSPERIMEN SELESAI!")
    print("=" * 72)


if __name__ == "__main__":
    main()
