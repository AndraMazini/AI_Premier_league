"""Penjelasan prediksi lokal berbasis ablation (occlusion).

Untuk satu pertandingan, setiap fitur numerik diganti ke nilai baseline
(median data training), lalu probabilitas kelas terpilih dihitung ulang.
Selisih probabilitas menunjukkan arah kontribusi fitur tersebut:

- delta positif: fitur mendorong prediksi ke kelas terpilih
- delta negatif: fitur menahan prediksi dari kelas terpilih

Pendekatan ini model-agnostik dan murah secara komputasi karena semua
baris hasil perturbasi diprediksi dalam satu batch.
"""

import pandas as pd

from src.features import NUMERIC_FEATURES

OVERRIDE_LIMITS = {
    "home_form_pts_5": (0.0, 3.0),
    "away_form_pts_5": (0.0, 3.0),
    "home_elo": (1200.0, 1900.0),
    "away_elo": (1200.0, 1900.0),
    "home_rest_days": (0.0, 30.0),
    "away_rest_days": (0.0, 30.0),
}


def load_baseline(features_path, feature_names=None):
    frame = pd.read_csv(features_path)
    baseline = {}
    columns = feature_names or NUMERIC_FEATURES

    for name in columns:
        if name in frame.columns:
            baseline[name] = float(frame[name].median())

    baseline["elo_diff"] = 0.0

    return baseline


def explain_prediction(
    model,
    feature_row,
    baseline,
    target_class,
    top_k=6,
    feature_names=None,
):
    classes = list(model.classes_)
    target_index = classes.index(target_class)

    base_probability = float(model.predict_proba(feature_row)[0][target_index])

    perturbed_rows = []
    explained_features = []
    columns = feature_names or NUMERIC_FEATURES

    for name in columns:
        if name not in baseline:
            continue

        row = feature_row.copy()
        row[name] = baseline[name]
        perturbed_rows.append(row)
        explained_features.append(name)

    if not perturbed_rows:
        return {"base_probability": base_probability, "contributions": []}

    batch = pd.concat(perturbed_rows, ignore_index=True)
    perturbed_probabilities = model.predict_proba(batch)[:, target_index]

    deltas = base_probability - perturbed_probabilities
    ordered = sorted(
        zip(explained_features, deltas),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    max_abs = max(abs(delta) for _, delta in ordered) or 1.0

    contributions = []

    for name, delta in ordered[:top_k]:
        contributions.append({
            "feature": name,
            "delta": float(delta),
            "relative": float(abs(delta) / max_abs * 100),
            "direction": "support" if delta >= 0 else "oppose",
        })

    return {
        "base_probability": base_probability,
        "contributions": contributions,
    }


def apply_overrides(feature_row, overrides):
    row = feature_row.copy()

    for name, (low, high) in OVERRIDE_LIMITS.items():
        if name not in overrides:
            continue

        try:
            value = float(overrides[name])
        except (TypeError, ValueError):
            continue

        row[name] = min(max(value, low), high)

    row["elo_diff"] = row["home_elo"] - row["away_elo"]

    return row
