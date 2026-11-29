import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.explain import (
    OVERRIDE_LIMITS,
    apply_overrides,
    explain_prediction,
    load_baseline,
)
from src.features import FeatureBuilder
from src.simulator import run_simulation

app = Flask(__name__)


def format_season(season):
    if season.startswith("season-") and len(season.split("-")[-1]) == 4:
        code = season.split("-")[-1]
        return f"20{code[:2]}/{code[2:]}"
    return season


app.jinja_env.filters["season_label"] = format_season

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "dataset" / "processed" / "epl_combined_clean.csv"
FEATURES_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_FILE = BASE_DIR / "models" / "best_model.pkl"
METRICS_FILE = BASE_DIR / "models" / "metrics.json"

data = pd.read_csv(DATA_FILE)
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data = data.dropna(
    subset=["Date", "HomeTeam", "AwayTeam", "FTR", "FTHG", "FTAG"]
)
data = data.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

builder = FeatureBuilder().fit(data)
model = joblib.load(MODEL_FILE)

teams = sorted(builder.history.keys())

PREDICTION_DATE = data["Date"].max() + pd.Timedelta(days=7)

BASELINE = load_baseline(FEATURES_FILE) if FEATURES_FILE.exists() else {}

FEATURE_LABELS = {
    "elo_diff": "Selisih rating Elo",
    "home_elo": "Rating Elo tuan rumah",
    "away_elo": "Rating Elo tim tamu",
    "home_sos_5": "Kekuatan lawan tuan rumah",
    "away_sos_5": "Kekuatan lawan tim tamu",
    "home_conversion_5": "Efisiensi tembakan tuan rumah",
    "away_conversion_5": "Efisiensi tembakan tim tamu",
    "home_shots_5": "Volume tembakan tuan rumah",
    "away_shots_5": "Volume tembakan tim tamu",
    "home_xg_5": "Expected goals tuan rumah",
    "away_xg_5": "Expected goals tim tamu",
    "h2h_avg_gd": "Selisih gol head-to-head",
    "h2h_home_win_rate": "Rekor head-to-head tuan rumah",
    "h2h_draw_rate": "Frekuensi seri head-to-head",
    "home_form_pts_5": "Form 5 laga tuan rumah",
    "away_form_pts_5": "Form 5 laga tim tamu",
    "home_form_pts_10": "Form 10 laga tuan rumah",
    "away_form_pts_10": "Form 10 laga tim tamu",
    "home_home_pts_5": "Performa kandang tuan rumah",
    "away_away_pts_5": "Performa tandang tim tamu",
    "home_rest_days": "Istirahat tuan rumah",
    "away_rest_days": "Istirahat tim tamu",
    "home_matches_played": "Pengalaman tuan rumah",
    "away_matches_played": "Pengalaman tim tamu",
}

WHAT_IF_CONTROLS = [
    {"name": "home_form_pts_5", "label": "Form kandang (poin/laga)", "min": 0, "max": 3, "step": 0.1},
    {"name": "away_form_pts_5", "label": "Form tamu (poin/laga)", "min": 0, "max": 3, "step": 0.1},
    {"name": "home_elo", "label": "Elo tuan rumah", "min": 1300, "max": 1800, "step": 1},
    {"name": "away_elo", "label": "Elo tim tamu", "min": 1300, "max": 1800, "step": 1},
    {"name": "home_rest_days", "label": "Istirahat tuan rumah (hari)", "min": 0, "max": 21, "step": 1},
    {"name": "away_rest_days", "label": "Istirahat tamu (hari)", "min": 0, "max": 21, "step": 1},
]

SIMULATION_RUNS = 10000
SIMULATION_CACHE = {}


def humanize_feature(feature):
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def load_metrics():
    if not METRICS_FILE.exists():
        return {}

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


metrics = load_metrics()


def build_model_stats():
    dataset = metrics.get("dataset", {})
    best_model = metrics.get("best_model", "N/A")
    holdout = metrics.get("holdout_metrics", {}).get(best_model, {})

    return {
        "rows": dataset.get("rows", len(data)),
        "seasons": int(data["Season"].nunique()) if "Season" in data.columns else 5,
        "best_model": best_model,
        "accuracy": round(holdout.get("accuracy", 0) * 100, 2),
        "f1_macro": round(holdout.get("f1_macro", 0) * 100, 2),
        "log_loss": round(holdout.get("log_loss", 0), 4),
        "test_rows": dataset.get("test_rows", 0),
        "baseline_accuracy": round(
            metrics.get("baselines", {})
            .get("majority_class", {})
            .get("accuracy", 0)
            * 100,
            2,
        ),
        "generated_at": metrics.get("generated_at", "-"),
    }


def build_top_factors(limit=6):
    features = metrics.get("top_features", [])

    if not features:
        return []

    maximum = max(item["importance"] for item in features) or 1.0

    return [
        {
            "label": humanize_feature(item["feature"]),
            "importance": round(item["importance"], 4),
            "relative": round(item["importance"] / maximum * 100, 1),
        }
        for item in features[:limit]
    ]


def format_contributions(explanation):
    return [
        {
            "label": humanize_feature(item["feature"]),
            "feature": item["feature"],
            "delta": round(item["delta"] * 100, 2),
            "relative": round(item["relative"], 1),
            "direction": item["direction"],
        }
        for item in explanation["contributions"]
    ]


def build_what_if_controls(base_features):
    controls = []

    for control in WHAT_IF_CONTROLS:
        item = dict(control)
        value = float(base_features.get(control["name"], control["min"]))
        item["value"] = round(min(max(value, control["min"]), control["max"]), 2)
        controls.append(item)

    return controls


def get_team_history(team):
    return builder.history.get(team, [])


def calculate_team_form(team):
    history = get_team_history(team)
    last_matches = history[-5:]

    if not last_matches:
        return {
            "form_points_avg": 0,
            "goals_for_avg": 0,
            "goals_against_avg": 0,
            "win_rate": 0,
            "matches_played": 0,
            "total_points": 0,
            "recent_matches": [],
            "stats": {},
        }

    def average(column):
        return round(
            sum(match[column] for match in last_matches) / len(last_matches),
            2,
        )

    points = [match["points"] for match in last_matches]

    stats = {
        "shots": average("shots"),
        "shots_on_target": average("sot"),
        "shots_off_target": round(average("shots") - average("sot"), 2),
        "corners": average("corners"),
        "fouls": average("fouls"),
        "yellow_cards": average("yellow"),
        "red_cards": average("red"),
        "goals_for": average("gf"),
        "goals_against": average("ga"),
    }

    stats["shot_accuracy"] = (
        round(stats["shots_on_target"] / stats["shots"] * 100, 2)
        if stats["shots"] > 0
        else 0
    )

    recent_matches = []

    for match in reversed(last_matches):
        recent_matches.append({
            "date": match["date"].strftime("%d/%m/%Y"),
            "opponent": match["opponent"],
            "score": f'{int(match["gf"])}-{int(match["ga"])}',
            "result": (
                "W" if match["points"] == 3
                else "D" if match["points"] == 1
                else "L"
            ),
            "points": match["points"],
            "shots": int(match["shots"]),
            "shots_on_target": int(match["sot"]),
            "shots_off_target": int(match["shots"] - match["sot"]),
            "corners": int(match["corners"]),
            "fouls": int(match["fouls"]),
            "yellow_cards": int(match["yellow"]),
            "red_cards": int(match["red"]),
        })

    return {
        "form_points_avg": round(sum(points) / len(points), 2),
        "goals_for_avg": stats["goals_for"],
        "goals_against_avg": stats["goals_against"],
        "win_rate": round(sum(p == 3 for p in points) / len(points), 4),
        "matches_played": len(last_matches),
        "total_points": sum(points),
        "recent_matches": recent_matches,
        "stats": stats,
    }


def create_prediction_features(home_team, away_team):
    return builder.predict_features(home_team, away_team, PREDICTION_DATE)


def default_cutoff_for(season):
    season_frame = data[data["Season"] == season]

    if season_frame.empty:
        return None

    ordered = season_frame.sort_values("Date")

    return ordered.iloc[len(ordered) // 2]["Date"].date().isoformat()


def get_simulation(season, cutoff):
    key = (season, pd.Timestamp(cutoff).date().isoformat())

    if key not in SIMULATION_CACHE:
        SIMULATION_CACHE[key] = run_simulation(
            data,
            model,
            season,
            cutoff,
            n_sims=SIMULATION_RUNS,
        )

    return SIMULATION_CACHE[key]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probabilities = None
    confidence = None

    selected_home = None
    selected_away = None

    home_form = None
    away_form = None

    explanation_view = None
    what_if_controls = []

    error = None

    if request.method == "POST":
        selected_home = request.form.get("home_team")
        selected_away = request.form.get("away_team")

        if selected_home not in teams or selected_away not in teams:
            error = "Tim yang dipilih tidak valid."
        elif selected_home == selected_away:
            error = "Pilih dua tim yang berbeda."
        else:
            try:
                home_form = calculate_team_form(selected_home)
                away_form = calculate_team_form(selected_away)

                input_data = create_prediction_features(
                    selected_home, selected_away
                )

                prediction_code = model.predict(input_data)[0]
                probability_values = model.predict_proba(input_data)[0]
                model_classes = model.classes_

                result_labels = {
                    "H": "Home Win",
                    "D": "Draw",
                    "A": "Away Win",
                }

                probabilities = {}

                for label, probability in zip(
                    model_classes, probability_values
                ):
                    probabilities[result_labels[label]] = round(
                        probability * 100, 2
                    )

                prediction = result_labels[prediction_code]
                confidence = max(probabilities.values())

                if BASELINE:
                    explanation = explain_prediction(
                        model, input_data, BASELINE, prediction_code
                    )
                    explanation_view = format_contributions(explanation)
                    what_if_controls = build_what_if_controls(
                        input_data.iloc[0].to_dict()
                    )

            except Exception as exception:
                error = f"Terjadi kesalahan saat prediksi: {exception}"

    return render_template(
        "index.html",
        teams=teams,
        prediction=prediction,
        probabilities=probabilities,
        confidence=confidence,
        selected_home=selected_home,
        selected_away=selected_away,
        home_form=home_form,
        away_form=away_form,
        explanation=explanation_view,
        what_if_controls=what_if_controls,
        error=error,
        model_stats=build_model_stats(),
        top_factors=build_top_factors(),
    )


@app.route("/api/what-if", methods=["POST"])
def what_if():
    payload = request.get_json(silent=True) or {}

    home_team = payload.get("home_team")
    away_team = payload.get("away_team")
    overrides = payload.get("overrides") or {}

    if home_team not in teams or away_team not in teams:
        return jsonify({"error": "Tim tidak valid."}), 400

    if home_team == away_team:
        return jsonify({"error": "Pilih dua tim berbeda."}), 400

    try:
        input_data = apply_overrides(
            create_prediction_features(home_team, away_team), overrides
        )

        probability_values = model.predict_proba(input_data)[0]
        model_classes = model.classes_

        result_labels = {
            "H": "Home Win",
            "D": "Draw",
            "A": "Away Win",
        }

        probabilities = {
            result_labels[label]: round(float(probability) * 100, 2)
            for label, probability in zip(model_classes, probability_values)
        }

        best_index = int(np.argmax(probability_values))
        prediction_code = model_classes[best_index]

        explanation_view = []

        if BASELINE:
            explanation = explain_prediction(
                model, input_data, BASELINE, prediction_code
            )
            explanation_view = format_contributions(explanation)

        return jsonify({
            "prediction": result_labels[prediction_code],
            "confidence": round(float(probability_values[best_index]) * 100, 2),
            "probabilities": probabilities,
            "explanation": explanation_view,
        })

    except Exception as exception:
        return jsonify({"error": f"Gagal menghitung: {exception}"}), 500


@app.route("/simulator", methods=["GET", "POST"])
def simulator():
    seasons = sorted(data["Season"].unique())
    selected_season = request.values.get("season") or seasons[-1]

    season_frame = data[data["Season"] == selected_season]

    if season_frame.empty:
        selected_season = seasons[-1]
        season_frame = data[data["Season"] == selected_season]

    min_date = season_frame["Date"].min().date().isoformat()
    max_date = season_frame["Date"].max().date().isoformat()

    cutoff = request.values.get("cutoff") or default_cutoff_for(selected_season)

    result = None
    error = None

    if request.method == "POST":
        try:
            result = get_simulation(selected_season, cutoff)
        except Exception as exception:
            error = str(exception)

    return render_template(
        "simulator.html",
        seasons=seasons,
        selected_season=selected_season,
        cutoff=cutoff,
        min_date=min_date,
        max_date=max_date,
        result=result,
        error=error,
        n_sims=SIMULATION_RUNS,
    )


if __name__ == "__main__":
    app.run(debug=True)
