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
from src.features import (
    CATEGORICAL_FEATURES,
    DEPLOYABLE_FEATURES,
    FeatureBuilder,
    NUMERIC_FEATURES,
    PHASE2_INPUT_FEATURES,
    input_odds_features,
    odds_to_market_features,
)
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
PHASE2_MODEL_FILE = BASE_DIR / "models" / "best_model_phase2_input.pkl"
PHASE2_DEPLOYABLE_MODEL_FILE = (
    BASE_DIR / "models" / "best_model_phase2_deployable.pkl"
)
PHASE2_METADATA_FILE = BASE_DIR / "models" / "phase2_model_metadata.json"
PHASE2_METRICS_FILE = BASE_DIR / "models" / "phase2_metrics.json"

data = pd.read_csv(DATA_FILE)
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data = data.dropna(
    subset=["Date", "HomeTeam", "AwayTeam", "FTR", "FTHG", "FTAG"]
)
data = data.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

builder = FeatureBuilder().fit(data)
model = joblib.load(MODEL_FILE)

# Model Phase 2 bersifat opsional: hanya dipakai jika pengguna mengisi odds.
phase2_model = None
phase2_feature_columns = []
phase2_numeric_features = []

phase2_deployable_model = None
phase2_deployable_feature_columns = []
phase2_deployable_numeric_features = []

phase2_metadata = {}

if PHASE2_METADATA_FILE.exists():
    try:
        with open(PHASE2_METADATA_FILE, "r", encoding="utf-8") as file:
            phase2_metadata = json.load(file)
    except Exception:
        phase2_metadata = {}


def phase2_model_features(key, fallback):
    columns = (
        phase2_metadata.get("models", {})
        .get(key, {})
        .get("feature_columns", [])
    )
    return list(columns) if columns else list(fallback)


def numeric_feature_list(columns):
    return [
        column for column in columns if column not in CATEGORICAL_FEATURES
    ]


if PHASE2_MODEL_FILE.exists():
    try:
        phase2_model = joblib.load(PHASE2_MODEL_FILE)
        phase2_feature_columns = phase2_model_features(
            "input", PHASE2_INPUT_FEATURES
        )
        phase2_numeric_features = numeric_feature_list(
            phase2_feature_columns
        )
    except Exception:
        phase2_model = None

if PHASE2_DEPLOYABLE_MODEL_FILE.exists():
    try:
        phase2_deployable_model = joblib.load(
            PHASE2_DEPLOYABLE_MODEL_FILE
        )
        phase2_deployable_feature_columns = phase2_model_features(
            "deployable", DEPLOYABLE_FEATURES
        )
        phase2_deployable_numeric_features = numeric_feature_list(
            phase2_deployable_feature_columns
        )
    except Exception:
        phase2_deployable_model = None

teams = sorted(builder.history.keys())

PREDICTION_DATE = data["Date"].max() + pd.Timedelta(days=7)

baseline_features = list(NUMERIC_FEATURES)

if phase2_numeric_features:
    baseline_features = list(
        dict.fromkeys(baseline_features + phase2_numeric_features)
    )

if phase2_deployable_numeric_features:
    baseline_features = list(
        dict.fromkeys(
            baseline_features + phase2_deployable_numeric_features
        )
    )

BASELINE = (
    load_baseline(FEATURES_FILE, baseline_features)
    if FEATURES_FILE.exists()
    else {}
)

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

ODDS_FIELD_LABELS = {
    "open_home": "Opening Home",
    "open_draw": "Opening Draw",
    "open_away": "Opening Away",
    "close_home": "Closing Home",
    "close_draw": "Closing Draw",
    "close_away": "Closing Away",
}
ODDS_FIELD_NAMES = list(ODDS_FIELD_LABELS)


def parse_odds_values(mapping):
    """Baca odds desimal.

    Tiga odds closing saja memakai model Phase 2 ringkas; enam odds
    opening+closing memakai model Phase 2 lengkap. Kosong semua berarti model
    produksi tanpa odds.
    """
    mapping = mapping or {}
    values = {}

    for name in ODDS_FIELD_NAMES:
        raw = str(mapping.get(name, "") or "").strip()

        if not raw:
            values[name] = None
            continue

        try:
            value = float(raw.replace(",", "."))
        except (TypeError, ValueError) as exception:
            raise ValueError(
                f"{ODDS_FIELD_LABELS[name]} harus berupa angka."
            ) from exception

        if not np.isfinite(value) or value <= 1.0:
            raise ValueError(
                f"{ODDS_FIELD_LABELS[name]} harus lebih besar dari 1.0."
            )

        values[name] = value

    provided = [
        name for name in ODDS_FIELD_NAMES if values[name] is not None
    ]

    if not provided:
        return None

    opening_names = ["open_home", "open_draw", "open_away"]
    closing_names = ["close_home", "close_draw", "close_away"]
    opening_complete = all(
        values[name] is not None for name in opening_names
    )
    closing_complete = all(
        values[name] is not None for name in closing_names
    )
    opening_any = any(values[name] is not None for name in opening_names)

    if closing_complete and opening_complete:
        values["mode"] = "full"
        return values

    if closing_complete and not opening_any:
        values["mode"] = "closing"
        return values

    raise ValueError(
        "Isi tiga odds closing saja, atau lengkapi enam odds "
        "opening+closing. Kombinasi lain belum didukung."
    )


def select_prediction_model(odds_values):
    mode = odds_values.get("mode") if odds_values else None

    if (
        mode == "full"
        and phase2_model is not None
        and phase2_feature_columns
    ):
        return {
            "model": phase2_model,
            "feature_columns": phase2_feature_columns,
            "numeric_features": phase2_numeric_features,
            "odds": input_odds_features(
                odds_values["open_home"],
                odds_values["open_draw"],
                odds_values["open_away"],
                odds_values["close_home"],
                odds_values["close_draw"],
                odds_values["close_away"],
            ),
            "label": "Phase 2 · opening + closing odds",
        }

    if (
        mode == "closing"
        and phase2_deployable_model is not None
        and phase2_deployable_feature_columns
    ):
        return {
            "model": phase2_deployable_model,
            "feature_columns": phase2_deployable_feature_columns,
            "numeric_features": phase2_deployable_numeric_features,
            "odds": odds_to_market_features(
                odds_values["close_home"],
                odds_values["close_draw"],
                odds_values["close_away"],
            ),
            "label": "Phase 2 · closing odds",
        }

    return {
        "model": model,
        "feature_columns": None,
        "numeric_features": NUMERIC_FEATURES,
        "odds": None,
        "label": "Produksi · tanpa odds",
    }


def humanize_feature(feature):
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def load_metrics():
    if not METRICS_FILE.exists():
        return {}

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


metrics = load_metrics()


def load_phase2_metrics():
    if not PHASE2_METRICS_FILE.exists():
        return {}

    with open(PHASE2_METRICS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


phase2_metrics = load_phase2_metrics()


def build_model_stats():
    dataset = metrics.get("dataset", {})
    best_model = metrics.get("best_model", "N/A")
    holdout = metrics.get("holdout_metrics", {}).get(best_model, {})

    odds_experiment = metrics.get("odds_experiment", {})
    market = odds_experiment.get("market_baseline_holdout", {})
    odds_best = odds_experiment.get("best_model_with_odds")
    odds_holdout = odds_experiment.get("with_odds_holdout", {}).get(
        odds_best, {}
    )

    phase2_backtest = phase2_metrics.get("backtest", {})
    phase2_input = phase2_backtest.get("input_model", {})
    phase2_market = phase2_backtest.get("input_market", {})
    phase2_closing = phase2_metrics.get("ablation", {}).get(
        "deployable", {}
    )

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
        "market_accuracy": (
            round(market["accuracy"] * 100, 2)
            if "accuracy" in market
            else None
        ),
        "market_f1_macro": (
            round(market["f1_macro"] * 100, 2)
            if "f1_macro" in market
            else None
        ),
        "market_log_loss": (
            round(market["log_loss"], 4) if "log_loss" in market else None
        ),
        "best_model_with_odds": odds_best or "N/A",
        "odds_accuracy": (
            round(odds_holdout["accuracy"] * 100, 2)
            if "accuracy" in odds_holdout
            else None
        ),
        "odds_f1_macro": (
            round(odds_holdout["f1_macro"] * 100, 2)
            if "f1_macro" in odds_holdout
            else None
        ),
        "phase2_accuracy": (
            round(phase2_input["accuracy_oof"] * 100, 2)
            if "accuracy_oof" in phase2_input
            else None
        ),
        "phase2_f1_macro": (
            round(phase2_input["f1_macro_oof"] * 100, 2)
            if "f1_macro_oof" in phase2_input
            else None
        ),
        "phase2_log_loss": (
            round(phase2_input["log_loss_oof"], 4)
            if "log_loss_oof" in phase2_input
            else None
        ),
        "phase2_brier": (
            round(phase2_input["brier_oof"], 4)
            if "brier_oof" in phase2_input
            else None
        ),
        "phase2_market_accuracy": (
            round(phase2_market["accuracy_oof"] * 100, 2)
            if "accuracy_oof" in phase2_market
            else None
        ),
        "phase2_market_log_loss": (
            round(phase2_market["log_loss_oof"], 4)
            if "log_loss_oof" in phase2_market
            else None
        ),
        "phase2_market_brier": (
            round(phase2_market["brier_oof"], 4)
            if "brier_oof" in phase2_market
            else None
        ),
        "phase2_closing_accuracy": (
            round(phase2_closing["accuracy_oof"] * 100, 2)
            if "accuracy_oof" in phase2_closing
            else None
        ),
        "phase2_closing_log_loss": (
            round(phase2_closing["log_loss_oof"], 4)
            if "log_loss_oof" in phase2_closing
            else None
        ),
        "phase2_bootstrap": phase2_backtest.get(
            "input_bootstrap_vs_base", {}
        ),
        "phase2_mcnemar": phase2_backtest.get("input_mcnemar_vs_base", {}),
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


def create_prediction_features(home_team, away_team, selection=None):
    selection = selection or select_prediction_model(None)
    return builder.predict_features(
        home_team,
        away_team,
        PREDICTION_DATE,
        odds=selection["odds"],
        feature_columns=selection["feature_columns"],
    )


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

    odds_values = None
    model_label = None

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
                odds_values = parse_odds_values(request.form)
                selection = select_prediction_model(odds_values)
                prediction_model = selection["model"]
                model_label = selection["label"]

                home_form = calculate_team_form(selected_home)
                away_form = calculate_team_form(selected_away)

                input_data = create_prediction_features(
                    selected_home, selected_away, selection
                )

                prediction_code = prediction_model.predict(input_data)[0]
                probability_values = prediction_model.predict_proba(
                    input_data
                )[0]
                model_classes = prediction_model.classes_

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
                        prediction_model,
                        input_data,
                        BASELINE,
                        prediction_code,
                        feature_names=selection["numeric_features"],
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
        odds_values=odds_values,
        odds_fields=ODDS_FIELD_NAMES,
        model_label=model_label,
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
        odds_values = parse_odds_values(payload.get("odds") or {})
        selection = select_prediction_model(odds_values)
        prediction_model = selection["model"]

        input_data = apply_overrides(
            create_prediction_features(home_team, away_team, selection),
            overrides,
        )

        probability_values = prediction_model.predict_proba(input_data)[0]
        model_classes = prediction_model.classes_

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
                prediction_model,
                input_data,
                BASELINE,
                prediction_code,
                feature_names=selection["numeric_features"],
            )
            explanation_view = format_contributions(explanation)

        return jsonify({
            "prediction": result_labels[prediction_code],
            "confidence": round(float(probability_values[best_index]) * 100, 2),
            "probabilities": probabilities,
            "explanation": explanation_view,
            "model_label": selection["label"],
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
