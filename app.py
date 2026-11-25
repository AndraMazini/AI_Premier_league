
from flask import Flask, render_template, request
from pathlib import Path
import pandas as pd
import joblib

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "dataset" / "processed" / "epl_combined_clean.csv"
MODEL_FILE = BASE_DIR / "models" / "best_model.pkl"

# Membaca dataset
data = pd.read_csv(DATA_FILE)

data["Date"] = pd.to_datetime(
    data["Date"], errors="coerce"
)

data = data.dropna(subset=["Date"])

# Pastikan urutan pertandingan berdasarkan tanggal
data = data.sort_values(
    ["Date", "HomeTeam", "AwayTeam"]
).reset_index(drop=True)

# Memuat model Machine Learning
model = joblib.load(MODEL_FILE)

# Daftar klub
teams = sorted(
    set(data["HomeTeam"].dropna()) |
    set(data["AwayTeam"].dropna())
)

# ==========================================
# 2. FUNGSI MEMBUAT RIWAYAT PERTANDINGAN
# ==========================================

def get_team_history(team):

    history = []

    for _, row in data.iterrows():

        if row["HomeTeam"] == team:

            points_map = {
                "H": 3,
                "D": 1,
                "A": 0
            }

            result = {
                "H": "W",
                "D": "D",
                "A": "L"
            }[row["FTR"]]

            match = {
                "date": row["Date"],
                "opponent": row["AwayTeam"],
                "goals_for": row["FTHG"],
                "goals_against": row["FTAG"],
                "result": result,
                "points": points_map[row["FTR"]],

                "shots": row["HS"],
                "shots_on_target": row["HST"],
                "shots_off_target": row["HS"] - row["HST"],
                "corners": row["HC"],
                "fouls": row["HF"],
                "yellow_cards": row["HY"],
                "red_cards": row["HR"]
            }

            history.append(match)

        elif row["AwayTeam"] == team:

            points_map = {
                "A": 3,
                "D": 1,
                "H": 0
            }

            result = {
                "A": "W",
                "D": "D",
                "H": "L"
            }[row["FTR"]]

            match = {
                "date": row["Date"],
                "opponent": row["HomeTeam"],
                "goals_for": row["FTAG"],
                "goals_against": row["FTHG"],
                "result": result,
                "points": points_map[row["FTR"]],

                "shots": row["AS"],
                "shots_on_target": row["AST"],
                "shots_off_target": row["AS"] - row["AST"],
                "corners": row["AC"],
                "fouls": row["AF"],
                "yellow_cards": row["AY"],
                "red_cards": row["AR"]
            }

            history.append(match)

    return history


# ==========================================
# 3. MENGHITUNG STATISTIK TIM
# ==========================================

def calculate_team_form(team):

    history = get_team_history(team)

    # Lima pertandingan terakhir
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
            "stats": {}
        }

    # Fungsi menghitung rata-rata
    def average(column):

        values = [
            float(match[column])
            for match in last_matches
            if pd.notna(match[column])
        ]

        if not values:
            return 0

        return round(sum(values) / len(values), 2)

    points = [
        match["points"]
        for match in last_matches
    ]

    # Statistik rata-rata per pertandingan
    stats = {

        "shots": average("shots"),

        "shots_on_target": average("shots_on_target"),

        "shots_off_target": average("shots_off_target"),

        "corners": average("corners"),

        "fouls": average("fouls"),

        "yellow_cards": average("yellow_cards"),

        "red_cards": average("red_cards"),

        "goals_for": average("goals_for"),

        "goals_against": average("goals_against")
    }

    # Persentase akurasi tembakan
    if stats["shots"] > 0:

        stats["shot_accuracy"] = round(
            stats["shots_on_target"] /
            stats["shots"] * 100,
            2
        )

    else:

        stats["shot_accuracy"] = 0

    # ======================================
    # 4. RIWAYAT LIMA PERTANDINGAN
    # ======================================

    recent_matches = []

    for match in reversed(last_matches):

        recent_matches.append({

            "date": match["date"].strftime("%d/%m/%Y"),

            "opponent": match["opponent"],

            "score": (
                f'{int(match["goals_for"])}-'
                f'{int(match["goals_against"])}'
            ),

            "result": match["result"],

            "points": match["points"],

            "shots": int(match["shots"]),

            "shots_on_target": int(match["shots_on_target"]),

            "shots_off_target": int(match["shots_off_target"]),

            "corners": int(match["corners"]),

            "fouls": int(match["fouls"]),

            "yellow_cards": int(match["yellow_cards"]),

            "red_cards": int(match["red_cards"])
        })

    # ======================================
    # 5. HASIL PERFORMA TIM
    # ======================================

    return {

        "form_points_avg": round(
            sum(points) / len(points), 2
        ),

        "goals_for_avg": stats["goals_for"],

        "goals_against_avg": stats["goals_against"],

        "win_rate": round(
            sum(p == 3 for p in points) / len(points), 4
        ),

        "matches_played": len(last_matches),

        "total_points": sum(points),

        "recent_matches": recent_matches,

        "stats": stats
    }


# ==========================================
# 6. MEMBUAT FITUR UNTUK MODEL AI
# ==========================================

def create_prediction_features(home_team, away_team):

    home = calculate_team_form(home_team)
    away = calculate_team_form(away_team)

    features = {

        "HomeTeam": home_team,
        "AwayTeam": away_team,

        "home_form_points_avg": home["form_points_avg"],

        "home_goals_for_avg": home["goals_for_avg"],

        "home_goals_against_avg": home["goals_against_avg"],

        "home_win_rate": home["win_rate"],

        "home_matches_played": home["matches_played"],

        "away_form_points_avg": away["form_points_avg"],

        "away_goals_for_avg": away["goals_for_avg"],

        "away_goals_against_avg": away["goals_against_avg"],

        "away_win_rate": away["win_rate"],

        "away_matches_played": away["matches_played"]
    }

    return pd.DataFrame([features])


# ==========================================
# 7. HALAMAN UTAMA
# ==========================================

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    probabilities = None

    selected_home = None
    selected_away = None

    home_form = None
    away_form = None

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

                # Performa kedua tim
                home_form = calculate_team_form(selected_home)

                away_form = calculate_team_form(selected_away)

                # Input untuk model
                input_data = create_prediction_features(
                    selected_home,
                    selected_away
                )

                # Prediksi
                prediction_code = model.predict(input_data)[0]

                # Probabilitas
                probability_values = model.predict_proba(input_data)[0]

                model_classes = model.classes_

                result_labels = {
                    "H": "Home Win",
                    "D": "Draw",
                    "A": "Away Win"
                }

                probabilities = {}

                for label, probability in zip(
                    model_classes,
                    probability_values
                ):

                    probabilities[result_labels[label]] = round(
                        probability * 100, 2
                    )

                prediction = result_labels[prediction_code]

            except Exception as e:

                error = f"Terjadi kesalahan saat prediksi: {e}"

    return render_template(

        "index.html",

        teams=teams,

        prediction=prediction,

        probabilities=probabilities,

        selected_home=selected_home,

        selected_away=selected_away,

        home_form=home_form,

        away_form=away_form,

        error=error
    )


# ==========================================
# 8. MENJALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)
