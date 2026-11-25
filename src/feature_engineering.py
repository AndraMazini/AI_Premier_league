
import pandas as pd
from pathlib import Path

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_combined_clean.csv"
OUTPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"

print("=" * 55)
print("       FOOT PREDICT AI - FEATURE ENGINEERING")
print("=" * 55)

# ==========================================
# 2. MEMBACA DATA
# ==========================================

data = pd.read_csv(INPUT_FILE)
data["Date"] = pd.to_datetime(data["Date"])

data = data.sort_values(
    ["Date", "HomeTeam", "AwayTeam"]
).reset_index(drop=True)

# ==========================================
# 3. MENYIAPKAN RIWAYAT TIM
# ==========================================

history = {}
feature_rows = []

def calculate_features(team):
    matches = history.get(team, [])[-5:]

    if not matches:
        return {
            "form_points_avg": 0,
            "goals_for_avg": 0,
            "goals_against_avg": 0,
            "win_rate": 0,
            "matches_played": 0
        }

    return {
        "form_points_avg": sum(m["points"] for m in matches) / len(matches),
        "goals_for_avg": sum(m["gf"] for m in matches) / len(matches),
        "goals_against_avg": sum(m["ga"] for m in matches) / len(matches),
        "win_rate": sum(m["points"] == 3 for m in matches) / len(matches),
        "matches_played": len(matches)
    }

# ==========================================
# 4. MEMBUAT FITUR SEBELUM PERTANDINGAN
# ==========================================

for _, row in data.iterrows():

    home = row["HomeTeam"]
    away = row["AwayTeam"]

    # Menghitung performa berdasarkan pertandingan sebelumnya
    home_features = calculate_features(home)
    away_features = calculate_features(away)

    features = {
        "Date": row["Date"],
        "HomeTeam": home,
        "AwayTeam": away
    }

    for key, value in home_features.items():
        features["home_" + key] = value

    for key, value in away_features.items():
        features["away_" + key] = value

    # Target prediksi
    features["FTR"] = row["FTR"]

    feature_rows.append(features)

    # ======================================
    # 5. MEMPERBARUI RIWAYAT SETELAH MATCH
    # ======================================

    if row["FTR"] == "H":
        home_points = 3
        away_points = 0
    elif row["FTR"] == "A":
        home_points = 0
        away_points = 3
    else:
        home_points = 1
        away_points = 1

    if home not in history:
        history[home] = []

    if away not in history:
        history[away] = []

    history[home].append({
        "points": home_points,
        "gf": row["FTHG"],
        "ga": row["FTAG"]
    })

    history[away].append({
        "points": away_points,
        "gf": row["FTAG"],
        "ga": row["FTHG"]
    })

# ==========================================
# 6. MENYIMPAN HASIL
# ==========================================

features_df = pd.DataFrame(feature_rows)

features_df.to_csv(OUTPUT_FILE, index=False)

print("\nFeature Engineering berhasil!")

print("Total data:", len(features_df))
print("Total fitur:", len(features_df.columns))

print("\nDaftar kolom:")
print(features_df.columns.tolist())

print("\nLima data pertama:")
print(features_df.head())

print("\nLokasi file:")
print(OUTPUT_FILE)

print("\nFeature Engineering selesai!")
print("=" * 55)
