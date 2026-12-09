import numpy as np
import pandas as pd
from pathlib import Path

try:
    from src.features import (
        ALL_ODDS_FEATURES,
        FeatureBuilder,
        FEATURE_COLUMNS,
        ODDS_FEATURES,
    )
except ModuleNotFoundError:
    from features import (
        ALL_ODDS_FEATURES,
        FeatureBuilder,
        FEATURE_COLUMNS,
        ODDS_FEATURES,
    )


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_combined_clean.csv"
OUTPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"

print("=" * 60)
print("       FOOT PREDICT AI - FEATURE ENGINEERING")
print("=" * 60)

data = pd.read_csv(INPUT_FILE)
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

data = data.dropna(
    subset=["Date", "HomeTeam", "AwayTeam", "FTR", "FTHG", "FTAG"]
)

data = data.sort_values(
    ["Date", "HomeTeam", "AwayTeam"]
).reset_index(drop=True)

builder = FeatureBuilder()
features_df = builder.build_training_frame(data)

# Odds adalah informasi level-laga (bukan riwayat tim), jadi ditempelkan
# setelah FeatureBuilder selesai. Ini menjaga fitur tim tetap anti-leakage.
available_odds = [
    name for name in ALL_ODDS_FEATURES if name in data.columns
]

if available_odds:
    merge_columns = [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "Season",
    ] + available_odds
    features_df = features_df.merge(
        data[merge_columns],
        on=["Date", "HomeTeam", "AwayTeam"],
        how="left",
    )
else:
    print("\nPeringatan: kolom odds tidak ditemukan di dataset bersih.")

for name in ALL_ODDS_FEATURES:
    if name not in features_df.columns:
        features_df[name] = np.nan

if "Season" not in features_df.columns:
    features_df["Season"] = np.nan

features_df["Date"] = pd.to_datetime(features_df["Date"])
features_df.to_csv(OUTPUT_FILE, index=False)

print("\nFeature engineering berhasil!")
print("Total data:", len(features_df))
print("Total fitur numerik:", len(FEATURE_COLUMNS) - 2)
print("Total fitur odds:", len(ALL_ODDS_FEATURES))
print("Total kolom output:", len(features_df.columns))
print("Lokasi file:", OUTPUT_FILE)

if "market_prob_home" in features_df.columns:
    coverage = int(features_df["market_prob_home"].notna().sum())
    print(f"Laga dengan odds: {coverage}/{len(features_df)}")

print("\nDaftar fitur:")
for name in FEATURE_COLUMNS:
    print(" -", name)
for name in ALL_ODDS_FEATURES:
    print(" -", name)
