import pandas as pd
from pathlib import Path

try:
    from src.features import FeatureBuilder, FEATURE_COLUMNS
except ModuleNotFoundError:
    from features import FeatureBuilder, FEATURE_COLUMNS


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

features_df["Date"] = pd.to_datetime(features_df["Date"])
features_df.to_csv(OUTPUT_FILE, index=False)

print("\nFeature engineering berhasil!")
print("Total data:", len(features_df))
print("Total fitur numerik:", len(FEATURE_COLUMNS) - 2)
print("Total kolom output:", len(features_df.columns))
print("Lokasi file:", OUTPUT_FILE)

print("\nDaftar fitur:")
for name in FEATURE_COLUMNS:
    print(" -", name)
