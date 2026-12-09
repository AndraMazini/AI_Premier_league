import numpy as np
import pandas as pd
from pathlib import Path

try:
    from src.features import ADVANCED_ODDS_FEATURES
except ModuleNotFoundError:
    from features import ADVANCED_ODDS_FEATURES

# ==========================================
# 1. KONFIGURASI FOLDER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "raw"
ODDS_DIR = DATA_DIR / "odds"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "season-2122.csv",
    "season-2223.csv",
    "season-2324.csv",
    "season-2425.csv",
    "season-2526.csv",
]

SEASON_ODDS_FILES = {
    "season-2122.csv": "E0_2021-22.csv",
    "season-2223.csv": "E0_2022-23.csv",
    "season-2324.csv": "E0_2023-24.csv",
    "season-2425.csv": "E0_2024-25.csv",
    "season-2526.csv": "E0_2025-26.csv",
}

# Urutan prioritas sumber odds. Closing odds diutamakan karena paling
# informatif dan masih tersedia sebelum kickoff (tidak melanggar leakage).
ODDS_SOURCE_COLUMNS = [
    ("AvgCH", "AvgCD", "AvgCA"),
    ("PSCH", "PSCD", "PSCA"),
    ("B365CH", "B365CD", "B365CA"),
    ("MaxCH", "MaxCD", "MaxCA"),
    ("AvgH", "AvgD", "AvgA"),
    ("PSH", "PSD", "PSA"),
    ("B365H", "B365D", "B365A"),
    ("MaxH", "MaxD", "MaxA"),
]

OPENING_ODDS_SOURCE_COLUMNS = [
    ("AvgH", "AvgD", "AvgA"),
    ("PSH", "PSD", "PSA"),
    ("B365H", "B365D", "B365A"),
    ("MaxH", "MaxD", "MaxA"),
]

CLOSING_ODDS_SOURCE_COLUMNS = [
    ("AvgCH", "AvgCD", "AvgCA"),
    ("PSCH", "PSCD", "PSCA"),
    ("B365CH", "B365CD", "B365CA"),
    ("MaxCH", "MaxCD", "MaxCA"),
]

BOOKMAKER_PREFIXES = ["B365", "PS", "BW", "IW", "WH", "VC"]

ODDS_COLUMNS = [
    "odds_home",
    "odds_draw",
    "odds_away",
    "market_prob_home",
    "market_prob_draw",
    "market_prob_away",
    "market_margin",
    "odds_source",
] + ADVANCED_ODDS_FEATURES

print("=" * 55)
print("       FOOT PREDICT AI - DATA PREPROCESSING")
print("=" * 55)


def parse_raw_dates(series):
    """Tanggal file mentah proyek dalam format ISO (YYYY-MM-DD)."""
    return pd.to_datetime(series, errors="coerce", dayfirst=False)


def parse_odds_dates(series):
    """Tanggal file football-data.co.uk dalam format DD/MM/YYYY."""
    return pd.to_datetime(series, errors="coerce", dayfirst=True)


def implied_probabilities(frame, home_col, draw_col, away_col):
    """Probabilitas implied ternormalisasi dari satu set odds 1X2."""
    values = frame[[home_col, draw_col, away_col]].apply(
        pd.to_numeric, errors="coerce"
    )
    home = values[home_col]
    draw = values[draw_col]
    away = values[away_col]

    valid = (home > 1.0) & (draw > 1.0) & (away > 1.0)
    inverse_home = (1.0 / home).where(valid)
    inverse_draw = (1.0 / draw).where(valid)
    inverse_away = (1.0 / away).where(valid)
    total = inverse_home + inverse_draw + inverse_away

    return pd.DataFrame(
        {
            "prob_home": (inverse_home / total).where(valid),
            "prob_draw": (inverse_draw / total).where(valid),
            "prob_away": (inverse_away / total).where(valid),
            "margin": (total - 1.0).where(valid),
        },
        index=frame.index,
    )


def consensus_probabilities(frame, source_columns):
    """Gabungkan beberapa sumber odds dengan fallback berurutan."""
    result = pd.DataFrame(
        np.nan,
        index=frame.index,
        columns=["prob_home", "prob_draw", "prob_away", "margin"],
        dtype="float64",
    )

    for home_col, draw_col, away_col in source_columns:
        if not all(
            column in frame.columns
            for column in (home_col, draw_col, away_col)
        ):
            continue

        probs = implied_probabilities(frame, home_col, draw_col, away_col)
        complete = (
            result["prob_home"].isna()
            & probs["prob_home"].notna()
            & probs["prob_draw"].notna()
            & probs["prob_away"].notna()
        )

        if complete.any():
            result.loc[
                complete,
                ["prob_home", "prob_draw", "prob_away", "margin"],
            ] = probs.loc[
                complete,
                ["prob_home", "prob_draw", "prob_away", "margin"],
            ].to_numpy()

    return result


def safe_implied_probabilities(frame, prefix, suffix):
    home_col = f"{prefix}{suffix}H"
    draw_col = f"{prefix}{suffix}D"
    away_col = f"{prefix}{suffix}A"

    if not all(
        column in frame.columns
        for column in (home_col, draw_col, away_col)
    ):
        return None

    return implied_probabilities(frame, home_col, draw_col, away_col)


def build_odds_frame(odds):
    """Ambil satu set odds 1X2 per laga dan hitung probabilitas pasar.

    Sumber dipilih berurutan: rata-rata closing, Pinnacle closing, Bet365
    closing, max closing, lalu padanan pre-match. Satu baris memakai satu
    sumber yang lengkap (home/draw/away) agar tidak mencampur bookmaker.
    """
    frame = odds.copy()
    frame["Date"] = parse_odds_dates(frame["Date"])

    for column in ["HomeTeam", "AwayTeam"]:
        frame[column] = frame[column].astype("string").str.strip()

    frame = frame.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    frame = frame.drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam"], keep="first"
    )

    home = pd.Series(np.nan, index=frame.index, dtype="float64")
    draw = pd.Series(np.nan, index=frame.index, dtype="float64")
    away = pd.Series(np.nan, index=frame.index, dtype="float64")
    source = pd.Series(pd.NA, index=frame.index, dtype="string")

    for home_col, draw_col, away_col in ODDS_SOURCE_COLUMNS:
        if not all(
            column in frame.columns
            for column in (home_col, draw_col, away_col)
        ):
            continue

        values = frame[[home_col, draw_col, away_col]].apply(
            pd.to_numeric, errors="coerce"
        )
        complete = (
            home.isna()
            & values[home_col].notna()
            & values[draw_col].notna()
            & values[away_col].notna()
        )

        if not complete.any():
            continue

        home.loc[complete] = values.loc[complete, home_col]
        draw.loc[complete] = values.loc[complete, draw_col]
        away.loc[complete] = values.loc[complete, away_col]
        source.loc[complete] = home_col[:-1]

    result = frame[["Date", "HomeTeam", "AwayTeam"]].copy()
    result["odds_home"] = home
    result["odds_draw"] = draw
    result["odds_away"] = away

    valid = (home > 1.0) & (draw > 1.0) & (away > 1.0)
    inverse_home = (1.0 / home).where(valid)
    inverse_draw = (1.0 / draw).where(valid)
    inverse_away = (1.0 / away).where(valid)
    total = inverse_home + inverse_draw + inverse_away

    result["market_prob_home"] = (inverse_home / total).where(valid)
    result["market_prob_draw"] = (inverse_draw / total).where(valid)
    result["market_prob_away"] = (inverse_away / total).where(valid)
    result["market_margin"] = (total - 1.0).where(valid)
    result["odds_source"] = source.where(valid)

    # ------------------------------------------------------------------
    # Fitur pasar lanjutan (Phase 2)
    # ------------------------------------------------------------------
    opening = consensus_probabilities(frame, OPENING_ODDS_SOURCE_COLUMNS)
    closing = consensus_probabilities(frame, CLOSING_ODDS_SOURCE_COLUMNS)

    open_matrix = opening[["prob_home", "prob_draw", "prob_away"]]
    close_matrix = closing[["prob_home", "prob_draw", "prob_away"]]
    open_valid = open_matrix.notna().all(axis=1)
    close_valid = close_matrix.notna().all(axis=1)

    result["open_prob_home"] = opening["prob_home"]
    result["open_prob_draw"] = opening["prob_draw"]
    result["open_prob_away"] = opening["prob_away"]
    result["open_margin"] = opening["margin"]

    result["prob_move_home"] = close_matrix["prob_home"] - open_matrix["prob_home"]
    result["prob_move_draw"] = close_matrix["prob_draw"] - open_matrix["prob_draw"]
    result["prob_move_away"] = close_matrix["prob_away"] - open_matrix["prob_away"]
    result["margin_move"] = closing["margin"] - opening["margin"]

    safe_close = close_matrix.clip(lower=1e-12)
    result["market_entropy"] = (
        -(safe_close * np.log(safe_close)).sum(axis=1)
    ).where(close_valid)
    result["market_favorite_prob"] = close_matrix.max(axis=1).where(close_valid)
    result["market_prob_spread"] = (
        close_matrix.max(axis=1) - close_matrix.min(axis=1)
    ).where(close_valid)
    result["open_favorite_prob"] = open_matrix.max(axis=1).where(open_valid)

    open_favorite = open_matrix.idxmax(axis=1)
    close_favorite = close_matrix.idxmax(axis=1)
    favorite_changed = (open_favorite != close_favorite).astype(float)
    favorite_changed[~(open_valid & close_valid)] = np.nan
    result["favorite_changed"] = favorite_changed

    move_matrix = result[
        ["prob_move_home", "prob_move_draw", "prob_move_away"]
    ]
    result["market_volatility"] = move_matrix.abs().mean(axis=1).where(
        move_matrix.notna().all(axis=1)
    )

    bookmaker_home = {}
    bookmaker_draw = {}
    bookmaker_away = {}

    for prefix in BOOKMAKER_PREFIXES:
        probs = safe_implied_probabilities(frame, prefix, "C")

        if probs is None:
            continue

        bookmaker_home[prefix] = probs["prob_home"]
        bookmaker_draw[prefix] = probs["prob_draw"]
        bookmaker_away[prefix] = probs["prob_away"]

    if bookmaker_home:
        home_frame = pd.DataFrame(bookmaker_home)
        draw_frame = pd.DataFrame(bookmaker_draw)
        away_frame = pd.DataFrame(bookmaker_away)

        result["bm_disp_home"] = home_frame.std(axis=1, skipna=True)
        result["bm_disp_draw"] = draw_frame.std(axis=1, skipna=True)
        result["bm_disp_away"] = away_frame.std(axis=1, skipna=True)
        result["bm_disp_mean"] = result[
            ["bm_disp_home", "bm_disp_draw", "bm_disp_away"]
        ].mean(axis=1, skipna=True)
        result["bookmaker_count"] = (
            home_frame.notna().sum(axis=1).astype(float)
        )
    else:
        for column in [
            "bm_disp_home",
            "bm_disp_draw",
            "bm_disp_away",
            "bm_disp_mean",
            "bookmaker_count",
        ]:
            result[column] = np.nan

    for prefix, label in [
        ("PS", "pinnacle"),
        ("B365", "b365"),
        ("Max", "max"),
    ]:
        probs = safe_implied_probabilities(frame, prefix, "C")

        if probs is None:
            continue

        result[f"{label}_gap_home"] = (
            probs["prob_home"] - closing["prob_home"]
        )
        result[f"{label}_gap_draw"] = (
            probs["prob_draw"] - closing["prob_draw"]
        )
        result[f"{label}_gap_away"] = (
            probs["prob_away"] - closing["prob_away"]
        )

    return result


# ==========================================
# 2. MEMBACA DATASET + ODDS
# ==========================================

datasets = []

for file in FILES:
    file_path = DATA_DIR / file

    if not file_path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {file_path}"
        )

    df = pd.read_csv(file_path)
    df["Season"] = file.replace(".csv", "")

    for column in ["HomeTeam", "AwayTeam", "Referee"]:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()

    # File mentah proyek memakai ISO; jangan pakai dayfirst=True di sini.
    df["Date"] = parse_raw_dates(df["Date"])

    odds_file = SEASON_ODDS_FILES.get(file)
    odds_path = ODDS_DIR / odds_file if odds_file else None

    if odds_path and odds_path.exists():
        odds = build_odds_frame(pd.read_csv(odds_path))
        df = df.merge(
            odds, on=["Date", "HomeTeam", "AwayTeam"], how="left"
        )
        matched = int(df["market_prob_home"].notna().sum())
        print(f"{file}: {len(df)} baris ({matched} dengan odds)")
    else:
        for column in ODDS_COLUMNS:
            df[column] = np.nan
        print(f"{file}: {len(df)} baris (file odds tidak ditemukan)")

    datasets.append(df)

# ==========================================
# 3. MENGGABUNGKAN DATASET
# ==========================================

data = pd.concat(datasets, ignore_index=True)

print("\nTotal data sebelum preprocessing:", len(data))

# ==========================================
# 4. MEMBERSIHKAN DATA
# ==========================================

data.columns = data.columns.str.strip()

for col in ["HomeTeam", "AwayTeam", "Referee"]:
    if col in data.columns:
        data[col] = data[col].astype("string").str.strip()

data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

data = data.dropna(
    subset=["Date", "HomeTeam", "AwayTeam", "FTR"]
)

data = data.drop_duplicates(
    subset=["Date", "HomeTeam", "AwayTeam"]
)

data = data[data["FTR"].isin(["H", "D", "A"])]

# Mengubah kolom skor menjadi numerik
score_columns = ["FTHG", "FTAG", "HTHG", "HTAG"]

for col in score_columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna(subset=score_columns)

# ==========================================
# 5. VALIDASI HASIL PERTANDINGAN
# ==========================================

def determine_result(row):
    if row["FTHG"] > row["FTAG"]:
        return "H"
    elif row["FTHG"] < row["FTAG"]:
        return "A"
    else:
        return "D"

data["ActualResult"] = data.apply(
    determine_result, axis=1
)

inconsistent = data[data["FTR"] != data["ActualResult"]]

print(
    "\nData dengan hasil tidak konsisten:",
    len(inconsistent)
)

# Menghapus data dengan label hasil yang tidak sesuai skor
data = data[data["FTR"] == data["ActualResult"]].copy()

data = data.drop(columns=["ActualResult"])

# ==========================================
# 6. MENGURUTKAN DATA
# ==========================================

data = data.sort_values(
    by=["Date", "HomeTeam", "AwayTeam"]
).reset_index(drop=True)

# ==========================================
# 7. MENAMPILKAN HASIL
# ==========================================

print("\n" + "=" * 55)
print("HASIL PREPROCESSING")
print("=" * 55)

print("Total data setelah preprocessing:", len(data))

print("\nDistribusi hasil pertandingan:")
print(data["FTR"].value_counts())

print("\nPersentase hasil pertandingan:")
print(
    (data["FTR"].value_counts(normalize=True) * 100).round(2)
)

print("\nCakupan odds pasar:")
if "market_prob_home" in data.columns:
    coverage = int(data["market_prob_home"].notna().sum())
    print(f"  {coverage}/{len(data)} laga punya odds lengkap")
    print("\n  Per musim:")
    per_season = (
        data.groupby("Season")["market_prob_home"]
        .apply(lambda series: int(series.notna().sum()))
    )
    print(per_season.to_string())
else:
    print("  Tidak ada kolom odds.")

print("\nJumlah missing values:")
print(data.isnull().sum().sum())

print("\nJumlah data duplikat:")
print(
    data.duplicated(
        subset=["Date", "HomeTeam", "AwayTeam"]
    ).sum()
)

# ==========================================
# 8. MENYIMPAN DATASET
# ==========================================

output_file = OUTPUT_DIR / "epl_combined_clean.csv"

data.to_csv(output_file, index=False)

print("\nDataset berhasil disimpan!")
print("Lokasi:", output_file)

print("\nLima data pertama:")
print(data.head())

print("\nPreprocessing selesai!")
print("=" * 55)
