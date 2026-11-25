
import pandas as pd
from pathlib import Path

# ==========================================
# 1. KONFIGURASI FOLDER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "raw"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "season-2122.csv",
    "season-2223.csv",
    "season-2324.csv",
    "season-2425.csv",
    "season-2526.csv"
]

print("=" * 55)
print("       FOOT PREDICT AI - DATA PREPROCESSING")
print("=" * 55)

# ==========================================
# 2. MEMBACA DATASET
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

    datasets.append(df)

    print(f"{file}: {len(df)} baris berhasil dibaca")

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
    data[col] = data[col].astype("string").str.strip()

data["Date"] = pd.to_datetime(
    data["Date"], errors="coerce", dayfirst=True
)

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
