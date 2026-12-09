
import pandas as pd
import os
import glob

DATA_PATH = "dataset/raw"
files = glob.glob(os.path.join(DATA_PATH, "*.csv"))

print("=" * 60)
print("       FOOT PREDICT AI - DATASET INSPECTION")
print("=" * 60)

if not files:
    print("Belum ada file CSV di folder dataset/raw!")
else:
    print(f"\nTotal file ditemukan: {len(files)}")

    for file in files:
        print("\n" + "=" * 60)
        print("NAMA FILE:", os.path.basename(file))

        try:
            df = pd.read_csv(file)

            print("Jumlah baris:", len(df))
            print("Jumlah kolom:", len(df.columns))
            print("\nDaftar kolom:")
            print(df.columns.tolist())

            print("\nContoh 5 data pertama:")
            print(df.head())

            print("\nJumlah data kosong:")
            print(df.isnull().sum())

        except Exception as e:
            print("Gagal membaca file:", e)

print("\nPemeriksaan selesai!")
