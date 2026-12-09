"""CLI untuk menjalankan simulator musim tanpa membuka web app.

Contoh:
    python src/simulate_season.py
    python src/simulate_season.py --season 2025/26 --cutoff 2026-01-03 --sims 5000
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.simulator import run_simulation

DATA_FILE = BASE_DIR / "dataset" / "processed" / "epl_combined_clean.csv"
MODEL_FILE = BASE_DIR / "models" / "best_model.pkl"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Monte Carlo simulator untuk sisa musim EPL."
    )
    parser.add_argument("--season", default=None, help="Musim, contoh 2025/26")
    parser.add_argument(
        "--cutoff", default=None, help="Tanggal cutoff, contoh 2026-01-03"
    )
    parser.add_argument(
        "--sims", type=int, default=10000, help="Jumlah simulasi Monte Carlo"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--json", dest="json_path", default=None, help="Simpan hasil ke file JSON"
    )
    return parser.parse_args()


def default_cutoff(season_frame):
    ordered = season_frame.sort_values("Date")
    return ordered.iloc[len(ordered) // 2]["Date"].date().isoformat()


def format_season(season):
    if season.startswith("season-") and len(season.split("-")[-1]) == 4:
        code = season.split("-")[-1]
        return f"20{code[:2]}/{code[2:]}"
    return season


def main():
    args = parse_args()

    data = pd.read_csv(DATA_FILE)
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(
        subset=["Date", "HomeTeam", "AwayTeam", "FTR", "FTHG", "FTAG"]
    )
    data = data.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(
        drop=True
    )

    model = joblib.load(MODEL_FILE)

    seasons = sorted(data["Season"].unique())

    if args.season:
        if args.season in seasons:
            season = args.season
        else:
            matched = [item for item in seasons if format_season(item) == args.season]
            season = matched[0] if matched else args.season
    else:
        season = seasons[-1]

    season_frame = data[data["Season"] == season]

    if season_frame.empty:
        raise SystemExit(f"Musim {season} tidak ditemukan.")

    cutoff = args.cutoff or default_cutoff(season_frame)

    result = run_simulation(
        data, model, season, cutoff, n_sims=args.sims, seed=args.seed
    )

    validation = result["validation"]

    print("=" * 78)
    print(
        f"SIMULASI MUSIM {format_season(season)} | "
        f"CUTOFF {result['cutoff_date']}"
    )
    print(
        f"{result['simulations']:,} simulasi | "
        f"{result['remaining_matches']} laga tersisa"
    )
    print("=" * 78)
    print(
        f"Juara proyeksi : {validation['projected_champion']} "
        f"(aktual: {validation['actual_champion']}, "
        f"tepat: {'ya' if validation['champion_hit'] else 'tidak'})"
    )
    print(f"Korelasi rank  : {validation['rank_correlation']}")
    print(f"MAE poin       : {validation['points_mae']}")
    print(f"Top-4 overlap  : {validation['top4_overlap']}/4")
    print("-" * 78)
    print(
        f"{'#':>3} {'Tim':<16} {'Juara':>7} {'Top4':>7} "
        f"{'Degradasi':>10} {'Eksp.Poin':>10} {'Eksp.Pos':>9} {'Aktual':>10}"
    )
    print("-" * 78)

    for position, row in enumerate(result["teams"], start=1):
        print(
            f"{position:>3} {row['team']:<16} "
            f"{row['title_prob']:>6.2f}% "
            f"{row['top4_prob']:>6.2f}% "
            f"{row['relegation_prob']:>9.2f}% "
            f"{row['expected_points']:>10.1f} "
            f"{row['expected_position']:>9.1f} "
            f"{'#' + str(row['actual_position']) + ' (' + str(row['actual_points']) + ')':>10}"
        )

    print("=" * 78)
    print(
        "Asumsi: kekuatan tim dibekukan pada tanggal cutoff dan skor "
        "disampling dari distribusi empiris per hasil."
    )

    if args.json_path:
        output = Path(args.json_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Hasil disimpan ke: {output}")


if __name__ == "__main__":
    main()
