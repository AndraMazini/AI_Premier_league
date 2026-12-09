"""Mengunduh data odds 1X2 English Premier League.

Sumber utama adalah football-data.co.uk. Karena situs tersebut kadang
membatasi akses otomatis, script ini punya fallback ke mirror GitHub yang
menyimpan file CSV yang sama (E0). Semua kredit data tetap milik
football-data.co.uk.

Output:
    dataset/raw/odds/E0_2021-22.csv
    dataset/raw/odds/E0_2022-23.csv
    ...
"""

import argparse
import sys
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
ODDS_DIR = BASE_DIR / "dataset" / "raw" / "odds"

SEASONS = {
    "2021-22": "2122",
    "2022-23": "2223",
    "2023-24": "2324",
    "2024-25": "2425",
    "2025-26": "2526",
}

OFFICIAL_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
MIRROR_URL = (
    "https://raw.githubusercontent.com/Airmiz/premier-league-forecast/"
    "refs/heads/main/data/football-data/E0_{season}.csv"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}


def season_label(season):
    return season.replace("-", "/")


def candidate_urls(season, code):
    return [
        ("football-data.co.uk", OFFICIAL_URL.format(code=code)),
        ("GitHub mirror", MIRROR_URL.format(season=season)),
    ]


def looks_like_csv(content):
    text = content.decode("utf-8-sig", errors="ignore")
    first_line = text.splitlines()[0] if text.splitlines() else ""
    return "HomeTeam" in first_line and "FTHG" in first_line


def download_one(season, code, force=False):
    output = ODDS_DIR / f"E0_{season}.csv"

    if output.exists() and not force:
        print(f"[skip] {output.name} sudah ada")
        return output

    last_error = None

    for source_name, url in candidate_urls(season, code):
        try:
            print(f"[get ] {season_label(season)} dari {source_name} ...")
            response = requests.get(url, headers=HEADERS, timeout=60)
            response.raise_for_status()

            if not looks_like_csv(response.content):
                raise ValueError("respons bukan CSV E0 yang valid")

            output.write_bytes(response.content)
            print(f"[ok  ] {output.name} ({len(response.content):,} bytes)")
            return output

        except Exception as error:  # noqa: BLE001 - fallback ke sumber berikutnya
            last_error = error
            print(f"[warn] gagal: {error}")

    raise RuntimeError(
        f"Tidak bisa mengunduh odds {season_label(season)}: {last_error}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unduh odds 1X2 EPL dari football-data.co.uk."
    )
    parser.add_argument(
        "--season",
        default=None,
        help="Satu musim saja, contoh 2024-25 (default: semua musim).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Unduh ulang walaupun file sudah ada.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ODDS_DIR.mkdir(parents=True, exist_ok=True)

    selected = SEASONS

    if args.season:
        if args.season not in SEASONS:
            raise SystemExit(
                f"Musim tidak dikenal: {args.season}. "
                f"Pilihan: {', '.join(SEASONS)}"
            )
        selected = {args.season: SEASONS[args.season]}

    print("=" * 60)
    print("       FOOT PREDICT AI - FETCH ODDS")
    print("=" * 60)

    for season, code in selected.items():
        download_one(season, code, force=args.force)

    print("\nSelesai. File odds tersimpan di:")
    print(ODDS_DIR)


if __name__ == "__main__":
    sys.exit(main())
