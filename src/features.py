"""Feature builder untuk prediksi hasil English Premier League.

Modul ini dipakai bersama oleh proses training (src/train_model.py) dan
aplikasi Flask (app.py). Tujuannya agar fitur yang dihitung saat pelatihan
identik dengan fitur saat prediksi, sehingga tidak terjadi training-serving
skew. Seluruh fitur dihitung dari pertandingan SEBELUM laga berlangsung untuk
mencegah kebocoran data (data leakage).
"""

from collections import defaultdict

import numpy as np
import pandas as pd

HOME_ADVANTAGE_ELO = 60.0
ELO_K = 20.0
DEFAULT_ELO = 1500.0
DEFAULT_REST_DAYS = 7.0

BASE_FEATURES = [
    "elo",
    "matches_played",
    "ppg",
    "rest_days",
    "form_pts_3",
    "form_pts_5",
    "form_pts_10",
    "gd_5",
    "gd_10",
    "gf_5",
    "ga_5",
    "win_rate_5",
    "shots_5",
    "sot_5",
    "conversion_5",
    "xg_5",
    "corners_5",
    "cards_5",
    "fouls_5",
    "sos_5",
    "home_pts_5",
    "away_pts_5",
]

CONTEXT_FEATURES = [
    "elo_diff",
    "h2h_matches",
    "h2h_home_win_rate",
    "h2h_draw_rate",
    "h2h_avg_gd",
]

CATEGORICAL_FEATURES = ["HomeTeam", "AwayTeam"]

NUMERIC_FEATURES = (
    [f"home_{name}" for name in BASE_FEATURES]
    + [f"away_{name}" for name in BASE_FEATURES]
    + CONTEXT_FEATURES
)

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Fitur tim tambahan untuk eksperimen Phase 2. Fitur lama tidak diubah agar
# model produksi tetap kompatibel; daftar ini dipakai oleh backtest dan dapat
# dipromosikan menjadi FEATURE_COLUMNS bila terbukti lebih baik.
EXTRA_TEAM_FEATURES = [
    "season_ppg",
    "season_gd_pg",
    "season_gf_pg",
    "season_ga_pg",
    "season_win_rate",
    "home_ppg",
    "away_ppg",
    "unbeaten_streak",
    "win_streak",
    "matches_last_14",
]

DIFF_SOURCE_FEATURES = [
    "ppg",
    "form_pts_5",
    "gd_5",
    "shots_5",
    "sot_5",
    "xg_5",
    "sos_5",
    "conversion_5",
    "matches_played",
    "rest_days",
    "season_ppg",
    "season_gd_pg",
    "season_win_rate",
]

DIFF_FEATURES = [f"{name}_diff" for name in DIFF_SOURCE_FEATURES] + [
    "venue_ppg_diff"
]

ENHANCED_NUMERIC_FEATURES = (
    NUMERIC_FEATURES
    + [f"home_{name}" for name in EXTRA_TEAM_FEATURES]
    + [f"away_{name}" for name in EXTRA_TEAM_FEATURES]
    + DIFF_FEATURES
)

ENHANCED_FEATURE_COLUMNS = CATEGORICAL_FEATURES + ENHANCED_NUMERIC_FEATURES

# Fitur pasar (bookmaker). Dipisahkan dari FEATURE_COLUMNS agar model tanpa
# odds tetap bisa dilatih dan dipakai saat odds tidak tersedia. Probabilitas
# pasar sudah dinormalisasi (overround dihilangkan) di preprocessing.
ODDS_FEATURES = [
    "market_prob_home",
    "market_prob_draw",
    "market_prob_away",
    "market_margin",
]

# Fitur pasar lanjutan: pergerakan opening -> closing, dispersi antar
# bookmaker, dan bentuk distribusi pasar. Semuanya informasi pra-laga.
ADVANCED_ODDS_FEATURES = [
    "open_prob_home",
    "open_prob_draw",
    "open_prob_away",
    "prob_move_home",
    "prob_move_draw",
    "prob_move_away",
    "open_margin",
    "margin_move",
    "market_entropy",
    "market_favorite_prob",
    "market_prob_spread",
    "favorite_changed",
    "market_volatility",
    "bm_disp_home",
    "bm_disp_draw",
    "bm_disp_away",
    "bm_disp_mean",
    "bookmaker_count",
    "pinnacle_gap_home",
    "pinnacle_gap_draw",
    "pinnacle_gap_away",
    "b365_gap_home",
    "b365_gap_draw",
    "b365_gap_away",
    "max_gap_home",
    "max_gap_draw",
    "max_gap_away",
    "open_favorite_prob",
]

ALL_ODDS_FEATURES = ODDS_FEATURES + ADVANCED_ODDS_FEATURES

# Kompatibilitas dengan model/eksperimen Phase 1.
ALL_FEATURES = FEATURE_COLUMNS + ODDS_FEATURES

# Fitur bentuk pasar yang bisa dihitung hanya dari tiga odds desimal.
MARKET_SHAPE_FEATURES = [
    "market_entropy",
    "market_favorite_prob",
    "market_prob_spread",
]

DEPLOYABLE_ODDS_FEATURES = ODDS_FEATURES + MARKET_SHAPE_FEATURES
DEPLOYABLE_FEATURES = ENHANCED_FEATURE_COLUMNS + DEPLOYABLE_ODDS_FEATURES

# Fitur pasar yang bisa dihitung dari odds opening dan closing saja. Ini
# adalah versi yang dipakai aplikasi: pengguna memasukkan enam angka odds,
# tanpa perlu data dispersi/gap antar bookmaker.
PHASE2_INPUT_ODDS_FEATURES = ODDS_FEATURES + MARKET_SHAPE_FEATURES + [
    "open_prob_home",
    "open_prob_draw",
    "open_prob_away",
    "open_margin",
    "prob_move_home",
    "prob_move_draw",
    "prob_move_away",
    "margin_move",
    "favorite_changed",
    "market_volatility",
    "open_favorite_prob",
]

PHASE2_INPUT_FEATURES = (
    ENHANCED_FEATURE_COLUMNS + PHASE2_INPUT_ODDS_FEATURES
)

# Kombinasi lengkap untuk eksperimen Phase 2.
ENHANCED_ALL_FEATURES = ENHANCED_FEATURE_COLUMNS + ALL_ODDS_FEATURES


def odds_to_market_features(home_odds, draw_odds, away_odds):
    """Ubah tiga odds desimal menjadi fitur pasar yang bisa dipakai model.

    Probabilitas dinormalisasi agar overround hilang. Entropy memakai log
    natural; nilainya sekitar 0 (sangat yakin) sampai log(3) ~ 1.099.
    """
    values = np.asarray(
        [home_odds, draw_odds, away_odds], dtype=float
    )

    if np.any(~np.isfinite(values)) or np.any(values <= 1.0):
        raise ValueError("Odds harus berupa angka > 1.0")

    inverse = 1.0 / values
    total = float(inverse.sum())
    probabilities = inverse / total
    safe = np.clip(probabilities, 1e-12, 1.0)

    return {
        "market_prob_home": float(probabilities[0]),
        "market_prob_draw": float(probabilities[1]),
        "market_prob_away": float(probabilities[2]),
        "market_margin": float(total - 1.0),
        "market_entropy": float(-np.sum(safe * np.log(safe))),
        "market_favorite_prob": float(probabilities.max()),
        "market_prob_spread": float(
            probabilities.max() - probabilities.min()
        ),
    }


def input_odds_features(
    open_home,
    open_draw,
    open_away,
    close_home,
    close_draw,
    close_away,
):
    """Bangun fitur pasar Phase 2 dari odds opening dan closing.

    Hanya memakai enam angka odds desimal, sehingga bisa dipakai langsung di
    aplikasi. Fitur dispersi/gap bookmaker tidak dihitung karena membutuhkan
    data banyak bookmaker; model Phase 2 untuk aplikasi memang dilatih tanpa
    fitur tersebut.
    """
    opening = odds_to_market_features(open_home, open_draw, open_away)
    closing = odds_to_market_features(close_home, close_draw, close_away)

    open_probs = np.array(
        [
            opening["market_prob_home"],
            opening["market_prob_draw"],
            opening["market_prob_away"],
        ]
    )
    close_probs = np.array(
        [
            closing["market_prob_home"],
            closing["market_prob_draw"],
            closing["market_prob_away"],
        ]
    )
    movement = close_probs - open_probs

    return {
        "market_prob_home": closing["market_prob_home"],
        "market_prob_draw": closing["market_prob_draw"],
        "market_prob_away": closing["market_prob_away"],
        "market_margin": closing["market_margin"],
        "market_entropy": closing["market_entropy"],
        "market_favorite_prob": closing["market_favorite_prob"],
        "market_prob_spread": closing["market_prob_spread"],
        "open_prob_home": opening["market_prob_home"],
        "open_prob_draw": opening["market_prob_draw"],
        "open_prob_away": opening["market_prob_away"],
        "open_margin": opening["market_margin"],
        "prob_move_home": float(movement[0]),
        "prob_move_draw": float(movement[1]),
        "prob_move_away": float(movement[2]),
        "margin_move": float(
            closing["market_margin"] - opening["market_margin"]
        ),
        "favorite_changed": float(
            int(np.argmax(open_probs)) != int(np.argmax(close_probs))
        ),
        "market_volatility": float(np.mean(np.abs(movement))),
        "open_favorite_prob": float(open_probs.max()),
    }


def season_start_year(date):
    """Tahun awal musim EPL: Juli-Juni."""
    return date.year if date.month >= 7 else date.year - 1


def _mean(values):
    return float(np.mean(values)) if values else 0.0


def _match_stats(row, side):
    if side == "home":
        shots = float(row["HS"])
        sot = float(row["HST"])
        return {
            "shots": shots,
            "sot": sot,
            "corners": float(row["HC"]),
            "cards": float(row["HY"]) + float(row["HR"]),
            "yellow": float(row["HY"]),
            "red": float(row["HR"]),
            "fouls": float(row["HF"]),
            "xg": sot * 0.3 + (shots - sot) * 0.05,
        }

    shots = float(row["AS"])
    sot = float(row["AST"])
    return {
        "shots": shots,
        "sot": sot,
        "corners": float(row["AC"]),
        "cards": float(row["AY"]) + float(row["AR"]),
        "yellow": float(row["AY"]),
        "red": float(row["AR"]),
        "fouls": float(row["AF"]),
        "xg": sot * 0.3 + (shots - sot) * 0.05,
    }


class FeatureBuilder:
    """Membangun fitur historis tim secara kronologis.

    Pemakaian:
        builder = FeatureBuilder()
        training_frame = builder.build_training_frame(data)
        prediction_frame = builder.predict_features(home, away, as_of_date)

    `build_training_frame` mengembalikan satu baris fitur per pertandingan.
    `predict_features` mengembalikan satu baris fitur untuk laga hipotetis
    berdasarkan state terakhir setelah seluruh data diproses.
    """

    def __init__(self):
        self.elo = defaultdict(lambda: DEFAULT_ELO)
        self.history = defaultdict(list)
        self.h2h = defaultdict(list)
        self.total_points = defaultdict(float)
        self.total_matches = defaultdict(int)
        self.total_gf = defaultdict(float)
        self.total_ga = defaultdict(float)
        self.total_wins = defaultdict(int)
        self.home_points = defaultdict(float)
        self.home_matches = defaultdict(int)
        self.away_points = defaultdict(float)
        self.away_matches = defaultdict(int)

        # Statistik per musim, key = (tim, tahun_awal_musim).
        self.season_points = defaultdict(float)
        self.season_matches = defaultdict(int)
        self.season_gf = defaultdict(float)
        self.season_ga = defaultdict(float)
        self.season_wins = defaultdict(int)

    def _snapshot(self, team, as_of_date):
        matches = self.history.get(team, [])

        if not matches:
            snapshot = {name: 0.0 for name in BASE_FEATURES}
            snapshot["elo"] = float(self.elo[team])
            snapshot["rest_days"] = DEFAULT_REST_DAYS
            for name in EXTRA_TEAM_FEATURES:
                snapshot[name] = 0.0
            return snapshot

        def last(n):
            return matches[-n:]

        window_5 = last(5)
        window_10 = last(10)

        def points(seq):
            return [match["points"] for match in seq]

        def goal_diff(seq):
            return [match["gf"] - match["ga"] for match in seq]

        total_shots = sum(match["shots"] for match in window_5)
        total_goals = sum(match["gf"] for match in window_5)

        home_matches = [match for match in matches if match["is_home"]][-5:]
        away_matches = [match for match in matches if not match["is_home"]][-5:]

        rest_days = (as_of_date - matches[-1]["date"]).days
        rest_days = float(max(rest_days, 0))

        total_matches = self.total_matches[team]
        total_points = self.total_points[team]
        total_gf = self.total_gf[team]
        total_ga = self.total_ga[team]
        total_wins = self.total_wins[team]

        season_key = (team, season_start_year(as_of_date))
        season_matches = self.season_matches[season_key]
        season_points = self.season_points[season_key]
        season_gf = self.season_gf[season_key]
        season_ga = self.season_ga[season_key]
        season_wins = self.season_wins[season_key]

        def current_streak(predicate):
            count = 0

            for match in reversed(matches):
                if predicate(match):
                    count += 1
                else:
                    break

            return float(count)

        matches_last_14 = float(
            sum(
                1
                for match in matches
                if 0 <= (as_of_date - match["date"]).days <= 14
            )
        )

        return {
            "elo": float(self.elo[team]),
            "matches_played": float(len(matches)),
            "ppg": total_points / total_matches if total_matches else 0.0,
            "rest_days": rest_days,
            "form_pts_3": _mean(points(last(3))),
            "form_pts_5": _mean(points(window_5)),
            "form_pts_10": _mean(points(window_10)),
            "gd_5": _mean(goal_diff(window_5)),
            "gd_10": _mean(goal_diff(window_10)),
            "gf_5": _mean([match["gf"] for match in window_5]),
            "ga_5": _mean([match["ga"] for match in window_5]),
            "win_rate_5": _mean(
                [1.0 if match["points"] == 3 else 0.0 for match in window_5]
            ),
            "shots_5": _mean([match["shots"] for match in window_5]),
            "sot_5": _mean([match["sot"] for match in window_5]),
            "conversion_5": (total_goals / total_shots) if total_shots > 0 else 0.0,
            "xg_5": _mean([match["xg"] for match in window_5]),
            "corners_5": _mean([match["corners"] for match in window_5]),
            "cards_5": _mean([match["cards"] for match in window_5]),
            "fouls_5": _mean([match["fouls"] for match in window_5]),
            "sos_5": _mean([match["opponent_elo"] for match in window_5]),
            "home_pts_5": _mean(points(home_matches)),
            "away_pts_5": _mean(points(away_matches)),
            "season_ppg": (
                season_points / season_matches if season_matches else 0.0
            ),
            "season_gd_pg": (
                (season_gf - season_ga) / season_matches
                if season_matches
                else 0.0
            ),
            "season_gf_pg": (
                season_gf / season_matches if season_matches else 0.0
            ),
            "season_ga_pg": (
                season_ga / season_matches if season_matches else 0.0
            ),
            "season_win_rate": (
                season_wins / season_matches if season_matches else 0.0
            ),
            "home_ppg": (
                self.home_points[team] / self.home_matches[team]
                if self.home_matches[team]
                else 0.0
            ),
            "away_ppg": (
                self.away_points[team] / self.away_matches[team]
                if self.away_matches[team]
                else 0.0
            ),
            "unbeaten_streak": current_streak(lambda match: match["points"] > 0),
            "win_streak": current_streak(lambda match: match["points"] == 3),
            "matches_last_14": matches_last_14,
        }

    def _h2h_features(self, home, away):
        pair = frozenset((home, away))
        meetings = self.h2h.get(pair, [])

        if not meetings:
            return {
                "h2h_matches": 0.0,
                "h2h_home_win_rate": 0.0,
                "h2h_draw_rate": 0.0,
                "h2h_avg_gd": 0.0,
            }

        recent = meetings[-5:]
        wins = 0
        draws = 0
        goal_diffs = []

        for meeting in recent:
            if meeting["home"] == home:
                goals_for, goals_against = meeting["hg"], meeting["ag"]
            else:
                goals_for, goals_against = meeting["ag"], meeting["hg"]

            goal_diffs.append(goals_for - goals_against)

            if goals_for > goals_against:
                wins += 1
            elif goals_for == goals_against:
                draws += 1

        total = len(recent)

        return {
            "h2h_matches": float(total),
            "h2h_home_win_rate": wins / total,
            "h2h_draw_rate": draws / total,
            "h2h_avg_gd": _mean(goal_diffs),
        }

    def features_for_match(self, date, home, away):
        home_snapshot = self._snapshot(home, date)
        away_snapshot = self._snapshot(away, date)

        row = {"Date": date, "HomeTeam": home, "AwayTeam": away}

        for name, value in home_snapshot.items():
            row[f"home_{name}"] = value

        for name, value in away_snapshot.items():
            row[f"away_{name}"] = value

        row.update(self._h2h_features(home, away))
        row["elo_diff"] = home_snapshot["elo"] - away_snapshot["elo"]

        for name in DIFF_SOURCE_FEATURES:
            row[f"{name}_diff"] = home_snapshot[name] - away_snapshot[name]

        row["venue_ppg_diff"] = (
            home_snapshot["home_ppg"] - away_snapshot["away_ppg"]
        )

        return row

    def update(self, date, home, away, home_goals, away_goals, home_stats, away_stats):
        home_elo = self.elo[home]
        away_elo = self.elo[away]

        expected_home = 1.0 / (
            1.0 + 10 ** ((away_elo - home_elo - HOME_ADVANTAGE_ELO) / 400.0)
        )

        if home_goals > away_goals:
            actual_home, home_points, away_points = 1.0, 3, 0
        elif home_goals < away_goals:
            actual_home, home_points, away_points = 0.0, 0, 3
        else:
            actual_home, home_points, away_points = 0.5, 1, 1

        goal_diff = abs(home_goals - away_goals)

        if goal_diff == 2:
            multiplier = 1.5
        elif goal_diff >= 3:
            multiplier = (11.0 + goal_diff) / 8.0
        else:
            multiplier = 1.0

        delta = ELO_K * multiplier * (actual_home - expected_home)

        self.elo[home] = home_elo + delta
        self.elo[away] = away_elo - delta

        self.history[home].append({
            "date": date,
            "points": home_points,
            "gf": home_goals,
            "ga": away_goals,
            "is_home": True,
            "opponent": away,
            "opponent_elo": away_elo,
            "shots": home_stats["shots"],
            "sot": home_stats["sot"],
            "corners": home_stats["corners"],
            "cards": home_stats["cards"],
            "yellow": home_stats["yellow"],
            "red": home_stats["red"],
            "fouls": home_stats["fouls"],
            "xg": home_stats["xg"],
        })

        self.history[away].append({
            "date": date,
            "points": away_points,
            "gf": away_goals,
            "ga": home_goals,
            "is_home": False,
            "opponent": home,
            "opponent_elo": home_elo,
            "shots": away_stats["shots"],
            "sot": away_stats["sot"],
            "corners": away_stats["corners"],
            "cards": away_stats["cards"],
            "yellow": away_stats["yellow"],
            "red": away_stats["red"],
            "fouls": away_stats["fouls"],
            "xg": away_stats["xg"],
        })

        self.total_points[home] += home_points
        self.total_points[away] += away_points
        self.total_matches[home] += 1
        self.total_matches[away] += 1

        start_year = season_start_year(date)
        home_season_key = (home, start_year)
        away_season_key = (away, start_year)

        self.season_points[home_season_key] += home_points
        self.season_points[away_season_key] += away_points
        self.season_matches[home_season_key] += 1
        self.season_matches[away_season_key] += 1
        self.season_gf[home_season_key] += home_goals
        self.season_ga[home_season_key] += away_goals
        self.season_gf[away_season_key] += away_goals
        self.season_ga[away_season_key] += home_goals

        if home_goals > away_goals:
            self.season_wins[home_season_key] += 1
        elif home_goals < away_goals:
            self.season_wins[away_season_key] += 1

        self.total_gf[home] += home_goals
        self.total_ga[home] += away_goals
        self.total_gf[away] += away_goals
        self.total_ga[away] += home_goals

        if home_goals > away_goals:
            self.total_wins[home] += 1
        elif home_goals < away_goals:
            self.total_wins[away] += 1

        self.home_points[home] += home_points
        self.home_matches[home] += 1
        self.away_points[away] += away_points
        self.away_matches[away] += 1

        self.h2h[frozenset((home, away))].append({
            "date": date,
            "home": home,
            "away": away,
            "hg": home_goals,
            "ag": away_goals,
        })

    def process_row(self, row):
        self.update(
            row["Date"],
            row["HomeTeam"],
            row["AwayTeam"],
            int(row["FTHG"]),
            int(row["FTAG"]),
            _match_stats(row, "home"),
            _match_stats(row, "away"),
        )

    def build_training_frame(self, data):
        rows = []

        for _, row in data.iterrows():
            features = self.features_for_match(
                row["Date"], row["HomeTeam"], row["AwayTeam"]
            )
            features["FTR"] = row["FTR"]
            rows.append(features)
            self.process_row(row)

        return pd.DataFrame(rows)

    def fit(self, data):
        for _, row in data.iterrows():
            self.process_row(row)
        return self

    def predict_features(
        self,
        home,
        away,
        as_of_date,
        odds=None,
        feature_columns=None,
    ):
        """Fitur untuk laga hipotetis.

        `odds` opsional berisi fitur pasar (market_prob_*, market_margin,
        market_entropy, dan seterusnya). Jika tidak diberikan, kolom odds
        diisi NaN dan model akan memakai imputer median.

        `feature_columns` opsional menentukan susunan kolom output. Default
        `ALL_FEATURES` menjaga kompatibilitas model produksi lama; model Phase
        2 dapat meminta `DEPLOYABLE_FEATURES` atau daftar lain.
        """
        columns = (
            list(feature_columns)
            if feature_columns is not None
            else list(ALL_FEATURES)
        )
        features = self.features_for_match(as_of_date, home, away)
        features.pop("Date", None)

        if odds:
            for name, value in odds.items():
                features[name] = value

        for name in columns:
            features.setdefault(name, np.nan)

        return pd.DataFrame([features], columns=columns)
