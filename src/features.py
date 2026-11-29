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

    def _snapshot(self, team, as_of_date):
        matches = self.history.get(team, [])

        if not matches:
            snapshot = {name: 0.0 for name in BASE_FEATURES}
            snapshot["elo"] = float(self.elo[team])
            snapshot["rest_days"] = DEFAULT_REST_DAYS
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

        return {
            "elo": float(self.elo[team]),
            "matches_played": float(len(matches)),
            "ppg": self.total_points[team] / self.total_matches[team],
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

    def predict_features(self, home, away, as_of_date):
        features = self.features_for_match(as_of_date, home, away)
        features.pop("Date", None)
        return pd.DataFrame([features], columns=FEATURE_COLUMNS)
