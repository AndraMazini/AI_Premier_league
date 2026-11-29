"""Simulator musim berbasis Monte Carlo.

Pendekatan yang dipakai adalah fixed-strength: state tim (Elo, form, dll.)
dibekukan pada tanggal cutoff, lalu sisa pertandingan disimulasikan ribuan
kali. Setiap fixture diprediksi sekali, kemudian hasil dan skor disampling
secara vektorisasi. Asumsi ini menjaga biaya komputasi tetap rendah dan
ditulis eksplisit sebagai keterbatasan metodologis.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from src.features import FEATURE_COLUMNS, FeatureBuilder
except ModuleNotFoundError:
    from features import FEATURE_COLUMNS, FeatureBuilder

OUTCOMES = ["H", "D", "A"]


def _add_rest_days(season_frame):
    season_frame = season_frame.sort_values("Date").reset_index(drop=True).copy()

    last_match = {}
    home_rest = np.zeros(len(season_frame))
    away_rest = np.zeros(len(season_frame))

    for index, row in enumerate(season_frame.itertuples()):
        for team, bucket in ((row.HomeTeam, home_rest), (row.AwayTeam, away_rest)):
            previous = last_match.get(team)
            bucket[index] = (row.Date - previous).days if previous is not None else 7.0
            last_match[team] = row.Date

    season_frame["HomeRest"] = home_rest
    season_frame["AwayRest"] = away_rest

    return season_frame


def _table_arrays(frame, team_index, team_count):
    points = np.zeros(team_count)
    goals_for = np.zeros(team_count)
    goals_against = np.zeros(team_count)
    played = np.zeros(team_count)

    for row in frame.itertuples():
        home = team_index[row.HomeTeam]
        away = team_index[row.AwayTeam]

        if row.FTHG > row.FTAG:
            points[home] += 3
        elif row.FTHG < row.FTAG:
            points[away] += 3
        else:
            points[home] += 1
            points[away] += 1

        goals_for[home] += row.FTHG
        goals_for[away] += row.FTAG
        goals_against[home] += row.FTAG
        goals_against[away] += row.FTHG
        played[home] += 1
        played[away] += 1

    return points, goals_for, goals_against, played


def _scoreline_distribution(played_frame):
    counters = {outcome: {} for outcome in OUTCOMES}

    for row in played_frame.itertuples():
        key = (int(row.FTHG), int(row.FTAG))
        counters[row.FTR][key] = counters[row.FTR].get(key, 0) + 1

    distribution = {}

    for outcome, counter in counters.items():
        items = sorted(counter.items(), key=lambda item: item[1], reverse=True)

        if not items:
            distribution[outcome] = (
                np.array([[0, 0]], dtype=np.int16),
                np.array([1.0]),
            )
            continue

        scores = np.array([score for score, _ in items], dtype=np.int16)
        counts = np.array([count for _, count in items], dtype=np.float64)
        probabilities = counts / counts.sum()
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.0

        distribution[outcome] = (scores, cumulative)

    return distribution


def _aligned_probabilities(model, features):
    raw = model.predict_proba(features)
    aligned = np.zeros((len(features), len(OUTCOMES)))

    for index, label in enumerate(model.classes_):
        aligned[:, OUTCOMES.index(label)] = raw[:, index]

    return aligned


def run_simulation(data, model, season, cutoff, n_sims=10000, seed=42):
    cutoff = pd.to_datetime(cutoff)

    season_frame = data[data["Season"] == season].copy()

    if season_frame.empty:
        raise ValueError(f"Musim {season} tidak ditemukan.")

    season_frame = _add_rest_days(season_frame)

    played = data[data["Date"] <= cutoff].copy()
    remaining = season_frame[season_frame["Date"] > cutoff].copy()

    if remaining.empty:
        raise ValueError("Tidak ada pertandingan tersisa setelah tanggal cutoff.")

    teams = sorted(set(season_frame["HomeTeam"]) | set(season_frame["AwayTeam"]))
    team_index = {team: index for index, team in enumerate(teams)}
    team_count = len(teams)

    builder = FeatureBuilder().fit(played)

    feature_rows = []

    for row in remaining.itertuples():
        features = builder.features_for_match(
            row.Date, row.HomeTeam, row.AwayTeam
        )
        features["home_rest_days"] = float(row.HomeRest)
        features["away_rest_days"] = float(row.AwayRest)
        feature_rows.append(features)

    features_frame = pd.DataFrame(feature_rows)[FEATURE_COLUMNS]
    probabilities = _aligned_probabilities(model, features_frame)

    played_season = season_frame[season_frame["Date"] <= cutoff]
    start_points, start_gf, start_ga, start_played = _table_arrays(
        played_season, team_index, team_count
    )

    scorelines = _scoreline_distribution(played)

    rng = np.random.default_rng(seed)
    fixture_count = len(remaining)

    cumulative = np.cumsum(probabilities, axis=1)
    cumulative[:, -1] = 1.0

    draws = rng.random((n_sims, fixture_count))
    outcomes = (draws[:, :, None] > cumulative[None, :, :]).sum(axis=2)

    home_goals = np.zeros((n_sims, fixture_count), dtype=np.int16)
    away_goals = np.zeros((n_sims, fixture_count), dtype=np.int16)

    for outcome_index, outcome in enumerate(OUTCOMES):
        scores, cumulative_scores = scorelines[outcome]
        mask = outcomes == outcome_index
        count = int(mask.sum())

        if count == 0:
            continue

        picks = rng.random(count)
        selected = np.searchsorted(cumulative_scores, picks, side="right")
        selected = np.clip(selected, 0, len(scores) - 1)
        sampled = scores[selected]

        home_goals[mask] = sampled[:, 0]
        away_goals[mask] = sampled[:, 1]

    points = np.tile(start_points, (n_sims, 1)).astype(np.int32)
    goals_for = np.tile(start_gf, (n_sims, 1)).astype(np.int32)
    goals_against = np.tile(start_ga, (n_sims, 1)).astype(np.int32)

    for index, row in enumerate(remaining.itertuples()):
        home = team_index[row.HomeTeam]
        away = team_index[row.AwayTeam]

        home_score = home_goals[:, index].astype(np.int32)
        away_score = away_goals[:, index].astype(np.int32)

        home_points = np.where(home_score > away_score, 3, np.where(home_score == away_score, 1, 0))
        away_points = np.where(away_score > home_score, 3, np.where(home_score == away_score, 1, 0))

        points[:, home] += home_points
        points[:, away] += away_points
        goals_for[:, home] += home_score
        goals_for[:, away] += away_score
        goals_against[:, home] += away_score
        goals_against[:, away] += home_score

    goal_diff = goals_for - goals_against
    jitter = rng.random((n_sims, team_count))
    ranking_key = (
        points.astype(np.float64) * 1_000_000
        + (goal_diff + 1000) * 1_000
        + goals_for
        + jitter
    )

    order = np.argsort(-ranking_key, axis=1)
    ranks = np.empty_like(order, dtype=np.int16)
    positions = np.broadcast_to(
        np.arange(team_count, dtype=np.int16), order.shape
    )
    np.put_along_axis(ranks, order, positions, axis=1)

    title_probability = (ranks == 0).mean(axis=0)
    top4_probability = (ranks < 4).mean(axis=0)
    relegation_probability = (ranks >= team_count - 3).mean(axis=0)
    expected_points = points.mean(axis=0)
    expected_position = ranks.mean(axis=0) + 1

    position_distribution = np.zeros((team_count, team_count))
    for position in range(team_count):
        position_distribution[:, position] = (ranks == position).mean(axis=0)

    actual_points, actual_gf, actual_ga, actual_played = _table_arrays(
        season_frame, team_index, team_count
    )
    actual_gd = actual_gf - actual_ga
    actual_order = np.lexsort((-actual_gf, -actual_gd, -actual_points))
    actual_positions = np.empty(team_count, dtype=int)
    actual_positions[actual_order] = np.arange(team_count)

    rank_correlation = float(
        spearmanr(expected_position, actual_positions + 1).correlation
    )

    projected_champion = int(np.argmax(title_probability))
    actual_champion = int(np.argmin(actual_positions))
    champion_hit = projected_champion == actual_champion

    projected_top4 = set(np.argsort(expected_position)[:4].tolist())
    actual_top4 = set(np.argsort(actual_positions)[:4].tolist())
    top4_overlap = len(projected_top4 & actual_top4)

    points_mae = float(np.mean(np.abs(expected_points - actual_points)))

    team_rows = []

    for index, team in enumerate(teams):
        team_rows.append({
            "team": team,
            "title_prob": round(float(title_probability[index]) * 100, 2),
            "top4_prob": round(float(top4_probability[index]) * 100, 2),
            "relegation_prob": round(float(relegation_probability[index]) * 100, 2),
            "expected_points": round(float(expected_points[index]), 1),
            "expected_position": round(float(expected_position[index]), 1),
            "actual_position": int(actual_positions[index]) + 1,
            "actual_points": int(actual_points[index]),
            "position_distribution": [
                round(float(value) * 100, 1)
                for value in position_distribution[index]
            ],
        })

    team_rows.sort(key=lambda item: item["expected_position"])

    return {
        "season": season,
        "cutoff_date": cutoff.date().isoformat(),
        "simulations": int(n_sims),
        "remaining_matches": int(fixture_count),
        "teams": team_rows,
        "validation": {
            "projected_champion": teams[projected_champion],
            "actual_champion": teams[actual_champion],
            "champion_hit": bool(champion_hit),
            "rank_correlation": round(rank_correlation, 3),
            "points_mae": round(points_mae, 2),
            "top4_overlap": int(top4_overlap),
        },
    }
