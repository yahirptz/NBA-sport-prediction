"""Pregame research using local NBA boxes and coherent, correlated score draws."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from src.phase1.storage import timestamp, utc_now
from src.phase2.targets import OPERATORS
from src.phase3.distribution import _stamp_series
from src.phase42.models import _box_rates, team_history
from src.phase45.store import read_saved
from src.phase61.periods import PERIODS, verified_outcomes


RECIPE = "phase63-possession-opportunity-v1"
ZONE = "America/Chicago"
STATS = ("minutes", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb", "ast", "pts", "reb")
TEAM_FIELDS = (*STATS[1:], "pace", "allowed_fga", "allowed_fg3a", "allowed_fgm",
               "allowed_fg3m", "allowed_fta", "allowed_ftm", "allowed_pts", "opp_fga", "opp_fgm", "tov")
EXPOSURES = ("on_court_minutes", "team_missed_fga", "opponent_missed_fga", "teammate_fgm")
QUARTERS = ("q1", "q2", "q3", "q4")
PERIOD_INDEX = {"full_game": (0, 1, 2, 3), **{key: tuple(period - 1 for period in value) for key, value in PERIODS.items()}}
MIN_TEAM_GAMES = 8
MIN_PLAYER_GAMES = 5
MIN_PERIOD_GAMES = 8
INACTIVE = {"confirmed_unavailable", "out", "unavailable", "inactive"}
UNCERTAIN = {"questionable", "doubtful", "probable", "uncertain", "missing", "unknown", "unconfirmed", "stale", None}
MAX_ROSTER = 15
MAX_DRAWS = 4096


def _day(clock):
    return timestamp(clock).tz_convert(ZONE).date().isoformat()


def _history(view, cutoff):
    teams = team_history(view, cutoff)
    if teams.empty:
        return teams, pd.DataFrame(), pd.DataFrame()
    raw = view.read("players")
    known = raw.merge(teams[["game_id", "revision", "available_at"]], on=["game_id", "revision"],
                      how="inner", validate="many_to_one")
    clocks = ["retrieved_at", "observed_at", "published_at", "completed_at"]
    raw_clocks = known.reindex(columns=clocks)
    parsed = raw_clocks.apply(_stamp_series)
    bad_clock = (raw_clocks.notna() & parsed.isna()).any(axis=1)
    seeded = known.revision.eq("seed")
    known["available_at"] = pd.concat([known.available_at, parsed], axis=1).max(axis=1).where(~seeded, known.available_at)
    known = known.loc[(seeded | ~bad_clock) & known.available_at.le(cutoff)]
    known = known.loc[known.played.eq(True) & ~known.duplicated(["game_id", "player_id"], keep=False)].copy()
    known[list(STATS)] = known[list(STATS)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    known = known.loc[known.minutes.between(.01, 70)]
    known["game_date"] = pd.to_datetime(known.game_date.astype("string").str[:10], errors="coerce")
    observed, _ = read_saved(view, cutoff=cutoff)
    if not observed.empty:
        observed = observed[["game_id", "game_date", "team_id", "player_id", "available_at", "derived_at", *EXPOSURES]].copy()
        observed["game_date"] = pd.to_datetime(observed.game_date.astype("string").str[:10], errors="coerce")
        clocks = observed[["available_at", "derived_at"]].apply(_stamp_series)
        observed["available_at"] = clocks.max(axis=1).where(clocks.notna().all(axis=1))
    return teams, known, observed


def _prior(frame, cutoff, *, days):
    if frame.empty:
        return frame
    game_day = pd.Timestamp(_day(cutoff))
    previous = pd.to_datetime(frame.game_date.astype("string").str[:10], errors="coerce")
    return frame.loc[previous.lt(game_day) & previous.ge(game_day - pd.Timedelta(days=days))
                     & pd.to_datetime(frame.available_at, utc=True, format="mixed", errors="coerce").le(cutoff)]


def _side_frames(teams):
    scored = _box_rates(teams)
    long = []
    for side, other in (("home", "away"), ("away", "home")):
        rows = scored[["game_date", "game_id", "pace", "neutral_site"]].copy()
        rows["team_id"] = scored[f"{side}_team_id"].astype(int)
        rows["home"] = side == "home"
        for stat in (*STATS[1:], "tov"):
            rows[stat] = scored[f"{side}_{stat}"]
        for stat in ("fga", "fg3a", "fgm", "fg3m", "fta", "ftm", "pts"):
            rows[f"allowed_{stat}"] = scored[f"{other}_{stat}"]
        rows["opp_fga"], rows["opp_fgm"] = rows.allowed_fga, rows.allowed_fgm
        long.append(rows)
    return pd.concat(long, ignore_index=True).sort_values(["game_date", "game_id"], kind="stable")


def _trim(number, lower, upper):
    return float(np.clip(number, lower, upper))


def _profiles(long):
    # Club estimates use recent games. The all-club estimates anchor sparse or noisy components.
    sample = long.groupby("team_id", sort=False).tail(20)
    league = sample[list(TEAM_FIELDS)].mean().to_dict()
    league_pace = league["pace"]
    if not pd.notna(league_pace) or league_pace <= 0:
        return {}, {}
    non_neutral = long.loc[~long.neutral_site]
    home_splits = non_neutral.groupby("home").pts.mean()
    league["home_half_gap"] = (float(home_splits.loc[True] - home_splits.loc[False]) / 2
                                 if len(home_splits) == 2 else 0.)
    league["pace_sd"] = max(1., float(sample.pace.std())) if sample.pace.count() > 1 else 1.
    teams = {}
    for team, rows in sample.groupby("team_id", sort=False):
        if len(rows) < MIN_TEAM_GAMES:
            continue
        weights = rows[list(TEAM_FIELDS)].count() / (rows[list(TEAM_FIELDS)].count() + MIN_TEAM_GAMES)
        averages = rows[list(TEAM_FIELDS)].mean().fillna(pd.Series(league))
        mixed = weights * averages + (1 - weights) * pd.Series(league).reindex(averages.index)
        if mixed.notna().all():
            teams[str(team)] = {field: float(value) for field, value in mixed.items()} | {"games": len(rows)}
    return ({field: float(value) for field, value in league.items() if pd.notna(value)}, teams)


def _player_profiles(players, exposures):
    result = {}
    ordered = players.sort_values(["game_date", "game_id"], kind="stable").groupby(["team_id", "player_id"], sort=False).tail(20)
    for (team, player), history in ordered.groupby(["team_id", "player_id"], sort=False):
        if len(history) < MIN_PLAYER_GAMES:
            continue
        totals = history[list(STATS)].sum(min_count=MIN_PLAYER_GAMES)
        total_minutes = history.minutes.sum()
        stat_rates = {name: float(totals[name] / total_minutes) for name in STATS[1:] if pd.notna(totals[name])}
        result[f"{int(team)}:{int(player)}"] = {
            "games": len(history), "observed_box_minutes": float(total_minutes),
            "minute_mean": float(history.minutes.tail(10).mean()), "minute_sd": float(history.minutes.tail(10).std()),
            "started_fraction": float(history.started.dropna().mean()) if history.started.notna().sum() >= 3 else None,
            "per_minute": stat_rates,
        }
    if exposures.empty:
        return result
    recent = exposures.sort_values(["game_date", "game_id"], kind="stable").groupby(["team_id", "player_id"], sort=False).tail(10)
    for (team, player), history in recent.groupby(["team_id", "player_id"], sort=False):
        identity = f"{int(team)}:{int(player)}"
        if identity not in result or len(history) < 3:
            continue
        totals = history[list(EXPOSURES)].sum(min_count=3)
        minutes = totals["on_court_minutes"]
        if pd.notna(minutes) and minutes > 0:
            result[identity]["play_by_play"] = {
                "games": len(history), "observed_on_court_minutes": float(minutes),
                "per_minute": {column: float(totals[column] / minutes) for column in EXPOSURES[1:]
                               if pd.notna(totals[column])},
            }
    return result


def _period_profiles(verified):
    if verified.empty:
        return {}
    teams = verified.loc[verified.market.eq("team_total") & verified.period.isin(QUARTERS)]
    if teams.empty:
        return {}
    complete = teams.pivot_table(values="actual", index=["game_id", "subject_id", "game_date"],
                                 columns="period", aggfunc="first").reindex(columns=QUARTERS).dropna()
    complete = complete.loc[complete.sum(axis=1).gt(0)]
    if complete.empty:
        return {}
    trial = complete.div(complete.sum(axis=1), axis=0).reset_index().sort_values("game_date", kind="stable")
    weights = trial[list(QUARTERS)].mean().to_numpy()
    shape = {"league": weights.tolist(), "games": int(complete.index.get_level_values(0).nunique()), "teams": {}}
    for team, rows in trial.groupby("subject_id", sort=False):
        last = rows.tail(30)
        if len(last) < MIN_PERIOD_GAMES:
            continue
        weight = len(last) / (len(last) + 12)
        centered = weight * last[list(QUARTERS)].mean().to_numpy() + (1 - weight) * weights
        shape["teams"][str(int(team))] = {"shares": centered.tolist(), "games": len(last)}
    return shape


def _assemble_bank(history, verified, cutoff, *, ready_at):
    teams, players, exposures = history
    known_teams = _prior(teams, cutoff, days=365)
    if known_teams.empty:
        return {}
    known_players = _prior(players, cutoff, days=260)
    on_court = _prior(exposures, cutoff, days=310)
    known_periods = _prior(verified, cutoff, days=400)
    league, clubs = _profiles(_side_frames(known_teams))
    if not league or not clubs:
        return {}
    data = {"recipe": RECIPE, "source_cutoff": timestamp(cutoff).isoformat(),
            "known_through": str(known_teams.game_date.max())[:10], "league": league,
            "teams": clubs, "players": _player_profiles(known_players, on_court),
            "periods": _period_profiles(known_periods),
            "team_games": known_teams.game_id.nunique(), "on_court_rows": len(on_court)}
    data["version"] = sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
    data["ready_at"] = timestamp(ready_at()).isoformat()
    return data


def build_bank(view, cutoff, *, period_outcomes=None, now=utc_now):
    """Stage local, verified inputs off the pregame scheduler's final path."""
    cutoff = timestamp(cutoff)
    history = _history(view, cutoff)
    if period_outcomes is None:
        period_outcomes, _ = verified_outcomes(view, at=cutoff)
    return _assemble_bank(history, period_outcomes, cutoff, ready_at=now)


def _number(number, default):
    return float(number) if isinstance(number, Real) and not isinstance(number, bool) and isfinite(number) else default


def _availability(row, confirmed_out, participation):
    player = row["player_id"]
    status = row.get("availability")
    if player in confirmed_out or status in INACTIVE:
        return "confirmed_out", False
    if participation.get(player) is False:
        return "scenario_excluded", False
    if participation.get(player) is True:
        return "scenario_included", True
    return status or "unknown", True


def _inputs(rows, team, bank, *, minute_overrides, participation):
    candidates = {int(row["player_id"]): row for row in rows if row.get("team_id") == team and row.get("player_id")}
    confirmed_out = {int(player) for row in candidates.values()
                     for player in (row.get("context_features") or {}).get("confirmed_unavailable_teammate_ids") or ()}
    profiles = []
    for player, row in sorted(candidates.items()):
        availability, eligible = _availability(row, confirmed_out, participation)
        profile = bank["players"].get(f"{team}:{player}")
        if not eligible or not profile:
            continue
        context, features = row.get("context_features") or {}, row.get("features") or {}
        adjustment = minute_overrides.get(player, {})
        if isinstance(adjustment, Real):
            adjustment = {"expected": adjustment}
        prior = _number(context.get("projected_minutes"),
                        _number(features.get("mean_minutes_10"), profile["minute_mean"]))
        expected = _trim(_number(adjustment.get("expected", adjustment.get("mean")), prior), .25, 45.)
        sd = _trim(_number(adjustment.get("sd"), profile["minute_sd"]), 2., 11.)
        lineup_status = context.get("lineup_status") or "unreported"
        lineup_confirmed = lineup_status == "confirmed" and isinstance(context.get("expected_starter"), bool)
        if not lineup_confirmed or availability in UNCERTAIN:
            sd = min(sd * 1.18, 13.)
        support, weights = adjustment.get("support"), adjustment.get("weights")
        empirical = None
        if isinstance(support, list) and isinstance(weights, list) and len(support) == len(weights) and len(support) >= 2:
            points, mass = np.asarray(support, dtype=float), np.asarray(weights, dtype=float)
            if np.isfinite(points).all() and np.isfinite(mass).all() and (mass >= 0).all() and mass.sum() > 0:
                empirical = points, mass / mass.sum()
        profiles.append(profile | {"id": player, "expected": expected, "sd": sd, "empirical_minutes": empirical,
                                   "lineup_confirmed": lineup_confirmed, "lineup_status": lineup_status,
                                   "availability": availability})
    preferred = sorted(profiles, key=lambda row: (-row["expected"], row["id"]))[:MAX_ROSTER]
    return preferred


def _minutes(rng, profiles, n, competitive):
    expected = np.array([row["expected"] for row in profiles])
    sd = np.array([row["sd"] for row in profiles])
    reserve_count = max(2, 11 - len(profiles))
    remaining = max(8., 240 - expected.sum())
    expected = np.r_[expected, np.repeat(remaining / reserve_count, reserve_count)]
    sd = np.r_[sd, np.repeat(3.5, reserve_count)]
    factor = rng.normal(size=(n, 1))
    noise = rng.normal(size=(n, len(expected))) * sd
    for index, profile in enumerate(profiles):
        empirical = profile["empirical_minutes"]
        if empirical is not None:
            points, mass = empirical
            center = points @ mass
            width = float(np.sqrt(((points - center) ** 2) @ mass))
            if width > 0:
                noise[:, index] = (rng.choice(points, size=n, p=mass) - center) * sd[index] / width
    # A competitiveness shock moves established high-minute roles together relative to reserves.
    role = np.clip((expected - 22.) / 16., -1., 1.)
    weights = np.maximum(expected + noise + factor * 1.2 + competitive[:, None] * role * 3.0, .05)
    allocation = np.zeros_like(weights)
    room = np.full(n, 240.)
    for _ in range(weights.shape[1]):
        planned = room[:, None] * np.divide(weights, weights.sum(axis=1, keepdims=True),
                                             out=np.zeros_like(weights), where=weights.sum(axis=1, keepdims=True) > 0)
        capped = planned >= 48.
        locked = np.minimum(planned, 48.)
        complete = ~capped.any(axis=1)
        allocation += np.where(complete[:, None] | capped, locked, 0.)
        room -= np.where(complete, room, 48. * capped.sum(axis=1))
        weights = np.where(complete[:, None] | capped, 0., weights)
        if not np.any(room > 1e-8):
            break
    return allocation


def _rate_vectors(profiles, slots, league):
    buckets = {}
    defaults = {stat: league.get(stat, 0.) / 240 for stat in STATS[1:]}
    for stat, baseline in defaults.items():
        rates = []
        for profile in profiles:
            value = profile["per_minute"].get(stat, baseline)
            weight = profile["observed_box_minutes"] / (profile["observed_box_minutes"] + 120)
            rates.append(max(.0001, weight * value + (1 - weight) * baseline))
        buckets[stat] = np.asarray([*rates, *([max(.0001, baseline)] * (slots - len(profiles)))])
    return buckets


def _allocation(rng, count, minutes, rates):
    weights = minutes * rates
    return rng.multinomial(count, weights / weights.sum(axis=1, keepdims=True))


def _team_parameters(team, opponent, league, home_edge):
    own = team.get("pace", league["pace"])
    other = opponent.get("pace", league["pace"])
    expected_possessions = (own + other) / 2.
    # Each ratio is a box-derived proxy. The opposite side's allowed conversion anchors defense.
    return {
        "pace": expected_possessions,
        "fga_per_poss": _trim((team["fga"] + opponent["allowed_fga"]) / (own + other), .65, 1.1),
        "fta_per_poss": _trim((team["fta"] + opponent["allowed_fta"]) / (own + other), .02, .45),
        "two_pct": _trim((team["fgm"] - team["fg3m"] + opponent["allowed_fgm"] - opponent["allowed_fg3m"])
                         / max(1., team["fga"] - team["fg3a"] + opponent["allowed_fga"] - opponent["allowed_fg3a"])
                         + home_edge, .25, .75),
        "three_pct": _trim((team["fg3m"] + opponent["allowed_fg3m"])
                           / max(1., team["fg3a"] + opponent["allowed_fg3a"]) + home_edge, .20, .56),
        "ft_pct": _trim((team["ftm"] + opponent["allowed_ftm"]) / max(1., team["fta"] + opponent["allowed_fta"]), .50, .96),
        "three_share": _trim((team["fg3a"] + opponent["allowed_fg3a"]) / max(1., team["fga"] + opponent["allowed_fga"]), .18, .68),
        "offensive_board": _trim(team["oreb"] / max(1., team["fga"] - team["fgm"]), .05, .45),
        "defensive_board": _trim(team["dreb"] / max(1., team["opp_fga"] - team["opp_fgm"]), .30, .90),
        "assist_fraction": _trim(team["ast"] / max(1., team["fgm"]), .30, .85),
    }


def _local_percentages(rates, parameters, rng, scoring, n):
    scoring_noise = scoring[:, None] * .017 + rng.normal(0., .008, size=(n, 1))
    values = {}
    for label, makes, attempts, upper in (
        ("two_pct", rates["fgm"] - rates["fg3m"], rates["fga"] - rates["fg3a"], .80),
        ("three_pct", rates["fg3m"], rates["fg3a"], .68),
        ("ft_pct", rates["ftm"], rates["fta"], .98),
    ):
        base = parameters[label]
        valid = attempts > .005
        own = np.divide(makes, attempts, out=np.full_like(attempts, base), where=valid)
        rate = .64 * base + .36 * np.clip(own, .18, upper)
        values[label] = np.clip(rate + scoring_noise * (0.3 if label == "ft_pct" else 1.), .10, upper)
    return values


def _offense(rng, possessions, minutes, rates, parameters, scoring):
    n = len(possessions)
    fga = rng.poisson(possessions * parameters["fga_per_poss"])
    fta = rng.poisson(possessions * parameters["fta_per_poss"])
    three = rng.binomial(fga, parameters["three_share"])
    two = fga - three
    percentages = _local_percentages(rates, parameters, rng, scoring, n)
    two_at = _allocation(rng, two, minutes, np.maximum(rates["fga"] - rates["fg3a"], .002))
    three_at = _allocation(rng, three, minutes, rates["fg3a"])
    free_at = _allocation(rng, fta, minutes, rates["fta"])
    twom = rng.binomial(two_at, percentages["two_pct"])
    threem = rng.binomial(three_at, percentages["three_pct"])
    freem = rng.binomial(free_at, percentages["ft_pct"])
    made = twom + threem
    return {"pts": 2 * twom + 3 * threem + freem, "fg3m": threem, "fga": two_at + three_at,
            "fg3a": three_at, "fta": free_at, "fgm": made,
            "missed_shots": (fga - made.sum(axis=1)).astype(int)}


@dataclass(frozen=True)
class Simulation:
    version: str
    evidence: dict
    game: dict
    players: dict
    teams: dict
    period_evidence: bool

    def draws(self, period, market, subject_id):
        indices = PERIOD_INDEX.get(period)
        if not indices or (period != "full_game" and not self.period_evidence):
            return None
        if market == "game_total":
            quarter = sum(self.teams.values())
        elif market == "team_total":
            quarter = self.teams.get(subject_id)
        elif market in {"pts_reb_ast", "pts_reb", "pts_ast", "reb_ast", "pra"}:
            player = self.players.get(subject_id)
            fields = ("pts", "reb", "ast") if market == "pra" else tuple(market.split("_"))
            quarter = sum(player[field] for field in fields) if player else None
        else:
            quarter = (self.players.get(subject_id) or {}).get(market)
        return np.sum(quarter[:, indices], axis=1) if quarter is not None else None

    def probability(self, period, market, subject_id, operator, threshold):
        scores = self.draws(period, market, subject_id)
        if scores is None or operator not in OPERATORS or not isinstance(threshold, Real) or not isfinite(threshold):
            return None
        positive = int(np.sum(OPERATORS[operator](scores, threshold)))
        # A finite simulation batch does not establish mathematical certainty.
        return (positive + .5) / (len(scores) + 1)


def _quantiles(array):
    p10, median, p90 = np.quantile(array, (.1, .5, .9))
    return {"mean": round(float(array.mean()), 5), "p10": round(float(p10), 4),
            "median": round(float(median), 4), "p90": round(float(p90), 4)}


def _clock_checks(rows, game, bank):
    first = min((timestamp(row["cutoff_at"]) for row in rows if row.get("cutoff_at")), default=None)
    if first is None or not bank.get("ready_at") or not game.get("tipoff_at"):
        return None
    tipoff = min(timestamp(game[field]) for field in ("tipoff_at", "actual_tipoff_at") if game.get(field))
    day = str(game["game_date"])[:10]
    if (timestamp(bank["ready_at"]) > first or timestamp(bank["source_cutoff"]) > first
            or not bank.get("known_through") or bank["known_through"] >= day or first >= tipoff):
        return None
    return first


def _plain_evidence(profiles, team, data, expected_possessions, minutes, observations):
    summarized = {}
    for position, profile in enumerate(profiles):
        evidence = {
            "status": "estimated_research", "availability": profile["availability"],
            "lineup_status": profile["lineup_status"], "lineup_confirmed": profile["lineup_confirmed"],
            "participation_condition": "if_active", "team_id": team,
            "games": profile["games"], "box_minutes": round(profile["observed_box_minutes"], 3),
            "expected_possessions": round(expected_possessions, 4),
            "projected_minutes": _quantiles(minutes[:, position]),
            "expected": {metric: _quantiles(values[:, position])
                         for metric, values in data.items()},
            "box_rates_per_minute": {stat: round(rate, 5) for stat, rate in profile["per_minute"].items()},
            "source_kinds": ["verified historical player boxes", "simulated rates and counts"],
        }
        advanced = profile.get("play_by_play")
        if advanced:
            evidence["verified_historical_exposure"] = advanced
            evidence["source_kinds"].append("verified play-by-play on-court counts")
            evidence["opportunity_proxies"] = {
                key: round(advanced["per_minute"][name] * evidence["projected_minutes"]["mean"], 5)
                for key, name in (("estimated_team_missed_shots_while_on_court", "team_missed_fga"),
                                  ("estimated_opponent_missed_shots_while_on_court", "opponent_missed_fga"),
                                  ("estimated_teammate_makes_while_on_court", "teammate_fgm"))
                if name in advanced["per_minute"]
            }
        else:
            share = evidence["projected_minutes"]["mean"] / 48.
            evidence["opportunity_proxies"] = {
                "estimated_opponent_missed_shots_while_on_court": round(share * observations["misses"], 5),
                "estimated_teammate_makes_while_on_court": round(max(0., share * observations["team_makes"]
                                                                    - evidence["expected"]["fgm"]["mean"]), 5),
            }
        evidence["direct_tracking_unavailable"] = ["potential assists", "rebound chances", "touches"]
        summarized[str(profile["id"])] = evidence
    return summarized


def simulate_game(rows, game, bank, *, samples=768, minute_overrides=None, participation=None, summarize=True):
    """Simulate once per game. Forces apply only to explicitly requested injury scenarios."""
    if not isinstance(samples, int) or not 32 <= samples <= MAX_DRAWS:
        raise ValueError(f"Select a draw count from 32 to {MAX_DRAWS}")
    if bank.get("recipe") != RECIPE or _clock_checks(rows, game, bank) is None:
        return None
    teams = (int(game["home_team_id"]), int(game["away_team_id"]))
    if teams[0] == teams[1] or any(str(team) not in bank["teams"] for team in teams):
        return None
    league = bank["league"]
    profiles = [_inputs(rows, team, bank, minute_overrides=minute_overrides or {}, participation=participation or {})
                for team in teams]
    if any(not side for side in profiles):
        return None
    home, away = (bank["teams"][str(team)] for team in teams)
    home_edge = 0. if game.get("neutral_site") is True else _trim(league["home_half_gap"] / max(1., 2.25 * league["fga"]), -.04, .04)
    parameters = [_team_parameters(home, away, league, home_edge), _team_parameters(away, home, league, -home_edge)]
    seed = int.from_bytes(sha256(f'{RECIPE}:{bank["version"]}:{game["game_id"]}'.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    expected_possessions = parameters[0]["pace"]
    pace = np.clip(rng.normal(expected_possessions, league["pace_sd"], samples), 70., 127.)
    expected_margin = (home["pts"] + away["allowed_pts"] - away["pts"] - home["allowed_pts"]) / 2 + 2 * league["home_half_gap"]
    scoring = rng.normal(0, 1, samples)
    competitiveness = .65 - np.clip(abs(rng.normal(expected_margin, 12., samples)) / 24., 0., 1.6)
    minutes = [_minutes(rng, side, samples, competitiveness) for side in profiles]
    rates = [_rate_vectors(side, mins.shape[1], league) for side, mins in zip(profiles, minutes, strict=True)]
    periods = bank.get("periods") or {}
    shape = [np.asarray((periods.get("teams") or {}).get(str(team), {}).get("shares", periods.get("league", [.25] * 4)))
             for team in teams]
    observed_periods = periods.get("games", 0) >= MIN_PERIOD_GAMES
    shared_pace = (shape[0] + shape[1]) / 2
    quarter_data = [[], []]
    quarter_minutes = [per_game / 4 for per_game in minutes]
    for share in shared_pace:
        possession_variation = rng.normal(1., .07, size=samples)
        quarter_possessions = np.clip(pace * share * possession_variation, 13., 43.)
        shots = [_offense(rng, quarter_possessions, mins, rate, param, scoring)
                 for mins, rate, param in zip(quarter_minutes, rates, parameters, strict=True)]
        missed = [side["missed_shots"] for side in shots]
        # Each miss has a single outcome across both teams. Draw offense first to reserve defensive boards.
        offense = [rng.binomial(missed[i], parameters[i]["offensive_board"]) for i in range(2)]
        for i in range(2):
            opponent = 1 - i
            param = parameters[i]
            # Pass only the already resolved offensive board count back for player attribution.
            shot = shots[i]
            own_count = offense[i]
            defensive_available = missed[opponent] - offense[opponent]
            conditional = _trim(param["defensive_board"] / (1 - parameters[opponent]["offensive_board"]), 0., 1.)
            defensive = rng.binomial(defensive_available, conditional)
            mins, rate = quarter_minutes[i], rates[i]
            oreb, dreb = _allocation(rng, own_count, mins, rate["oreb"]), _allocation(rng, defensive, mins, rate["dreb"])
            makes = shot["fgm"].sum(axis=1)
            assists = _allocation(rng, rng.binomial(makes, param["assist_fraction"]), mins, rate["ast"])
            shot.update({"ast": np.minimum(assists, makes[:, None] - shot["fgm"]), "oreb": oreb,
                         "dreb": dreb, "reb": oreb + dreb})
            quarter_data[i].append(shot)
    team_totals, player_data, evidence = {}, {}, {}
    trace = {}
    for i, team in enumerate(teams):
        stats = {name: np.stack([quarter[name] for quarter in quarter_data[i]], axis=1)
                 for name in ("pts", "fg3m", "fga", "fg3a", "fta", "fgm", "oreb", "dreb", "reb", "ast")}
        team_totals[team] = stats["pts"].sum(axis=2)
        trace[str(team)] = {
            "reserve_points": stats["pts"][:, :, len(profiles[i]):].sum(axis=2),
            "team_rebounds": stats["reb"].sum(axis=2), "field_goals": stats["fgm"].sum(axis=2),
            "assists": stats["ast"].sum(axis=2), "missed_shots": np.stack([quarter["missed_shots"] for quarter in quarter_data[i]], axis=1),
            "team_minutes": minutes[i].sum(axis=1),
        }
        for j, player in enumerate(profiles[i]):
            player_data[player["id"]] = {metric: values[:, :, j] for metric, values in stats.items()}
        if summarize:
            per_game = {metric: values.sum(axis=1) for metric, values in stats.items()}
            other_shots = quarter_data[1 - i]
            context = {"misses": np.mean(sum(quarter["missed_shots"] for quarter in other_shots)),
                       "team_makes": np.mean(per_game["fgm"].sum(axis=1))}
            evidence.update(_plain_evidence(profiles[i], team, per_game, expected_possessions, minutes[i], context))
    return Simulation(bank["version"], evidence, {"expected_possessions": float(expected_possessions),
                       "expected_scoring_margin": float(expected_margin), "possessions": _quantiles(pace),
                       "verified_team_quarter_games": periods.get("games", 0), "draws": samples,
                       "regulation_only": True, "availability_condition": "recorded_out_excluded_others_conditional",
                       "trace": trace}, player_data, team_totals, observed_periods)
