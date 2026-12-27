"""Deterministic, point-in-time research for saved NBA conditions."""

from datetime import date, datetime
from functools import cached_property
from hashlib import sha256
from math import isfinite, sqrt
from statistics import mean, median, stdev

import pandas as pd
from scipy.stats import fisher_exact

from src.phase1.storage import timestamp, utc_now
from src.phase2.targets import OPERATORS
from src.phase3.dataset import published_history, regular_box_coordinates
from src.phase42.advanced import read_advanced
from src.phase42.court import role_archetypes
from src.phase42.models import _box_rates, team_history
from src.phase42.slate import SlateLeg, player_value

RESEARCH_VERSION = "phase45-context-v3"
WINDOWS = (3, 5, 10, 15, 20)
MIN_SPLIT = 12
MIN_HOLDOUT = 5
COMPARISONS = {
    "same_venue": "Same venue role",
    "same_opponent": "Against this opponent",
    "one_day_turnaround": "Back-to-back appearances",
    "two_days_rest": "Two full days between appearances",
    "top_defense": "Against a top-ten defense at the time",
    "bottom_defense": "Against a bottom-ten defense at the time",
    "high_pace": "Against a top-ten pace team at the time",
    "higher_minutes": "Higher prior minutes baseline",
    "without_teammate": "Without a currently unavailable teammate",
}
TRACKING = ("drives", "touches", "potential_assists", "rebound_chances",
            "shot_openness", "catch_and_shoot_attempts", "fouls_drawn")
PLAYERS_STATS = ("minutes", "pts", "reb", "ast", "fga", "fg3a", "fta", "efg_pct", "ts_pct",
                 "usage_pct", "off_rating", "oreb", "dreb")
TEAM_FIELDS = ("pts", "reb", "ast", "fg3m", "fta", "pf", "blk")
ROLE_FIELDS = {"pts", "reb", "ast", "fg3m", "fta", "stl", "blk", "tov", "oreb", "dreb"}


def _day(value):
    return str(value)[:10]


def _value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        return _value(value.item())
    return value if not isinstance(value, float) or isfinite(value) else None


def _serializable(value):
    if isinstance(value, dict):
        return {str(key): _serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serializable(item) for item in value]
    return _value(value)


def _clock(frame, column):
    text = frame.get(column, pd.Series(None, index=frame.index, dtype="string")).astype("string")
    explicit = text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    return pd.to_datetime(text.where(explicit), utc=True, format="mixed", errors="coerce")


def _observed_before(frame, cutoff, required, optional=()):
    """A missing or invalid required observation clock cannot establish availability."""
    keep = pd.Series(True, index=frame.index)
    for column in required:
        keep &= _clock(frame, column).le(cutoff)
    for column in optional:
        if column in frame:
            keep &= frame[column].isna() | _clock(frame, column).le(cutoff)
    return frame.loc[keep]


def _interval(hits, total):
    if not total:
        return None
    z = 1.96
    rate = hits / total
    scale = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / scale
    radius = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total ** 2)) / scale
    return [max(0., center - radius), min(1., center + radius)]


def _summary(observations):
    data = [row["value"] for row in observations]
    if not data:
        return {"sample_size": 0, "data_status": "unavailable"}
    hits = sum(row["outcome"] == "hit" for row in observations)
    misses = sum(row["outcome"] == "miss" for row in observations)
    pushes = len(data) - hits - misses
    rate = hits / len(data)
    return {"sample_size": len(data), "hits": hits, "misses": misses, "pushes": pushes,
            "hit_rate": rate, "mean": mean(data), "median": median(data),
            "standard_deviation": stdev(data) if len(data) > 1 else None,
            "range": [min(data), max(data)], "interval_95": _interval(hits, len(data)),
            "paired_date_range": [observations[0]["game_date"], observations[-1]["game_date"]],
            "data_status": "available" if len(data) >= MIN_SPLIT else "small_sample"}


def _statement(label, summary):
    if not summary["sample_size"]:
        return f"{label} has no eligible observations."
    wins = f'{summary["hits"]} hits in {summary["sample_size"]} appearances'
    if summary["pushes"]:
        wins += f' with {summary["pushes"]} exact-line outcomes'
    return f'{label} recorded {wins}, averaging {summary["mean"]:.2f} with a median of {summary["median"]:.2f}.'


def _played(frame):
    if "played" in frame:
        return frame.loc[frame.played.eq(True)]
    if "minutes" in frame:
        return frame.loc[pd.to_numeric(frame.minutes, errors="coerce").gt(0)]
    return frame.iloc[:0]


def _condition_history(frame, leg, kind):
    comparison = OPERATORS[leg["operator"]]
    line = leg["threshold"]

    def read(row):
        if kind == "player_box":
            return player_value(leg["stat"], row)
        return row.get("value")

    result = []
    for row in frame.to_dict("records"):
        value = _value(read(row))
        if value is None or not isfinite(value):
            continue
        applied = -line if leg.get("market_type") == "spread" else line
        push = (leg.get("market_type") != "moneyline"
                and leg["operator"] in {">", "<"} and value == applied)
        result.append({"game_id": str(row["game_id"]), "game_date": _day(row["game_date"]),
                       "value": float(value), "outcome": "push" if push else "hit" if comparison(value, applied) else "miss",
                       "team_id": _value(row.get("team_id")), "opponent_id": _value(row.get("opponent_id")),
                       "minutes": _value(row.get("minutes")), "revision": _value(row.get("revision")),
                       "source": _value(row.get("source")) or "Verified local box history",
                       "available_at": _value(row.get("available_at")) or _value(row.get("observed_at")),
                       "kind": kind})
    return result


def _discovery(sample, comparison, baseline):
    if min(len(sample), len(comparison)) < MIN_SPLIT:
        return {"sample_status": "too_small", "p_value": None}
    dates = sorted({row["game_date"] for row in [*sample, *comparison]})
    boundary = dates[max(1, int(len(dates) * .8))] if len(dates) > 1 else dates[0]
    train = [[row for row in frame if row["game_date"] < boundary] for frame in (sample, comparison)]
    holdout = [[row for row in frame if row["game_date"] >= boundary] for frame in (sample, comparison)]
    hit_counts = [sum(row["outcome"] == "hit" for row in frame) for frame in train]
    rates = [hit / len(frame) if frame else None for hit, frame in zip(hit_counts, train, strict=True)]
    held_hits = [sum(row["outcome"] == "hit" for row in frame) for frame in holdout]
    held_rates = [hit / len(frame) if frame else None for hit, frame in zip(held_hits, holdout, strict=True)]
    shrunk = (sum(row["outcome"] == "hit" for row in sample) + 8 * baseline) / (len(sample) + 8)
    credible = min(map(len, train)) >= MIN_SPLIT and min(map(len, holdout)) >= MIN_HOLDOUT
    p = fisher_exact([[hit, len(frame) - hit] for hit, frame in zip(hit_counts, train, strict=True)])[1] if credible else None
    validation_p = fisher_exact([[hit, len(frame) - hit] for hit, frame in zip(held_hits, holdout, strict=True)])[1] if credible else None
    delta = rates[0] - rates[1] if None not in rates else None
    held_delta = held_rates[0] - held_rates[1] if None not in held_rates else None
    return {"sample_status": "eligible" if credible else "too_small_for_holdout", "p_value": p,
            "holdout_p_value": validation_p,
            "baseline_hit_rate": baseline, "shrunk_hit_rate": shrunk, "holdout_start": boundary,
            "holdout_sample_size": len(holdout[0]), "holdout_comparison_size": len(holdout[1]),
            "discovery_rate_difference": delta, "holdout_rate_difference": held_delta,
            "holdout_direction_repeated": bool(credible and delta and held_delta and delta * held_delta > 0)}


def _adjust_patterns(claims):
    # Holm controls the fixed outcome-tested family. Claims remain descriptive even
    # when the split repeats on a chronological holdout.
    for raw, adjusted in (("p_value", "holm_p_value"), ("holdout_p_value", "holdout_holm_p_value")):
        tested = sorted((claim["test"] for claim in claims if claim.get("test", {}).get(raw) is not None),
                        key=lambda test: test[raw])
        maximum = 0.
        for index, test in enumerate(tested):
            maximum = max(maximum, min(1., test[raw] * (len(tested) - index)))
            test[adjusted] = maximum
            test["family_size"] = len(tested)
    for claim in claims:
        if (test := claim.get("test")) and test.get("holm_p_value") is not None:
            test["repeated_at_5_percent"] = bool(test["holm_p_value"] <= .05
                                                and test.get("holdout_holm_p_value", 1) <= .05
                                                and test["holdout_direction_repeated"])


class _Evidence:
    def __init__(self, game, player, condition, cutoff, recorded_at):
        self.metadata = {"game_id": str(game["game_id"]), "player_id": player,
                         "statistical_category": condition.get("stat") or condition["market_type"],
                         "condition_id": condition["leg_id"], "cutoff_at": cutoff.isoformat()}
        self.recorded_at = recorded_at.isoformat()
        self.claims = []
        self.observations = {}

    def add(self, key, label, statement, *, method, status, observations=(), summary=None, source=None, test=None):
        identity = sha256(repr((RESEARCH_VERSION, self.metadata, key, label)).encode()).hexdigest()[:24]
        references = []
        for row in observations:
            reference = sha256(repr(sorted(row.items())).encode()).hexdigest()[:24]
            self.observations.setdefault(reference, row)
            references.append(reference)
        claim = self.metadata | {"id": identity, "recorded_at": self.recorded_at, "key": key,
                                 "label": label, "statement": statement,
                                 "filter": key, "observations": references, "method": method,
                                 "source": source or "Local committed CourtPredict observations",
                                 "validation_status": status, "summary": summary or {}}
        if test is not None:
            claim["test"] = test
        self.claims.append(claim)
        return claim

    def sample(self, key, label, observations, *, baseline=None, comparison=None):
        summary = _summary(observations)
        test = _discovery(observations, comparison, baseline) if observations and comparison is not None else None
        return self.add(key, label, _statement(label, summary), method="Verified appearances with exact-line outcomes retained",
                        status="exploratory" if comparison is not None else "descriptive", observations=observations,
                        summary=summary, test=test)

    def result(self, *, game, player, condition, context, model, gaps, supporting=(), contradicting=()):
        _adjust_patterns(self.claims)
        return _serializable(self.metadata | {"version": RESEARCH_VERSION, "recorded_at": self.recorded_at, "game": game,
                                "player": player, "condition": condition,
                                "context": context, "model": model, "gaps": sorted(set(gaps)),
                                "claims": self.claims, "observations": self.observations,
                                "supporting": [claim["id"] for claim in supporting],
                                "contradicting": [claim["id"] for claim in contradicting]})


class ContextResearch:
    """Read only committed evidence available before the specified pregame cutoff."""

    def __init__(self, view, cutoff, *, recorded_at=None):
        self.view, self.cutoff = view, timestamp(cutoff)
        self.recorded_at = timestamp(utc_now() if recorded_at is None else recorded_at)
        self._ranks = {}
        self._people = {}
        self._styles = {}

    def _match_cutoff(self, game):
        tipoff = game.get("tipoff_at")
        if not tipoff or self.cutoff >= timestamp(tipoff):
            raise ValueError("Research cutoff must precede the scheduled tipoff")
        actual = game.get("actual_tipoff_at")
        if actual and self.cutoff >= timestamp(actual):
            raise ValueError("Research cutoff must precede actual tipoff")
        retrieved = game.get("retrieved_at")
        if retrieved and timestamp(retrieved) > self.cutoff:
            raise ValueError("The game schedule was unavailable at the research cutoff")

    def _team_forecast_at_cutoff(self, forecast):
        if forecast and forecast.get("cutoff_at") and timestamp(forecast["cutoff_at"]) <= self.cutoff:
            return forecast
        return None

    @cached_property
    def coordinates(self):
        return regular_box_coordinates(self.view)

    @cached_property
    def boxes(self):
        known = published_history(self.view, self.cutoff, coordinates=self.coordinates)
        if known.empty:
            return known
        return known.sort_values(["game_date", "game_id"], kind="stable").drop_duplicates(["game_id", "player_id"])

    @cached_property
    def teams(self):
        pairs = team_history(self.view, self.cutoff)
        return _box_rates(pairs) if not pairs.empty else pairs

    @cached_property
    def team_samples(self):
        frames = []
        for side, other in (("home", "away"), ("away", "home")):
            pairs = self.teams
            if pairs.empty:
                return pairs
            frame = pairs[["game_id", "game_date", "revision", "available_at", "pace", "neutral_site"]].copy()
            frame["team_id"], frame["opponent_id"] = pairs[f"{side}_team_id"], pairs[f"{other}_team_id"]
            for metric in TEAM_FIELDS:
                frame[metric], frame[f"{metric}_allowed"] = pairs[f"{side}_{metric}"], pairs[f"{other}_{metric}"]
            frame["estimated_defensive_rating"] = 100 * frame.pts_allowed / frame.pace
            frame["estimated_offensive_rating"] = 100 * frame.pts / frame.pace
            frames.append(frame)
        return pd.concat(frames, ignore_index=True).sort_values(["game_date", "game_id"], kind="stable")

    @cached_property
    def injuries(self):
        return _observed_before(self.view.read("injuries"), self.cutoff, ("published_at", "retrieved_at"))

    @cached_property
    def lineups(self):
        return _observed_before(self.view.read("lineups"), self.cutoff, ("retrieved_at",),
                                ("published_at", "observed_at", "available_at"))

    @cached_property
    def features(self):
        return _observed_before(self.view.read("features"), self.cutoff, ("cutoff_at",))

    @cached_property
    def shots(self):
        return read_advanced(self.view, "shots", self.cutoff)

    @cached_property
    def matchups(self):
        return read_advanced(self.view, "matchups", self.cutoff)

    @cached_property
    def on_court_opportunities(self):
        from src.phase45.store import read_saved

        return read_saved(self.view, cutoff=self.cutoff)[0]

    def _rank(self, date):
        if date not in self._ranks:
            day = pd.Timestamp(date)
            # Earlier Eastern midnight is deliberately conservative for older games.
            at = min(self.cutoff, day.tz_localize("America/New_York").tz_convert("UTC"))
            history = self.team_samples
            if history.empty:
                self._ranks[date] = {}
                return {}
            history = history.loc[history.game_date.lt(day) & history.available_at.le(at)].dropna(subset=["pace"])
            history = history.groupby("team_id", sort=False).tail(15)
            averages = history.groupby("team_id").agg(n=("game_id", "size"), defense=("estimated_defensive_rating", "mean"),
                                                       pace=("pace", "mean"))
            averages = averages.loc[averages.n.ge(8)]
            if len(averages) != 30:
                self._ranks[date] = {}
                return {}
            averages["defense_rank"] = averages.defense.rank(method="min")
            averages["pace_rank"] = averages.pace.rank(method="min", ascending=False)
            self._ranks[date] = averages.to_dict("index")
        return self._ranks[date]

    def _availability(self, game):
        from src.phase2.prediction import _matching_game_day

        reports = self.injuries
        if reports.empty:
            return []
        reports = _matching_game_day(reports.loc[reports.game_id.eq(str(game["game_id"]))], timestamp(game["tipoff_at"]))
        if reports.empty:
            return []
        freshest = reports.sort_values(["published_at", "retrieved_at"], kind="stable").drop_duplicates("team_id", keep="last")
        keys = ["team_id", "report_id"] if "report_id" in reports else ["team_id", "published_at"]
        matched = reports.merge(freshest[keys], on=keys, validate="many_to_one")
        fields = ("game_id", "team_id", "player_id", "player_name", "availability", "status", "submission_status",
                  "source", "published_at", "retrieved_at", "description")
        return [{key: _value(row.get(key)) for key in fields} for row in matched.to_dict("records")]

    def _pregame_lineup(self, game):
        from src.phase2.prediction import _injuries, _lineup

        gid, tip = str(game["game_id"]), timestamp(game["tipoff_at"])
        result = []
        for team in (game["home_team_id"], game["away_team_id"]):
            injuries, report_at, _ = _injuries(self.view, gid, team, self.cutoff, tip)
            ruled_out = {pid for pid, injury in injuries.items() if injury["availability"] == "confirmed_unavailable"}
            later_out = (report_at, ruled_out) if report_at is not None else None
            players, _ = _lineup(self.view, gid, team, self.cutoff, tip, later_out=later_out)
            for pid, item in players.items():
                result.append({"player_id": pid, "team_id": team, "game_id": gid, "status": item["lineup_status"],
                               "reported_status": item["lineup_reported_status"], "started": item["expected_starter"],
                               "role": "starter" if item["expected_starter"] is True else None,
                               "source": item["lineup_source"], "published_at": item["lineup_published_at"],
                               "retrieved_at": item["lineup_observed_at"],
                               "projection_team_games": item["projection_team_games"],
                               "projection_player_starts": item["projection_player_starts"]})
        return result

    def _person(self, player_id):
        if player_id not in self._people:
            if self.boxes.empty:
                return self.boxes
            data = _played(self.boxes.loc[self.boxes.player_id.eq(player_id)]).copy()
            dates = pd.to_datetime(data.game_date, errors="coerce", format="mixed")
            data["days_since_previous_appearance"] = dates.diff().dt.days
            if "minutes" in data:
                earlier = pd.to_numeric(data.minutes, errors="coerce").shift()
                data["prior_minutes_10"] = earlier.rolling(10, min_periods=5).mean()
                data["prior_career_minutes"] = earlier.expanding(min_periods=5).median()
            self._people[player_id] = data
        return self._people[player_id]

    def _team_context(self, game, evidence):
        history = self.team_samples
        if history.empty:
            return {}
        result = {}
        for side in ("home", "away"):
            team_id = game[f"{side}_team_id"]
            sample = history.loc[history.team_id.eq(team_id)].tail(10)
            if sample.empty:
                continue
            rates = ["pace", "estimated_defensive_rating", "estimated_offensive_rating"]
            fields = [*TEAM_FIELDS, *(f"{field}_allowed" for field in TEAM_FIELDS), *rates]
            values = {field: _value(sample[field].mean()) for field in fields}
            observations = [{key: _value(value) for key, value in row.items()} | {"kind": "team_box"}
                            for row in sample[["game_id", "game_date", "revision", "available_at", "team_id", *fields]]
                            .to_dict("records")]
            for metric in fields:
                supported = [row for row in observations if row[metric] is not None]
                if not supported:
                    continue
                display = metric.replace("_", " ")
                evidence.add(f"{side}_team_{metric}", f"{side.title()} team {display}",
                             f'The {side} team averaged {values[metric]:.2f} {display} in {len(supported)} verified team games.',
                             method="Mean of the latest verified team boxes with that measure",
                             observations=supported, status="estimated" if metric in rates else "observed",
                             summary={"sample_size": len(supported), "mean": values[metric], "measurement": metric,
                                      "date_range": [supported[0]["game_date"], supported[-1]["game_date"]]})
            ranks = self._rank(_day(game["game_date"])).get(team_id, {})
            result[side] = {"team_id": team_id, "sample_size": len(sample),
                            "days_since_previous_game": (pd.Timestamp(_day(game["game_date"])) - sample.game_date.iloc[-1]).days,
                            "rates": values, "pregame_league_rank": ranks}
        return result

    def _advanced(self, player_id, opponent, evidence):
        result = {}
        if not self.shots.empty:
            for key, field, identifier in (("offensive_zones", "player_id", player_id),
                                           ("opponent_zones", "opponent_id", opponent)):
                sample = self.shots.loc[self.shots[field].eq(identifier) & self.shots.zone.notna()].sort_values("game_date")
                if sample.empty:
                    continue
                games = sample.game_id.drop_duplicates().tail(20)
                sample = sample.loc[sample.game_id.isin(games)]
                rows = (sample.groupby(["game_id", "game_date", "zone", "source", "retrieved_at"], dropna=False)
                        .agg(attempts=("zone", "size"), makes=("made", "sum")).reset_index())
                zones = rows.groupby("zone")[["attempts", "makes"]].sum()
                last_day = _day(sample.game_date.max())
                source_rows = [{"kind": "shot_zone", "game_id": gid, "game_date": _day(day), "source": _value(source),
                                "retrieved_at": _value(at), "zones": game.set_index("zone")[["attempts", "makes"]].to_dict("index")}
                               for (gid, day, source, at), game in rows.groupby(
                                   ["game_id", "game_date", "source", "retrieved_at"], dropna=False, sort=False)]
                summary = {"sample_size": int(sample.game_id.nunique()), "attempts": len(sample), "last_game": last_day,
                           "zones": zones.to_dict("index")}
                evidence.add(key, key.replace("_", " ").title(),
                             f'The most recent {len(games)} covered games recorded {len(sample)} located attempts through {last_day}.',
                             method="Count of verified located shots by recorded zone over at most 20 games", status="observed",
                             observations=source_rows, summary=summary)
                result[key] = summary
        if not self.matchups.empty:
            frame = self.matchups
            known = frame.loc[frame.player_id.eq(player_id) & frame.opponent_id.eq(opponent)]
            if not known.empty:
                fields = ("game_id", "game_date", "source", "retrieved_at", "defender_id", "defender_name",
                          "possessions", "attempts", "makes")
                observations = [{key: _value(row.get(key)) for key in fields} | {"kind": "recorded_defender"}
                                for row in known.to_dict("records")]
                total = _value(known.possessions.sum(min_count=1))
                last_day = _day(known.game_date.max())
                summary = {"sample_size": int(known.game_id.nunique()), "recorded_possessions": total, "last_game": last_day}
                evidence.add("observed_defenders", "Observed defender matchups",
                             f'Historical defender records cover {summary["sample_size"]} games through {last_day}.',
                             method="Prior provider-observed possessions against this opponent", status="observed",
                             observations=observations, summary=summary)
                result["observed_defenders"] = summary
        return result

    def _comparable_roles(self, player_id, opponent, stat, evidence):
        if stat not in ROLE_FIELDS or self.team_samples.empty or self.boxes.empty or stat not in self.boxes:
            return None
        team_games = self.team_samples.loc[self.team_samples.team_id.eq(opponent)].tail(10)
        if team_games.empty:
            return None
        first_day = _day(team_games.game_date.iloc[0])
        if first_day not in self._styles:
            at = pd.Timestamp(first_day).tz_localize("America/New_York")
            prior = published_history(self.view, at, coordinates=self.coordinates)
            if not prior.empty:
                oldest = (at - pd.Timedelta(days=365)).date().isoformat()
                prior = prior.loc[prior.game_date.astype("string").str[:10].ge(oldest)]
            self._styles[first_day] = role_archetypes(prior)
        styles = self._styles[first_day]
        if styles.empty or not styles.player_id.eq(player_id).any():
            return None
        profile = styles.loc[styles.player_id.eq(player_id)].iloc[0]
        similar = styles.loc[styles.primary_style.eq(profile.primary_style), "player_id"]
        box = _played(self.boxes)
        sample = box.loc[box.game_id.isin(team_games.game_id) & box.team_id.ne(opponent) & box.player_id.isin(similar)]
        if "minutes" not in sample:
            return None
        sample = sample.dropna(subset=[stat, "minutes"])
        support, minutes = sample.game_id.nunique(), sample.minutes.sum()
        if support < 3 or minutes < 60:
            return None
        fields = ["game_id", "game_date", "revision", "source", "player_id", "minutes", stat]
        rows = [{key: _value(value) for key, value in row.items()} | {"kind": "role_comparison_box"}
                for row in sample.reindex(columns=fields).to_dict("records")]
        role = profile.primary_style.replace("_", " ")
        per36 = float(36 * sample[stat].sum() / minutes)
        summary = {"sample_size": len(sample), "games": int(support), "minutes": float(minutes), "observed_role": role,
                   "role_fitted_before": first_day, "per_36_minutes": per36}
        evidence.add("comparable_player_roles", "Opponents with a comparable observed role",
                     f'Against this opponent, players in the {role} group recorded {per36:.2f} {stat.upper()} per 36 minutes across {support} games.',
                     method="Roles assigned using verified appearances before the comparison window with league rate shrinkage",
                     status="descriptive", observations=rows, summary=summary)
        return summary

    def _player_patterns(self, game, player, player_boxes, rows, available, evidence):
        if player_boxes.empty or not rows:
            return []
        team_id = int(player["team_id"])
        opponent = game["away_team_id"] if team_id == game["home_team_id"] else game["home_team_id"]
        home = team_id == game["home_team_id"]
        day = pd.Timestamp(game["game_date"])
        day_gap = (day - pd.Timestamp(player_boxes.game_date.iloc[-1])).days
        lookup = {row["game_id"]: row for row in rows}
        direct = []
        if not game.get("neutral_site") and "home" in player_boxes:
            venue = player_boxes.home.eq(home)
            known = player_boxes.home.notna()
            if "neutral_site" in player_boxes:
                known &= ~player_boxes.neutral_site.eq(True)
            direct.append(("same_venue", venue, known))
        if "opponent_id" in player_boxes:
            direct.append(("same_opponent", player_boxes.opponent_id.eq(opponent), player_boxes.opponent_id.notna()))
        rest = player_boxes.days_since_previous_appearance
        if day_gap == 1:
            direct.append(("one_day_turnaround", rest.eq(1), rest.notna()))
        if day_gap == 3:
            direct.append(("two_days_rest", rest.eq(3), rest.notna()))
        base = mean(row["outcome"] == "hit" for row in rows)
        patterns = []

        def split(key, matches, other, *, label=None):
            selected = [lookup[str(gid)] for gid in matches if str(gid) in lookup]
            comparison = [lookup[str(gid)] for gid in other if str(gid) in lookup]
            patterns.append(evidence.sample(key, label or COMPARISONS[key], selected, baseline=base, comparison=comparison))

        for key, active, known in direct:
            split(key, player_boxes.loc[active & known, "game_id"], player_boxes.loc[~active & known, "game_id"])
        current = self._rank(_day(game["game_date"])).get(opponent, {})
        rules = {"top_defense": lambda rank: rank["defense_rank"] <= 10,
                 "bottom_defense": lambda rank: rank["defense_rank"] > 20,
                 "high_pace": lambda rank: rank["pace_rank"] <= 10}
        active = [key for key, test in rules.items() if current and test(current)]
        if active:
            groups = {key: ([], []) for key in active}
            for past in player_boxes.tail(40).to_dict("records"):
                rank = self._rank(_day(past["game_date"])).get(past.get("opponent_id"))
                if rank:
                    for key in active:
                        groups[key][not rules[key](rank)].append(past["game_id"])
            for key, (selected, other) in groups.items():
                split(key, selected, other)
        if "prior_minutes_10" in player_boxes:
            projected = (player.get("minutes_source") or {}).get("expected") if isinstance(player.get("minutes_source"), dict) else None
            observed = _value(player_boxes.minutes.tail(10).mean())
            if projected is not None:
                scope = player_boxes.loc[player_boxes.team_id.eq(team_id)].tail(40)
                known = scope.prior_minutes_10.notna()
                similar = scope.prior_minutes_10.between(projected - 4, projected + 4)
                split("comparable_pregame_minutes", scope.loc[known & similar, "game_id"],
                      scope.loc[known & ~similar, "game_id"],
                      label="Same-team appearances with prior workload within four minutes of the current projection")
            if projected is not None and observed is not None and projected > observed + 2:
                previous = player_boxes.prior_minutes_10
                active = previous.gt(player_boxes.prior_career_minutes + 2)
                split("higher_minutes", player_boxes.loc[active, "game_id"],
                      player_boxes.loc[~active & previous.notna(), "game_id"])

        absent = sorted({row["player_id"]: row for row in available if row["team_id"] == team_id
                         and row["player_id"] is not None and row["player_id"] != player["player_id"]
                         and row["availability"] in {"out", "confirmed_unavailable"}}.items())[:3]
        if absent and "played" in self.boxes:
            teammate_games = {}
            for teammate, report in absent:
                status = self.boxes.loc[self.boxes.player_id.eq(teammate) & self.boxes.team_id.eq(team_id)]
                verified = status.loc[status.game_id.isin(player_boxes.loc[player_boxes.team_id.eq(team_id), "game_id"])]
                without = verified.loc[verified.played.eq(False), "game_id"]
                with_teammate = verified.loc[verified.played.eq(True), "game_id"]
                teammate_games[teammate] = set(without), set(with_teammate)
                pattern = f"Without {report['player_name'] or teammate} in verified teammate boxes"
                split(f"without_teammate:{teammate}", without, with_teammate, label=pattern)
                patterns[-1]["teammate_participation"] = [
                    {"game_id": str(row["game_id"]), "played": _value(row["played"]), "revision": _value(row.get("revision")),
                     "source": _value(row.get("source"))} for row in verified.to_dict("records") if pd.notna(row.get("played"))]
            if len(teammate_games) > 1:
                missing_all = set.intersection(*(pair[0] for pair in teammate_games.values()))
                played_all = set.intersection(*(pair[1] for pair in teammate_games.values()))
                if missing_all:
                    split("simultaneous_teammate_absences", sorted(missing_all), sorted(played_all),
                          label="Same-team appearances with all listed unavailable teammates absent")
                    fields = {"minutes": "minutes", "fga": "field-goal attempts", "usage_pct": "usage",
                              "reb": "rebounds", "ast": "assists"}
                    columns = [field for field in fields if field in player_boxes]
                    grouped = [player_boxes.loc[player_boxes.game_id.isin(group)] for group in (missing_all, played_all)]
                    stats = [{column: _value(pd.to_numeric(group[column], errors="coerce").mean()) for column in columns}
                             for group in grouped]
                    lines = [f'{fields[field]} {stats[0][field]:.1f} vs {stats[1][field]:.1f}' for field in columns
                             if stats[0][field] is not None and stats[1][field] is not None]
                    if lines:
                        evidence.add("simultaneous_teammate_workload", "Observed workload with simultaneous absences",
                                     f'{len(grouped[0])} all-absent vs {len(grouped[1])} all-playing appearances. '
                                     + ", ".join(lines) + ".",
                                     method="Exact verified participation groups on the current team, descriptive comparison",
                                     status="descriptive", observations=[
                                         {**row, "kind": "player_box_metrics"} for group in grouped
                                         for row in group.reindex(columns=["game_id", "game_date", "revision", "source",
                                                                           *columns]).to_dict("records")],
                                     summary={"sample_size": len(grouped[0]), "comparison_size": len(grouped[1]),
                                              "absent_means": stats[0], "available_means": stats[1]})
        return patterns

    def player(self, game, player, condition, *, model=None, team_forecast=None, quote=None):
        """Build historical claims and model context for one player condition."""
        self._match_cutoff(game)
        pid, tid = int(player["player_id"]), int(player["team_id"])
        if tid not in (game["home_team_id"], game["away_team_id"]):
            raise ValueError("Player team must participate in this game")
        stat = condition.get("stat", condition.get("target"))
        line = condition.get("threshold", condition.get("line"))
        op = condition.get("operator", condition.get("direction", ">"))
        canonical = SlateLeg(str(game["game_id"]), "player_prop", stat=stat, operator=op,
                             threshold=line, player_id=pid, team_id=tid).to_dict()
        team_forecast = self._team_forecast_at_cutoff(team_forecast)
        evidence = _Evidence(game, pid, canonical, self.cutoff, self.recorded_at)
        history = self._person(pid)
        known = history.loc[~history.game_id.eq(str(game["game_id"]))] if not history.empty else history
        rows = _condition_history(known, canonical, "player_box")
        by_id = {row["game_id"]: row for row in rows}
        career = evidence.sample("career", "Verified career sample", rows)
        windows = [evidence.sample(f"last_{n}", f"Last {n} appearances",
                                   [by_id[str(gid)] for gid in known.game_id.tail(n) if str(gid) in by_id] if not known.empty else [])
                   for n in WINDOWS]
        if not known.empty and "season" in known:
            season = str(game["season"])
            preceding = int(season[:4]) - 1
            for key, season_id in (("current_season", season), ("previous_season", f"{preceding}-{(preceding + 1) % 100:02d}")):
                ids = known.loc[known.season.eq(season_id), "game_id"]
                evidence.sample(key, key.replace("_", " ").title(), [by_id[str(gid)] for gid in ids if str(gid) in by_id])
        available = self._availability(game)
        lineups = self._pregame_lineup(game)
        patterns = self._player_patterns(game, player, known, rows, available, evidence)
        baseline = career["summary"].get("hit_rate")
        supporting, contradicting = [], []
        for claim in [*windows, *patterns]:
            summary = claim["summary"]
            if baseline is None or not summary["sample_size"]:
                continue
            if summary["sample_size"] < MIN_SPLIT:
                contradicting.append(evidence.add(f'thin:{claim["key"]}', "Limited historical sample",
                    f'{claim["label"]} has only {summary["sample_size"]} comparable appearances.',
                    method="Predefined minimum sample rule", status="qualification",
                    observations=[evidence.observations[ref] for ref in claim["observations"]],
                    summary={"sample_size": summary["sample_size"]}))
                continue
            rate = summary["hit_rate"]
            if abs(rate - baseline) >= .05:
                (supporting if rate > baseline else contradicting).append(claim)
        opp = game["away_team_id"] if tid == game["home_team_id"] else game["home_team_id"]
        game_context = self._team_context(game, evidence)
        advanced = self._advanced(pid, opp, evidence)
        comparable_roles = self._comparable_roles(pid, opp, stat, evidence)
        tracking = [field for field in TRACKING if field in known and known[field].notna().any()]
        box_columns = [stat for stat in (*PLAYERS_STATS, *tracking) if stat in known]
        recent = known.tail(10)
        observed_box = {stat: _value(pd.to_numeric(recent[stat], errors="coerce").mean()) for stat in box_columns}
        recent_boxes = [{key: _value(value) for key, value in row.items()} | {"kind": "player_box_metrics"}
                        for row in recent.reindex(columns=["game_id", "game_date", "revision", "source", *box_columns])
                        .to_dict("records")]
        if observed_box.get("minutes") is not None:
            evidence.add("recent_workload", "Observed recent workload",
                         f'The player averaged {observed_box["minutes"]:.1f} minutes in the recent box sample.',
                         method="Mean of known values in up to ten verified appearances", status="observed",
                         observations=recent_boxes, summary={"sample_size": len(recent_boxes), "means": observed_box})
        if team_forecast and team_forecast.get("total") is not None:
            evidence.add("team_scoring_model", "Projected scoring environment",
                         f'The saved team model projects {team_forecast["total"]:.1f} total points.',
                         method="Saved pregame score distribution", status=team_forecast.get("validation_status", "experimental"),
                         observations=[{"kind": "model_estimate", "game_id": str(game["game_id"]), **team_forecast}],
                         summary={"projection": team_forecast["total"], "sampling": "team score model"})
        context = {"teams": game_context, "official_availability": available, "pregame_lineup": lineups,
                   "saved_player_inputs": player.get("context", player.get("context_features", {})),
                   "recent_observed_box": observed_box, "observed_advanced": advanced,
                   "comparable_roles": comparable_roles, "game_environment_estimate": team_forecast}
        if not self.features.empty and {"game_id", "player_id"} <= set(self.features):
            visible = self.features.loc[self.features.game_id.eq(str(game["game_id"])) & self.features.player_id.eq(pid)]
            if not visible.empty:
                snapshot = visible.sort_values("cutoff_at", kind="stable").iloc[-1]
                selected = ("estimated_venue_distance_km", "venue_time_zone_change_hours", "player_minutes_past_7d",
                            "player_days_since_previous_game", "team_days_since_previous_game", "team_back_to_back",
                            "pregame_lineup_status", "pregame_expected_starter", "current_team_change_minutes_5_vs_prior_5",
                            "current_team_change_fga_5_vs_prior_5", "current_team_change_usage_pct_5_vs_prior_5")
                context["saved_game_features"] = {key: _value(snapshot[key]) for key in selected if key in snapshot}
                context["features_cutoff_at"] = _value(snapshot["cutoff_at"])
        if available:
            evidence.add("official_reports", "Official availability reports",
                         f'Saved reports provide {len(available)} observations across {len({r["team_id"] for r in available})} teams.',
                         method="Most recent report available for each team at cutoff",
                         observations=available, status="observed", summary={"sample_size": len(available)})
        adverse = [row for row in available if row["player_id"] == pid and row["availability"] in {
            "out", "confirmed_unavailable", "uncertain", "questionable", "doubtful", "probable"}]
        if adverse:
            contradicting.append(evidence.add("player_availability", "Player availability uncertainty",
                "The latest eligible injury report gives this player an unresolved or adverse designation.",
                method="Timestamped availability from the stored provider report", observations=adverse,
                status="observed", summary={"sample_size": len(adverse)}))
        if lineups:
            lineup_counts = {kind: sum(item["status"] == kind for item in lineups)
                             for kind in ("confirmed", "projected", "stale")}
            evidence.add("lineup", "Pregame lineup evidence",
                         f'{lineup_counts["confirmed"]} confirmed, {lineup_counts["projected"]} projected and '
                         f'{lineup_counts["stale"]} stale starter entries.',
                         method="Timestamped confirmations and separately labeled archive-based projections",
                         observations=lineups, summary={"sample_size": len(lineups), **lineup_counts},
                         status="observed_or_reported" if lineup_counts["confirmed"] else "historical_estimate")
        model = model or {}
        projected = model.get("projection") or player.get("projections", {}).get(stat)
        minutes = player.get("minutes_source")
        assessment = {"estimate": model, "probability": model.get("probability"), "projection": projected, "minutes": minutes,
                      "prediction_interval": model.get("prediction_interval"),
                      "validation_status": model.get("validation_status", "unverified"),
                      "quote": quote, "conditional_on_participation": True}
        from src.phase45.claims import opportunity_claims

        expected_minutes = minutes.get("expected") if isinstance(minutes, dict) else None
        context["on_court_opportunities"] = opportunity_claims(self.on_court_opportunities, game, player,
                                                             canonical, evidence, expected_minutes)
        gaps = [f"Verified {field.replace('_', ' ')} tracking is unavailable." for field in TRACKING if field not in tracking]
        if not available:
            gaps.append("No timestamped injury report was available for this matchup.")
        if not any(item["status"] in {"confirmed", "projected"} for item in lineups):
            gaps.append("No confirmed or projected lineup was available at the cutoff.")
        gaps.append("Future individual defensive assignments are unconfirmed.")
        if not rows:
            gaps.append("There are no comparable recorded appearances with this statistic.")
        if not contradicting:
            contradicting.append(evidence.add("participation", "Conditional projection",
                 "The statistical probability assumes the player participates. Future playing time and game environment are uncertain.",
                 method="Forecast scope", status="qualification"))
        person = {key: _value(player.get(key)) for key in ("player_id", "player_name", "team_id", "team", "opponent")}
        return evidence.result(game=game, player=person, condition=canonical, context=context,
                               model=assessment, gaps=gaps, supporting=supporting, contradicting=contradicting)

    def leg(self, game, leg, *, player=None, model=None, team_forecast=None, quote=None):
        """Provide traceable context for one recorded player or team condition."""
        canonical = SlateLeg.parse(leg).to_dict()
        if canonical["game_id"] != str(game["game_id"]):
            raise ValueError("A research condition must match its saved game")
        if canonical["market_type"] == "player_prop":
            if player is not None and (int(player["player_id"]) != canonical["player_id"] or
                                       canonical["team_id"] is not None and int(player["team_id"]) != canonical["team_id"]):
                raise ValueError("Research player does not match the saved condition")
            return self.player(game, player or {"player_id": canonical["player_id"], "team_id": canonical["team_id"]},
                               canonical, model=model, team_forecast=team_forecast, quote=quote)
        self._match_cutoff(game)
        evidence = _Evidence(game, None, canonical, self.cutoff, self.recorded_at)
        team_id = canonical.get("team_id") or game["home_team_id"]
        kind = canonical["market_type"]
        history = self.team_samples
        if not history.empty:
            sample = history.loc[history.team_id.eq(team_id) & ~history.game_id.eq(str(game["game_id"]))].tail(20).copy()
            sample["value"] = (sample.pts + sample.pts_allowed if kind == "game_total" else sample.pts if kind == "team_total"
                               else sample.pts - sample.pts_allowed)
            evidence.sample("last_20_team_games", "Last 20 verified games for the selected team",
                            _condition_history(sample, canonical, "team_box"))
        context = {"teams": self._team_context(game, evidence), "game_environment_estimate": self._team_forecast_at_cutoff(team_forecast),
                   "official_availability": self._availability(game)}
        caution = evidence.add("game_environment", "Game environment uncertainty",
                               "Pace, overtime and scoring margins remain uncertain before tipoff.",
                               method="Forecast scope", status="qualification")
        return evidence.result(game=game, player=None, condition=canonical, context=context,
                               model={"estimate": model, "probability": (model or {}).get("probability"), "quote": quote,
                                      "validation_status": (model or {}).get("validation_status", "experimental")},
                               gaps=[], contradicting=[caution])
