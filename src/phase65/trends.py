"""Deterministic player research from point-in-time NBA boxes and verified period labels."""

import argparse
from collections import Counter, defaultdict
from functools import cached_property, lru_cache
import json
from math import isfinite, log
from numbers import Real
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

from src.phase1.config import season_for
from src.phase1.features import EASTERN, LEGACY_FINAL_HOUR
from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.targets import OPERATORS, STATS, target_value
from src.phase3.dataset import published_history, regular_box_coordinates
from src.phase3.deployment import paired_day_bootstrap
from src.phase43.context import _clock, _interval, _serializable
from src.phase61.periods import PERIODS, verified_outcomes


VERSION = "phase65-historical-trends-v1"
ZONE = "America/Chicago"
WINDOWS = (5, 10, 15, 20)
MIN_DISCOVERY = 12
MIN_VALIDATION = 6
PERIOD_ALIASES = {None: "full_game", "": "full_game", "full": "full_game", "game": "full_game",
                  "full_game": "full_game", "first_quarter": "q1", "first_half": "h1"}
THRESHOLD_ALIASES = {"over": ">", "under": "<", "at_least": ">=", "at_most": "<=", "≥": ">=", "≤": "<="}
WORKLOAD = {"minutes": "full_game_minutes", "usage_pct": "verified_box_usage_percent", "fga": "field_goal_attempts",
            "fta": "free_throw_attempts", "opportunity_fga": "verified_period_field_goal_attempts",
            "opportunity_fta": "verified_period_free_throw_attempts"}
STREAKS = (("under", 1), ("under", 2), ("over", 1), ("over", 2))
BENCHMARK_LINES = {"full_game": {"pts": 20, "reb": 5, "ast": 3, "fg3m": 2, "pts_reb_ast": 28},
                   "q1": {"pts": 5, "reb": 2, "ast": 1, "fg3m": 1, "pts_reb_ast": 8},
                   "h1": {"pts": 10, "reb": 4, "ast": 2, "fg3m": 1, "pts_reb_ast": 15}}
BOX_FIELDS = ("game_id", "game_date", "season", "player_id", "team_id", "opponent_id", "home", "neutral_site",
              "started", "played", "revision", "source", "retrieved_at", "published_at", "completed_at", "observed_at",
              "usage_pct", *(dict.fromkeys(field for fields in STATS.values() for field in fields)))
PERIOD_FIELDS = ("subject_id", "period", "market", "game_id", "actual", "box_revision", "event_revision", "source_kind",
                 "available_at", "opportunity_fga", "opportunity_fta")


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _day(value):
    return str(value)[:10]


@lru_cache(maxsize=1024)
def _midnight(day):
    return pd.Timestamp(day).tz_localize(ZONE).tz_convert("UTC")


def _season_day(as_of, supplied=None):
    return pd.Timestamp(supplied).date() if supplied else as_of.tz_convert(ZONE).date()


def _condition(leg):
    period = leg.get("period")
    period = PERIOD_ALIASES.get(period, period)
    stat = leg.get("stat") or leg.get("statistic") or leg.get("market")
    op = leg.get("operator") or leg.get("direction") or ">="
    op = THRESHOLD_ALIASES.get(op, op)
    line = leg.get("threshold", leg.get("line"))
    player = leg.get("player_id", leg.get("subject_id"))
    if player is None or stat not in STATS or op not in OPERATORS or not _number(line) or line < 0:
        raise ValueError("Provide one numeric player market, operator and threshold")
    if period not in (*PERIODS, "full_game"):
        raise ValueError("Unsupported player research period")
    return {"player_id": int(player), "stat": stat, "period": period, "operator": op, "threshold": float(line)}


def _outcome(value, condition):
    line, operator = condition["threshold"], condition["operator"]
    if value == line and operator in {">", "<"}:
        return "push"
    return "hit" if OPERATORS[operator](value, line) else "miss"


def _mean(items):
    numbers = [value for value in items if _number(value)]
    return sum(numbers) / len(numbers) if numbers else None


def _summary(entries):
    hits = sum(row["outcome"] == "hit" for row in entries)
    misses = sum(row["outcome"] == "miss" for row in entries)
    n = hits + misses
    return {"n": n, "hits": hits, "misses": misses, "rate": hits / n if n else None,
            "mean": _mean(row["value"] for row in entries), "pushes": len(entries) - n, "appearances": len(entries),
            "date_range": [entries[0]["game_date"], entries[-1]["game_date"]] if entries else None,
            "game_ids": [row["game_id"] for row in entries], "interval_95": _interval(hits, n),
            "sample_status": "available" if n >= MIN_DISCOVERY else "small_sample" if n else "unavailable"}


def _asof_before(entry, bound):
    clocks = (entry["available_at"], *entry.get("qualification_clocks", ()))
    return all(clock and timestamp(clock) < bound for clock in clocks)


def _validation(selected, other, boundary):
    if boundary is None:
        return {"status": "insufficient_history"}
    holdout_clock = _midnight(boundary)
    discoveries = [[row for row in group if row["game_date"] < boundary and _asof_before(row, holdout_clock)]
                   for group in (selected, other)]
    holdouts = [[row for row in group if row["game_date"] >= boundary] for group in (selected, other)]

    def result(groups, min_games):
        counts = []
        for group in groups:
            hits = sum(row["outcome"] == "hit" for row in group)
            total = sum(row["outcome"] != "push" for row in group)
            counts.append({"n": total, "hits": hits, "rate": hits / total if total else None})
        left, right = counts
        delta = left["rate"] - right["rate"] if None not in (left["rate"], right["rate"]) else None
        p_value = None
        if min(left["n"], right["n"]) >= min_games:
            p_value = float(fisher_exact([[item["hits"], item["n"] - item["hits"]] for item in counts]).pvalue)
        return {"cohort": left, "other": right, "rate_difference": delta, "p_value": p_value}

    discovery, holdout = result(discoveries, MIN_DISCOVERY), result(holdouts, MIN_VALIDATION)
    return {"holdout_start": boundary, "discovery": discovery, "holdout": holdout,
            "status": "eligible" if discovery["p_value"] is not None and holdout["p_value"] is not None else "insufficient_history"}


def _adjust(reports):
    # Keep the fixed requested family in the correction even when some splits lack support.
    tests = [item["validation"] for item in reports if item.get("validation")]
    for side in ("discovery", "holdout"):
        eligible = [test[side] for test in tests if test.get(side, {}).get("p_value") is not None]
        floor = 0.0
        for rank, sample in enumerate(sorted(eligible, key=lambda item: item["p_value"])):
            floor = max(floor, min(1.0, (len(tests) - rank) * sample["p_value"]))
            sample["holm_p_value"] = floor
    for test in tests:
        if test["status"] != "eligible":
            continue
        discovery, holdout = test["discovery"], test["holdout"]
        repeated = (discovery["holm_p_value"] <= .05 and holdout["holm_p_value"] <= .05
                    and discovery["rate_difference"] * holdout["rate_difference"] > 0)
        test["status"] = "repeated_in_held_out_archive" if repeated else "no_held_out_confirmation"
    return len(tests)


def _transitions(timeline, line):
    """Retain actual adjacent appearances. A missing value or exact line breaks a streak."""
    grouped = {key: ([], []) for key in STREAKS}
    for index, following in enumerate(timeline):
        if following["value"] is None:
            continue
        for direction, size in STREAKS:
            prior = timeline[max(0, index - size):index]
            if len(prior) != size or any(row["value"] is None or row["value"] == line for row in prior):
                continue
            matched = all((row["value"] < line) if direction == "under" else (row["value"] > line) for row in prior)
            observation = {"following": following, "previous": prior}
            grouped[direction, size][0 if matched else 1].append(observation)
    return grouped


def _tag_transition(transition):
    entry = transition["following"]
    # A conditioning appearance has to have been visible before its successor.
    if not all(row["game_date"] < entry["game_date"] and _asof_before(row, _midnight(entry["game_date"]))
               for row in transition["previous"]):
        return None
    return entry | {"qualification_clocks": [row["available_at"] for row in transition["previous"]]}


def _compact(entry):
    return {key: entry[key] for key in ("game_id", "game_date", "value", "outcome")}


def _workload(entries):
    recent, earlier = entries[-5:], entries[-20:-5]
    output = {"recent_game_ids": [row["game_id"] for row in recent], "reference_game_ids": [row["game_id"] for row in earlier],
              "comparison": "Last five appearances versus up to 15 earlier, non-overlapping appearances", "metrics": {}}
    for field, description in WORKLOAD.items():
        observations = [[row[field] for row in cohort if _number(row.get(field))] for cohort in (recent, earlier)]
        now, prior = [(_mean(values), len(values)) for values in observations]
        if not now[1] and not prior[1]:
            continue
        output["metrics"][field] = {"measurement": description, "recent_mean": now[0], "recent_n": now[1],
                                    "reference_mean": prior[0], "reference_n": prior[1],
                                    "difference": now[0] - prior[0] if min(now[1], prior[1]) >= 3 else None}
    return output


class TrendEngine:
    """Share immutable results across the day's player and period research."""

    def __init__(self, view, as_of=None, *, period_results=None):
        self.view = view
        self.cutoff = timestamp(as_of or utc_now())
        self._period_results = period_results

    @cached_property
    def boxes(self):
        players, versions = regular_box_coordinates(self.view)
        history = published_history(self.view, self.cutoff, coordinates=(players.reindex(columns=BOX_FIELDS), versions))
        if history.empty:
            return history
        history["game_date"] = history.game_date.astype("string").str[:10]
        timestamps = [_clock(history, field) for field in ("retrieved_at", "published_at", "completed_at", "observed_at")]
        seed_receipt = ((pd.to_datetime(history.game_date, errors="coerce") + pd.Timedelta(days=1, hours=LEGACY_FINAL_HOUR))
                        .dt.tz_localize(EASTERN).dt.tz_convert("UTC"))
        if not versions.empty:
            received = versions.assign(received=_clock(versions, "retrieved_at")).groupby(["game_id", "revision"]).received.min()
            identities = pd.MultiIndex.from_frame(history[["game_id", "revision"]])
            timestamps.append(pd.Series(received.reindex(identities).array, index=history.index))
        history["available_at"] = pd.concat(timestamps, axis=1).max(axis=1).where(history.revision.ne("seed"), seed_receipt)
        return (history.loc[history.available_at.le(self.cutoff)].sort_values(["game_date", "game_id"], kind="stable")
                .drop_duplicates(["player_id", "game_id"], keep=False))

    @cached_property
    def appearances(self):
        if self.boxes.empty:
            return {}
        return self.boxes.groupby(self.boxes.player_id.where(self.boxes.played.eq(True))).indices

    @cached_property
    def period_table(self):
        labels = self._period_results
        if labels is None:
            labels, _ = verified_outcomes(self.view, at=self.cutoff, extended=True)
        if labels.empty:
            return pd.DataFrame(columns=PERIOD_FIELDS)
        return labels.loc[labels.market.isin(STATS) & _clock(labels, "available_at").le(self.cutoff)].reindex(columns=PERIOD_FIELDS)

    @cached_property
    def period_labels(self):
        if self.period_table.empty:
            return {}
        return self.period_table.groupby(["subject_id", "period", "market"], sort=False).indices

    @cached_property
    def rest(self):
        if self.boxes.empty:
            return {}
        days = self.boxes[["game_id", "game_date", "team_id"]].drop_duplicates()
        elapsed = pd.to_datetime(days.game_date).groupby(days.team_id).diff().dt.days
        return {(str(gid), int(team)): int(gap) - 1 for gid, team, gap in days.assign(gap=elapsed)[
            ["game_id", "team_id", "gap"]].itertuples(index=False, name=None) if pd.notna(gap) and gap > 0}

    @cached_property
    def participation(self):
        if self.boxes.empty:
            return {}
        return {(int(player), int(team), str(gid)): (bool(played), timestamp(available_at).isoformat())
                for (player, team, gid, played, available_at) in self.boxes[
                    ["player_id", "team_id", "game_id", "played", "available_at"]].itertuples(index=False, name=None)
                if pd.notna(played) and pd.notna(team)}

    def _timeline(self, condition, leg):
        player, period, stat = (condition[key] for key in ("player_id", "period", "stat"))
        period_labels = None
        if period != "full_game":
            labels = self.period_labels.get((player, period, stat))
            period_labels = ({str(row["game_id"]): row for row in rows(self.period_table.iloc[labels].drop_duplicates("game_id", keep=False))}
                             if labels is not None else {})
        reference_day = _season_day(self.cutoff, leg.get("game_date"))
        current, previous = season_for(reference_day), season_for(reference_day.replace(year=reference_day.year - 1, day=1))
        cutoff = min(self.cutoff, timestamp(leg["cutoff_at"])) if leg.get("cutoff_at") else self.cutoff
        boundary = min(_day(reference_day), str(cutoff.tz_convert(ZONE).date()))
        result = []
        for entry in rows(self.boxes.iloc[self.appearances.get(player, [])]):
            gid, date = str(entry["game_id"]), _day(entry["game_date"])
            known = timestamp(entry["available_at"])
            season = entry.get("season") or season_for(pd.Timestamp(date).date())
            if (date >= boundary or known > cutoff or season not in {current, previous}
                    or gid == str(leg.get("game_id"))):
                continue
            period_row = (period_labels or {}).get(gid)
            if period_labels is None:
                value = target_value(stat, entry)
            elif (period_row and period_row.get("box_revision") == entry.get("revision")
                  and timestamp(period_row["available_at"]) <= cutoff):
                value = period_row.get("actual")
                known = max(known, timestamp(period_row["available_at"]))
            else:
                value, period_row = None, None
            team = entry.get("team_id")
            result.append({"game_id": gid, "game_date": date, "season": season,
                           "value": float(value) if _number(value) else None,
                           "outcome": _outcome(value, condition) if _number(value) else None,
                           "team_id": team, "opponent_id": entry.get("opponent_id"),
                           "home": entry.get("home") if entry.get("neutral_site") is not True else None,
                           "started": entry.get("started"), "rest_days": self.rest.get((gid, team)),
                           "available_at": known.isoformat(), "revision": entry.get("revision"),
                           "source": (period_row or {}).get("source_kind") or entry.get("source") or "verified_local_box",
                           "event_revision": (period_row or {}).get("event_revision"),
                           **{key: (period_row or {}).get(key, entry.get(key)) for key in WORKLOAD}})
        return result, current, previous, cutoff

    def history(self, leg):
        """Return exact-market game logs, with source clocks, for the report."""
        timeline, *_ = self._timeline(_condition(leg), leg)
        return _serializable([row for row in timeline if row["value"] is not None])

    def research(self, leg):
        condition = _condition(leg)
        timeline, current, previous, cutoff = self._timeline(condition, leg)
        logs = [row for row in timeline if row["value"] is not None]
        baseline = _summary(logs)
        dates = sorted({row["game_date"] for row in logs})
        boundary = dates[3 * len(dates) // 4] if len(dates) >= 4 else None
        result = {"version": VERSION, "condition": condition, "cutoff_at": cutoff.isoformat(), "baseline": baseline,
                  "status": "descriptive_only" if logs else "unavailable", "seasons": [current, previous],
                  "missing_games": [{"game_id": row["game_id"], "game_date": row["game_date"]}
                                    for row in timeline if row["value"] is None],
                  "logs": logs, "splits": [], "transitions": [], "workload": _workload(timeline), "external_requests": 0,
                  "transition_rule": "Each transition uses adjacent verified player appearances. Equal values at the line and missing markets "
                                     "interrupt the streak. A two-game streak may also qualify for the one-game cohort.",
                  "validation_note": "Earlier verified receipts only. Historical starts and appearances come from final boxes. "
                                     "Holm adjustment applies within this fixed report family. Historical associations do not alter the forecast "
                                     "or establish predictive skill."}

        def add(key, label, sample, other=None):
            summary = _summary(sample)
            difference = (summary["rate"] - baseline["rate"] if None not in (summary["rate"], baseline["rate"]) else None)
            result["splits"].append({"key": key, "label": label, **summary, "baseline_rate": baseline["rate"],
                                     "difference_from_baseline": difference,
                                     "validation": _validation(sample, other, boundary) if other is not None else None})

        def split(key, label, field, values, match=lambda value: bool(value)):
            known = [row for row in logs if row[field] in values]
            add(key, label, [row for row in known if match(row[field])], [row for row in known if not match(row[field])])

        for key, season in (("season", current), ("previous_season", previous)):
            add(key, f"{season} regular season", [row for row in logs if row["season"] == season])
        for count in WINDOWS:
            sampled = timeline[-count:]
            add(f"last_{count}", f"Last {count} appearances", [row for row in sampled if row["value"] is not None])
        split("home", "Home", "home", (True, False))
        split("away", "Away", "home", (True, False), lambda value: not value)
        split("starter", "Started", "started", (True, False))
        split("bench", "Off the bench", "started", (True, False), lambda value: not value)
        for key, label, check in (("back_to_back", "Back-to-back team games", lambda value: value == 0),
                                  ("rest_one_day", "One full rest day", lambda value: value == 1),
                                  ("rest_two_days", "Two full rest days", lambda value: value == 2),
                                  ("rest_three_plus", "Three or more full rest days", lambda value: value >= 3)):
            known = [row for row in logs if row["rest_days"] is not None]
            add(key, label, [row for row in known if check(row["rest_days"])], [row for row in known if not check(row["rest_days"])])
        if leg.get("opponent_id") is not None:
            opponent = int(leg["opponent_id"])
            split("same_opponent", f"Against opponent {opponent}", "opponent_id",
                  {row["opponent_id"] for row in logs if row["opponent_id"] is not None}, lambda value: value == opponent)
        criteria = {key: leg[key] for key in ("home", "started", "rest_days") if leg.get(key) is not None}
        if len(criteria) >= 2:
            known = [row for row in logs if all(row.get(key) is not None for key in criteria)]
            matches = lambda row: all(row[key] == value for key, value in criteria.items())
            add("comparable_matchups", "Comparable venue, role and rest", [row for row in known if matches(row)],
                [row for row in known if not matches(row)])
            result["splits"][-1]["criteria"] = criteria
        requested = leg.get("teammate_ids") or leg.get("confirmed_unavailable_teammate_ids") or ()
        ids = tuple(dict.fromkeys(int(item) for item in requested if item is not None and int(item) != condition["player_id"]))
        for teammate in ids:
            played, absent = [], []
            for row in logs:
                if leg.get("team_id") is not None and row["team_id"] != int(leg["team_id"]):
                    continue
                status = self.participation.get((teammate, row["team_id"], row["game_id"]))
                if status is not None and timestamp(status[1]) <= cutoff:
                    (played if status[0] else absent).append(row | {"qualification_clocks": [status[1]]})
            add(f"without_teammate:{teammate}", f"When teammate {teammate} did not appear", absent, played)
        for (direction, size), (matched, other) in _transitions(timeline, condition["threshold"]).items():
            observed = [entry["following"] for entry in matched]
            useful = lambda entries: [test for entry in entries if (test := _tag_transition(entry)) is not None]
            summary = _summary(observed)
            difference = (summary["rate"] - baseline["rate"] if None not in (summary["rate"], baseline["rate"]) else None)
            label = f"Following one {direction}" if size == 1 else f"Following two consecutive {direction}s"
            result["transitions"].append({"key": f"after_{size}_{direction}", "label": label,
                **summary, "baseline_rate": baseline["rate"], "difference_from_baseline": difference,
                "validation": _validation(useful(matched), useful(other), boundary),
                "logs": [{"previous": [_compact(row) for row in entry["previous"]], "following": _compact(entry["following"])}
                         for entry in matched]})
        result["multiplicity_family"] = _adjust([*result["splits"], *result["transitions"]])
        return _serializable(result)


def _backtest_timeline(timeline, condition, holdout_from):
    observations = []
    transitions = _transitions(timeline, condition["threshold"])
    previous = [(row["game_date"], timestamp(row["available_at"]), row["outcome"] == "hit")
                for row in timeline if row["outcome"] in {"hit", "miss"}]
    for (direction, size), (matched, _) in transitions.items():
        valid = [value for entry in matched if (value := _tag_transition(entry)) is not None]
        cohort = [(row["game_date"], max(timestamp(item) for item in (row["available_at"], *row["qualification_clocks"])),
                   row["outcome"] == "hit") for row in valid if row["outcome"] != "push"]
        for entry in valid:
            if entry["game_date"] < holdout_from or entry["outcome"] == "push":
                continue
            bound = _midnight(entry["game_date"])
            dated = [hit for day, ready, hit in previous if day < entry["game_date"] and ready < bound]
            neighbors = [hit for day, ready, hit in cohort if day < entry["game_date"] and ready < bound]
            if len(dated) < 12 or len(neighbors) < 5:
                continue
            baseline = (sum(dated) + .5) / (len(dated) + 1)
            forecast = (sum(neighbors) + 10 * baseline) / (len(neighbors) + 10)
            observations.append({"day": entry["game_date"], "game_id": entry["game_id"],
                                 "outcome": int(entry["outcome"] == "hit"), "baseline": baseline, "candidate": forecast,
                                 "key": f"after_{size}_{direction}", "prior_rows": len(dated), "prior_cohort": len(neighbors)})
    return observations


def _scores(entries):
    size = len(entries)
    if not size:
        return {"n": 0}

    def log_loss(probability, actual):
        return -log(probability if actual else 1 - probability)

    differences = [(row["candidate"] - row["outcome"]) ** 2 - (row["baseline"] - row["outcome"]) ** 2 for row in entries]
    interval = paired_day_bootstrap([row["day"] for row in entries], differences, samples=999)
    result = {"n": size, "games": len({row["game_id"] for row in entries}), "dates": len({row["day"] for row in entries}),
              "observed_hit_rate": sum(row["outcome"] for row in entries) / size,
              "paired_brier_difference": sum(differences) / size,
              "paired_day_interval_95": {"lower": interval["lower"], "upper": interval["upper"]},
              "fraction_of_dates_with_higher_candidate_brier": interval["win_fraction"]}
    for field in ("baseline", "candidate"):
        result[field] = {"brier": sum((row[field] - row["outcome"]) ** 2 for row in entries) / size,
                         "log_loss": sum(log_loss(row[field], row["outcome"]) for row in entries) / size}
    return result


def backtest(view, *, as_of=None, holdout_from="2026-11-01"):
    """Score fixed transitions only on dates and receipts the historical forecast could see."""
    engine = TrendEngine(view, as_of)
    holdout_from = str(pd.Timestamp(holdout_from).date())
    observations = defaultdict(list)
    splits = defaultdict(Counter)
    for period, lines in BENCHMARK_LINES.items():
        for stat, threshold in lines.items():
            subjects = engine.appearances if period == "full_game" else (
                player for player, observed_period, observed_stat in engine.period_labels if (observed_period, observed_stat) == (period, stat))
            for player in subjects:
                leg = {"player_id": player, "stat": stat, "period": period, "operator": ">=", "threshold": threshold}
                timeline, *_ = engine._timeline(leg, leg)
                if not any(row["game_date"] >= holdout_from and row["value"] is not None for row in timeline):
                    continue
                splits[period, stat]["players"] += 1
                splits[period, stat]["usable_logs"] += sum(row["value"] is not None for row in timeline)
                splits[period, stat]["missing_logs"] += sum(row["value"] is None for row in timeline)
                for entry in _backtest_timeline(timeline, leg, holdout_from):
                    observations[period, stat, entry["key"]].append(entry)
    return _serializable({"recipe": VERSION, "as_of": engine.cutoff.isoformat(), "holdout_from": holdout_from,
                         "external_requests": 0, "status": "descriptive_only",
                         "method": "Predeclared lines and transitions. At each Central midnight, fit only earlier dates and already observed "
                                   "final receipts. Compare the unconditional player's frequency with a shrunk streak-group frequency on twin outcomes.",
                         "limitations": ["Benchmark measurements can overlap when one outcome meets several rules. Reported intervals are "
                                         "descriptive date-block intervals. They do not certify prospective skill across the tested family.",
                                         "The same rollout season and its preceding regular season constitute the observation window. Later box corrections "
                                         "may exclude an older observation through its receipt clock. Missing period receipts are never backdated."],
                         "coverage": {f"{period}:{stat}": dict(values) for (period, stat), values in splits.items()},
                         "markets": {f"{period}:{stat}:{rule}": _scores(values) for (period, stat, rule), values in sorted(observations.items())},
                         "aggregates": {period: _scores([value for key, rows_ in observations.items() if key[0] == period for value in rows_])
                                        for period in BENCHMARK_LINES}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--as-of")
    parser.add_argument("--holdout-from", default="2026-11-01")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = backtest(ParquetStore(args.root).view(), as_of=args.as_of, holdout_from=args.holdout_from)
    atomic_bytes(args.output, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(report["aggregates"]))


if __name__ == "__main__":
    main()
