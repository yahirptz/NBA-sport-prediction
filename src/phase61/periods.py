"""Verified period distributions and pregame shadow comparisons for NBA research."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import re
from unicodedata import normalize

import numpy as np
import pandas as pd

from src.phase1.pipeline import current_rosters, rows
from src.phase1.storage import ParquetStore, atomic_bytes, job_lock, timestamp, utc_now
from src.phase3.deployment import PromotionPolicy
from src.phase42.advanced import read_advanced
from src.phase42.ledger import _score
from src.phase44.audit import _paired_brier
from src.phase5.settlement import _outcomes, _visible, _void_reason
from src.phase53.settlement import _periods


PERIODS = {"q1": (1,), "q2": (2,), "q3": (3,), "q4": (4,), "h1": (1, 2), "h2": (3, 4)}
PLAYER_MARKETS = ("pts", "reb", "ast")
MARKETS = (*PLAYER_MARKETS, "team_total", "game_total")
LINES = {
    1: {"pts": 5, "reb": 2, "ast": 1, "team_total": 28, "game_total": 55},
    2: {"pts": 10, "reb": 4, "ast": 2, "team_total": 56, "game_total": 110},
}
MODEL_VERSION = "phase61-period-empirical-v1"
PRIOR_WEIGHT = 12
MIN_SUBJECT = 5
MIN_POOL = 50
MIN_FIT_DAYS = 10
ASSIST = re.compile(r"\((?P<name>[^()]+?)\s+(?P<number>[1-9]\d*)\s+AST\)", re.I)
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
POLICY = PromotionPolicy()


def _count(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and value >= 0 and value == int(value)


def _name(value):
    plain = "".join(char for char in normalize("NFKD", value.casefold()) if char.isascii())
    return tuple(re.findall(r"[a-z0-9]+", plain))


def _player_names(players):
    aliases = defaultdict(set)
    for player in players:
        parts = _name(player.get("player_name") or "")
        if not parts:
            continue
        base = parts[:-1] if parts[-1] in SUFFIXES and len(parts) > 1 else parts
        forms = {parts, base, base[-1:]}
        if len(base) > 1:
            forms |= {base[1:], (base[0][0], *base[1:])}
            if base != parts:
                forms.add(parts[1:])
        for form in forms:
            aliases[player["team_id"], form].add(player["player_id"])
    return aliases


def _resolve_assists(events, players):
    """Use only explicit assist credits that identify one teammate in the final box."""
    names = _player_names(players)
    teams = {row["player_id"]: row["team_id"] for row in players}
    running = Counter()
    for event in events:
        if not (event.get("is_field_goal") is True and event.get("made") is True):
            continue
        claimed = list(ASSIST.finditer(event.get("description") or ""))
        if len(claimed) > 1:
            return False
        identity = event.get("assisted_by")
        team = event.get("team_id")
        if claimed:
            mention, = claimed
            candidates = names[team, _name(mention["name"])]
            if identity is None and len(candidates) == 1:
                identity = next(iter(candidates))
            if identity is None or candidates and identity not in candidates:
                return False
            if int(mention["number"]) != running[identity] + 1:
                return False
        if identity is not None:
            if teams.get(identity) != team or identity == event.get("player_id"):
                return False
            event["assisted_by"] = identity
            running[identity] += 1
    return True


def _player_market(players, reconstructed, field):
    _, active, parts = reconstructed
    official = {row["player_id"]: row.get(field) for row in players}
    if len(official) != len(players) or not all(map(_count, official.values())):
        return False
    observed = Counter()
    for period in parts:
        for identity, record in active[period].items():
            if record[field]:
                observed[identity] += record[field]
    return observed == Counter({identity: int(amount) for identity, amount in official.items() if amount})


def game_period_outcomes(game, version, boxes, events, *, extended=False):
    """Reconcile final points and each player category independently against official boxes."""
    if (game.get("status") != "final" or not events or not boxes.get("teams")
            or any(not _count(row.get("event_id")) for row in events)):
        return [], None
    try:
        terminal_at = timestamp(game.get("completed_at") or game["tipoff_at"])
        box_at, event_at = timestamp(version["retrieved_at"]), timestamp(events[0]["retrieved_at"])
        if min(box_at, event_at) < terminal_at:
            return [], None
        final = _score(boxes["teams"], game)
    except (KeyError, ValueError, TypeError):
        return [], None
    if final is None:
        return [], None
    people = [row for row in boxes.get("players", ()) if row.get("played") is True]
    events = sorted((dict(row) for row in events), key=lambda row: row["event_id"])
    reliable_assists = _resolve_assists(events, people)
    reconstructed = _periods(events, final, game)
    if reconstructed is None:
        return [], None
    scores, active, _ = reconstructed
    modes = [field for field in PLAYER_MARKETS if people and (field != "ast" or reliable_assists)
             and _player_market(people, reconstructed, field)]
    if extended and people and _player_market(people, reconstructed, "fg3m"):
        modes.append("fg3m")
    if extended and all(field in modes for field in PLAYER_MARKETS):
        modes.append("pts_reb_ast")
    pace_fields = {"fga": 1, "fta": .44, "oreb": -1, "tov": 1}
    has_pace = extended and people and all(_player_market(people, reconstructed, field) for field in pace_fields)
    opportunity_fields = ({field for field in ("fga", "fta") if _player_market(people, reconstructed, field)}
                          if extended and people else set())
    common = {"game_id": game["game_id"], "game_date": game["game_date"],
              "home_team_id": game["home_team_id"], "away_team_id": game["away_team_id"],
              "available_at": max(box_at, event_at).isoformat(), "source_kind": events[0]["source_kind"],
              "event_revision": events[0]["revision"], "box_revision": version["revision"]}
    values = []
    for period, quarters in PERIODS.items():
        scored = []
        for side in ("home", "away"):
            team = game[f"{side}_team_id"]
            count = sum(scores[quarter][team] for quarter in quarters)
            scored.append(count)
            possession_proxy = None
            if has_pace:
                possession_proxy = sum(active[quarter][row["player_id"]][field] * weight
                                       for quarter in quarters for field, weight in pace_fields.items()
                                       for row in people if row["team_id"] == team)
            info = {"period": period, "market": "team_total", "subject_id": team, "actual": count}
            values.append(common | info | ({"possessions_proxy": possession_proxy} if extended else {}))
        values.append(common | {"period": period, "market": "game_total", "subject_id": 0, "actual": sum(scored)})
        for field in modes:
            fields = PLAYER_MARKETS if field == "pts_reb_ast" else (field,)
            for row in people:
                player_id = row["player_id"]
                info = {"period": period, "market": field, "subject_id": player_id,
                        "actual": sum(active[quarter][player_id][stat] for quarter in quarters for stat in fields)}
                if extended:
                    team_ids = (game["home_team_id"], game["away_team_id"])
                    team = row["team_id"]
                    other = next((item for item in team_ids if item != team), None) if team in team_ids else None
                    info |= {"team_id": team, "opponent_id": other, "started": row.get("started")}
                    info.update({f"opportunity_{stat}": sum(active[quarter][player_id][stat] for quarter in quarters)
                                 if stat in opportunity_fields else None for stat in ("fga", "fta")})
                values.append(common | info)
    return values, modes


def verified_outcomes(view, *, at=None, game_ids=None, extended=False):
    """Use only committed regular-season play-by-play and box revisions."""
    at = timestamp(at or utc_now())
    event_rows = read_advanced(view, "events", cutoff=at)
    markets = (*PLAYER_MARKETS, "fg3m", "pts_reb_ast") if extended else PLAYER_MARKETS
    coverage = {"event_games": 0, "verified_games": 0, "player_market_games": dict.fromkeys(markets, 0),
                "sources": {}, "external_requests": 0}
    if event_rows.empty:
        return pd.DataFrame(), coverage
    selected = set(game_ids) if game_ids is not None else set(event_rows.game_id)
    selected = {game for game in selected if str(game).startswith("002")}
    event_rows = event_rows.loc[event_rows.game_id.isin(selected)]
    if event_rows.empty:
        return pd.DataFrame(), coverage
    coverage["event_games"] = event_rows.game_id.nunique()
    games = {row["game_id"]: row for row in _visible(view, "games", selected, at)}
    versions = {row["game_id"]: row for row in _visible(view, "box_versions", selected, at)}
    boxes, _ = _outcomes(view, versions, at, include_derived=False)
    columns = ["event_id", "period", "clock_seconds", "action_type", "sub_type", "description", "player_id", "team_id",
               "shot_value", "made", "free_throw", "is_field_goal", "assisted_by", "blocked_by", "steal_by", "retrieved_at",
               "source_kind", "revision"]
    accessible = event_rows.reindex(columns=["game_id", *columns])
    outcomes, sources = [], Counter()
    for game_id, events in accessible.groupby("game_id", sort=False):
        if game_id not in games or game_id not in versions:
            continue
        game_boxes = {kind: boxes.get(kind, {}).get(game_id, ()) for kind in ("players", "teams")}
        labels, usable = game_period_outcomes(games[game_id], versions[game_id], game_boxes, rows(events), extended=extended)
        if usable is not None:
            coverage["verified_games"] += 1
            sources[labels[0]["source_kind"]] += 1
            for market in usable:
                coverage["player_market_games"][market] += 1
            outcomes.extend(labels)
    coverage["sources"] = dict(sources)
    return pd.DataFrame(outcomes), coverage


@dataclass
class PeriodDistribution:
    pooled: np.ndarray
    personal: dict
    fit_days: int

    def estimate(self, subject, line, matchup=None):
        expected, probability = float(self.pooled.mean()), float((self.pooled >= line).mean())
        identities = matchup or (subject,)
        histories = [self.personal[identity] for identity in identities if identity in self.personal]
        centered, chance, trained = expected, probability, 0
        for history in histories:
            count = len(history)
            trained += count
            if count >= MIN_SUBJECT:
                weight = count / (count + PRIOR_WEIGHT) / len(identities)
                centered += weight * (float(history.mean()) - expected)
                chance += weight * (float((history >= line).mean()) - probability)
        return {"expected": centered, "probability": chance, "baseline_expected": expected,
                "baseline_probability": probability, "fit_rows": len(self.pooled), "fit_days": self.fit_days,
                "subject_history": trained}


def fit_periods(data):
    """Fit separate distributions for each exact context without full-game allocation."""
    if data.empty:
        return {}
    models = {}
    for (period, market), group in data.groupby(["period", "market"]):
        fit_days = group.game_date.nunique()
        if len(group) < MIN_POOL or fit_days < MIN_FIT_DAYS:
            continue
        personalized = group
        if market == "game_total":
            personalized = pd.concat([group.assign(subject_id=group.home_team_id),
                                      group.assign(subject_id=group.away_team_id)], ignore_index=True)
        histories = {int(subject): values.actual.to_numpy() for subject, values in personalized.groupby("subject_id")}
        models[period, market] = PeriodDistribution(group.actual.to_numpy(), histories, fit_days)
    return models


def _metrics(scores):
    if scores.empty:
        return {}
    actual = scores.actual.to_numpy()
    target = scores.outcome.to_numpy()
    observed = {"paired_rows": len(scores), "games": scores.game_id.nunique(), "dates": scores.game_date.nunique(),
                "observed_rate": float(target.mean())}
    base = _score_metrics(scores, actual, target, "baseline_")
    challenger = _score_metrics(scores, actual, target, "")
    observed |= {"baseline": base, "challenger": challenger}
    observed["baseline_deltas"] = {key: challenger[key] - base[key] for key in ("brier", "mae", "log_loss")}
    pairs = (({"game_date": day, "outcome": value, "probability": reference}, {"probability": predicted})
             for day, value, reference, predicted in scores[
                 ["game_date", "outcome", "baseline_probability", "probability"]].itertuples(index=False, name=None))
    observed["paired_brier"] = _paired_brier(pairs, replicates=POLICY.bootstrap_samples, seed=POLICY.seed)
    return observed


def _score_metrics(scores, actual, target, prefix):
    p = scores[prefix + "probability"].to_numpy()
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    expected = scores[prefix + "expected"].to_numpy()
    return {"mean_probability": float(p.mean()), "brier": float(np.mean((p - target) ** 2)),
            "log_loss": float(-np.mean(target * np.log(clipped) + (1 - target) * np.log(1 - clipped))),
            "mae": float(np.mean(np.abs(expected - actual)))}


def benchmark(view, *, holdout_from="2026-10-01", at=None):
    holdout_from = pd.Timestamp(holdout_from).date().isoformat()
    data, coverage = verified_outcomes(view, at=at)
    result = {"model": MODEL_VERSION, "status": "experimental_research", "holdout_from": holdout_from,
              "coverage": coverage, "periods": {}, "comparison": "same-period pooled empirical distribution",
              "historical_timing": "chronological archive replay using game dates, with backfilled sources",
              "scope": {"games": "verified NBA regular season", "player_conditions": "conditional on playing in the game",
                        "periods": "regulation quarters and halves", "overtime": "included only to reconcile official final boxes",
                        "reference_strength": "pooled period probabilities and means, not current full-game production models"},
              "validation_floors": {"historical_rows": POLICY.min_rows, "historical_dates": POLICY.min_dates,
                                    "prospective_rows": POLICY.min_shadow_rows, "prospective_dates": POLICY.min_shadow_dates},
              "prospective_required": True, "promotion": "research_only"}
    if data.empty:
        return result
    fit, holdout = data.loc[data.game_date.lt(holdout_from)], data.loc[data.game_date.ge(holdout_from)]
    for key, cohort in (("fit", fit), ("holdout", holdout)):
        result[key] = {"rows": len(cohort), "dates": cohort.game_date.nunique(), "games": cohort.game_id.nunique(),
                       "first_game_date": cohort.game_date.min() if not cohort.empty else None,
                       "last_game_date": cohort.game_date.max() if not cohort.empty else None}
    for (period, market), model in fit_periods(fit).items():
        cohort = holdout.loc[holdout.period.eq(period) & holdout.market.eq(market)].copy()
        if cohort.empty:
            continue
        line = LINES[len(PERIODS[period])][market]
        if market == "game_total":
            estimates = [model.estimate(0, line, (home, away)) for home, away in
                         cohort[["home_team_id", "away_team_id"]].itertuples(index=False, name=None)]
            cohort = cohort.join(pd.DataFrame(estimates, index=cohort.index))
        else:
            estimates = {int(identity): model.estimate(identity, line) for identity in cohort.subject_id.unique()}
            cohort = cohort.join(pd.DataFrame.from_dict(estimates, orient="index"), on="subject_id")
        cohort["outcome"] = cohort.actual.ge(line).astype(int)
        observed = _metrics(cohort)
        interval = observed["paired_brier"]["day_block_95_interval"]
        deltas = observed["baseline_deltas"]
        result["periods"].setdefault(period, {})[market] = observed | {
            "threshold_gte": line,
            "personalized_holdout_rows": int(cohort.subject_history.ge(MIN_SUBJECT).sum()),
            "historical_brier_gate": observed["paired_rows"] >= POLICY.min_rows and observed["dates"] >= POLICY.min_dates
            and deltas["brier"] <= -POLICY.min_brier_improvement and bool(interval and interval[-1] < 0)
            and deltas["log_loss"] <= POLICY.max_log_loss_increase,
        }
    return result


def _archive(root):
    return Path(root) / "phase61" / "period-shadows"


def _known_roster(view, game, at):
    roster = view.read("rosters")
    if roster.empty:
        return set()
    clock = roster["available_at" if "available_at" in roster else "retrieved_at"].astype("string")
    explicit = clock.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    observed = pd.to_datetime(clock.where(explicit), utc=True, format="mixed", errors="coerce")
    selected = roster.loc[observed.lt(at) & roster.team_id.isin([game["home_team_id"], game["away_team_id"]])]
    if "season" in selected and game.get("season"):
        selected = selected.loc[selected.season.eq(game["season"])]
    latest = current_rosters(selected)
    if "active" in latest:
        latest = latest.loc[~latest.active.eq(False).fillna(False)]
    return set(latest.player_id.dropna())


def capture(root, game_id, conditions, *, now=None):
    """Freeze matched research forecasts before a verified regular-season tipoff."""
    conditions = tuple(conditions)
    at = timestamp(now or utc_now())
    view = ParquetStore(root).view()
    candidates = _visible(view, "games", {game_id}, at)
    if not candidates or not game_id.startswith("002"):
        raise ValueError("No verified NBA regular-season schedule for this game")
    game = candidates[-1]
    if game["status"] != "scheduled" or at >= timestamp(game["tipoff_at"]) or _void_reason(game, at, game):
        raise ValueError("A period shadow forecast must be captured before tipoff")
    teams = game["home_team_id"], game["away_team_id"]
    roster = _known_roster(view, game, at) if any(market in PLAYER_MARKETS for _, market, _, _ in conditions) else set()
    for period, market, subject, line in conditions:
        if period not in PERIODS or market not in MARKETS or not isfinite(line) or line < 0:
            raise ValueError("Choose a supported period, market and nonnegative threshold")
        valid = subject in roster if market in PLAYER_MARKETS else subject in teams if market == "team_total" else subject == 0
        if not valid:
            raise ValueError("Choose a participant in this game's pregame roster or schedule")
    data, _ = verified_outcomes(view, at=at)
    if data.empty:
        raise ValueError("No verified prior period outcomes were available at capture")
    training = data.loc[data.game_date.lt(game["game_date"])]
    models = fit_periods(training)
    forecasts = []
    for period, market, subject, line in conditions:
        if (model := models.get((period, market))) is None:
            continue
        estimate = model.estimate(subject, line, teams if market == "game_total" else None)
        key = [MODEL_VERSION, game_id, period, market, subject, float(line)]
        forecast = {"id": sha256(json.dumps(key).encode()).hexdigest(), "status": "experimental_research",
                    "model": MODEL_VERSION, "captured_at": at.isoformat(), "game_id": game_id, "game_date": game["game_date"],
                    "schedule": {name: game[name] for name in ("tipoff_at", "home_team_id", "away_team_id")},
                    "period": period, "market": market, "subject_id": subject, "threshold_gte": line,
                    "last_training_game_date": training.game_date.max(), **estimate}
        forecasts.append(forecast)
    if not forecasts:
        raise ValueError("None of the selected period models met historical sample floors")
    archive = _archive(root)
    frozen = {}
    with job_lock(archive):
        for forecast in forecasts:
            identity = forecast["id"]
            path = archive / f"{identity}.json"
            if path.exists():
                document = json.loads(path.read_text())
            else:
                document = forecast
                atomic_bytes(path, json.dumps(document, allow_nan=False).encode())
            frozen[identity] = document
    return {"status": "experimental_research", "external_requests": 0, "forecasts": list(frozen.values())}


def prospective(root, *, now=None, include_records=False):
    """Score immutable forecast pairs on the same official outcome when available."""
    at = timestamp(now or utc_now())
    records = [json.loads(path.read_text()) for path in sorted(_archive(root).glob("*.json"))]
    records = [row for row in records if row["model"] == MODEL_VERSION and timestamp(row["captured_at"]) <= at]
    games = {row["game_id"] for row in records}
    counts = Counter()
    measured = []
    detailed = []
    if games:
        view = ParquetStore(root).view()
        current = {row["game_id"]: row for row in _visible(view, "games", games, at)}
        data, _ = verified_outcomes(view, at=at, game_ids=games)
        observed = {(row["game_id"], row["period"], row["market"], row["subject_id"]): row
                    for row in rows(data)}
        for earlier in records:
            key = tuple(earlier[field] for field in ("game_id", "period", "market", "subject_id"))
            schedule = current.get(earlier["game_id"])
            capture_at = timestamp(earlier["captured_at"])
            reason = _void_reason(earlier["schedule"], capture_at, schedule)
            actual = observed.get(key)
            if reason:
                status = "void"
            elif actual:
                status = "settled"
                grade = int(actual["actual"] >= earlier["threshold_gte"])
                measured.append(earlier | {"actual": actual["actual"], "outcome": grade})
            else:
                status = "pending"
            counts[status] += 1
            if include_records:
                detailed.append(earlier | {"evaluation_status": status, "evaluation_reason": reason,
                                           "actual": actual["actual"] if status == "settled" else None,
                                           "box_revision": actual["box_revision"] if status == "settled" else None,
                                           "event_revision": actual["event_revision"] if status == "settled" else None})
    result = {"status": "research_only", "model": MODEL_VERSION, "captured": len(records),
              "scheduled_games": len(games), "settled": counts["settled"], "pending": counts["pending"],
              "void": counts["void"], "external_requests": 0, "periods": {},
              "minimum_rows_per_period_market": POLICY.min_shadow_rows, "minimum_dates": POLICY.min_shadow_dates,
              "scheduled_game_ids": sorted(games), "market_families": sorted({row["market"] for row in records}),
              "captured_periods": sorted({row["period"] for row in records}, key=tuple(PERIODS).index),
              "earliest_capture": min((row["captured_at"] for row in records), default=None)}
    if measured:
        for (period, market), group in pd.DataFrame(measured).groupby(["period", "market"]):
            metrics = _metrics(group)
            interval = metrics["paired_brier"]["day_block_95_interval"]
            result["periods"].setdefault(period, {})[market] = metrics | {
                "prospective_brier_gate": metrics["paired_rows"] >= POLICY.min_shadow_rows
                and metrics["dates"] >= POLICY.min_shadow_dates
                and metrics["baseline_deltas"]["brier"] <= -POLICY.min_brier_improvement
                and bool(interval and interval[-1] < 0),
            }
    if include_records:
        result["forecasts"] = detailed
    return result


def _condition(text):
    try:
        period, market, subject, threshold = text.split(":")
        return period, market, int(subject), float(threshold)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("Use period:market:subject_id:threshold") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("benchmark")
    evaluation.add_argument("--holdout-from", default="2026-10-01")
    evaluation.add_argument("--output", type=Path)
    freeze = commands.add_parser("capture")
    freeze.add_argument("game_id")
    freeze.add_argument("--condition", type=_condition, required=True, action="append")
    score = commands.add_parser("prospective")
    score.add_argument("--include-records", action="store_true")
    args = parser.parse_args()
    if args.command == "benchmark":
        result = benchmark(ParquetStore(args.root).view(), holdout_from=args.holdout_from)
        result["prospective"] = prospective(args.root)
    elif args.command == "capture":
        result = capture(args.root, args.game_id, args.condition)
    else:
        result = prospective(args.root, include_records=args.include_records)
    output = json.dumps(result, indent=2, allow_nan=False)
    if getattr(args, "output", None):
        atomic_bytes(args.output, (output + "\n").encode())
    else:
        print(output)


if __name__ == "__main__":
    main()
