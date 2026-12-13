"""Expose sourced opportunity evidence and grade only frozen, measurable pregame claims."""
from collections import Counter
from math import isfinite
from pathlib import Path
import json

import pandas as pd

from src.phase1.storage import atomic_bytes, latest_box, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase45.store import read_saved


FIELDS = {
    "team_missed_fga": "team missed field-goal attempts while on court",
    "opponent_missed_fga": "opponent missed field-goal attempts while on court",
    "teammate_fgm": "teammate made field goals while on court",
    "player_fga": "recorded player field-goal attempts",
    "player_fg3a": "recorded player three-point attempts",
    "player_fta": "recorded player free-throw attempts",
}
RELATED = {
    "reb": ("team_missed_fga", "opponent_missed_fga"), "oreb": ("team_missed_fga",),
    "dreb": ("opponent_missed_fga",), "ast": ("teammate_fgm",),
    "pts": ("player_fga", "player_fta"), "fg3m": ("player_fg3a",), "ftm": ("player_fta",),
}


def _valid(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def opportunity_claims(frame, game, player, condition, evidence, minutes):
    """Attach historical exposures with identical scope to a saved pregame claim."""
    fields = RELATED.get(condition.get("stat"), ())
    if not fields or frame.empty:
        return {"appearances": 0, "metrics": {}, "projections": {}}
    player_id, team = player["player_id"], player["team_id"]
    selected = frame.loc[frame.player_id.eq(player_id) & frame.team_id.eq(team)
                         & frame.game_date.astype(str).str[:10].lt(str(game["game_date"])[:10])
                         & frame.game_id.ne(game["game_id"])]
    recent = selected.sort_values(["game_date", "game_id"], kind="stable").tail(10)
    played = float(recent.on_court_minutes.sum())
    measurements, projections = {}, {}
    if len(recent) < 3 or not played:
        return {"appearances": len(recent), "metrics": measurements, "projections": projections}
    for field in fields:
        if field not in recent or recent[field].isna().any():
            continue
        total = int(recent[field].sum())
        per36 = 36 * total / played
        refs = [{"game_id": str(row.game_id), "game_date": str(row.game_date)[:10], "value": int(getattr(row, field)),
                 "on_court_minutes": float(row.on_court_minutes), "event_revision": row.event_revision,
                 "box_revision": row.box_revision, "available_at": row.available_at.isoformat()
                 if hasattr(row.available_at, "isoformat") else str(row.available_at),
                 "kind": "play_by_play_derived"} for row in recent.itertuples()]
        statement = f'Prior games had {per36:.1f} attributable {FIELDS[field]} per 36 minutes across {len(recent)} verified appearances.'
        claim = evidence.add(f"on_court:{field}", FIELDS[field].capitalize(), statement,
                             method="Verified event clocks joined to validated five-player stints, excluding uncertain assignments",
                             status="play_by_play_derived", observations=refs,
                             summary={"sample_size": len(recent), "minutes": played, "event_count": total, "per_36": per36,
                                      "first_game": refs[0]["game_date"], "latest_game": refs[-1]["game_date"]})
        measurements[field] = claim["id"]
        if len(recent) >= 5 and played >= 50 and _valid(minutes):
            expected = total / played * minutes
            estimate = evidence.add(f"forecast_on_court:{field}", f"Estimated {FIELDS[field]}",
                                    f'The pregame estimate is {expected:.1f} {FIELDS[field]}, conditional on playing.',
                                    method="Observed on-court event rate multiplied by saved projected minutes",
                                    status="experimental_model_estimate", observations=refs,
                                    summary={"expected": expected, "sample_size": len(recent),
                                             "projected_minutes": minutes, "measurement": field})
            projections[field] = {"expected": expected, "claim_id": estimate["id"], "historical_claim_id": claim["id"]}
    return {"appearances": len(recent), "metrics": measurements, "projections": projections}


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _save(path, value):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, allow_nan=False, default=str).encode())


def _point(item):
    if isinstance(item, dict):
        value = item.get("expected", item.get("mean"))
        if _valid(value):
            lower, upper = item.get("lower"), item.get("upper")
            return {"expected": value, "interval": [lower, upper]
                    if _valid(lower) and _valid(upper) and lower <= upper else None}
    return None


def capture_claims(root, environment, report, report_id, *, checkpoint=None):
    """Capture compact forecast claims at first publication, legally before scheduled tip."""
    observed_at = timestamp(checkpoint or utc_now())
    folder = Path(root) / "phase45" / environment / "claims" / "pregame"
    pregame = {item["id"]: item for item in report.get("games", ())
               if item.get("tipoff") and observed_at < timestamp(item["tipoff"]) - pd.Timedelta(seconds=2)}
    by_game = {key: {} for key in pregame}
    candidates = [*report.get("single_candidates", ())]
    candidates += [item for bundle in report.get("combinations", ()) for item in bundle.get("conditions", ())]
    for item in candidates:
        research = item.get("research", {})
        game_id, player = research.get("game_id"), research.get("player_id")
        cutoff = research.get("cutoff_at")
        if game_id not in pregame or not player or not cutoff or timestamp(cutoff) > observed_at:
            continue
        model = research.get("model") or {}
        stat = research.get("condition", {}).get("stat")
        figures = {}
        if minutes := _point(model.get("minutes")):
            figures["minutes"] = minutes | {"evidence_kind": "saved_player_projection"}
        if stat and (target := _point(model.get("projection"))):
            figures[stat] = target | {"evidence_kind": "saved_player_projection"}
        derived = research.get("context", {}).get("on_court_opportunities", {}).get("projections", {})
        figures.update({field: values | {"evidence_kind": "experimental_derived_projection"} for field, values in derived.items()
                        if field in FIELDS and _valid(values.get("expected"))})
        for field, estimate in figures.items():
            identifier = player, field
            prior = by_game[game_id].get(identifier)
            if prior is None or timestamp(prior["data_cutoff"]) < timestamp(cutoff):
                by_game[game_id][identifier] = estimate | {"metric": field, "subject": "player", "player_id": player,
                                                         "data_cutoff": cutoff, "condition_id": research.get("condition_id")}
    for game_id, game in pregame.items():
        forecast = game.get("team_forecast") or {}
        cutoff = forecast.get("cutoff_at")
        if cutoff and timestamp(cutoff) <= observed_at:
            for field in ("home_score", "away_score", "total", "margin"):
                projection = forecast.get("projections", {}).get(field) or {"mean": forecast.get(field)}
                if figure := _point(projection):
                    by_game[game_id][("game", field)] = figure | {"metric": field, "subject": "game", "data_cutoff": cutoff,
                                                                 "evidence_kind": "saved_team_projection"}
        file = folder / game_id / f"{report_id}.json"
        if by_game[game_id] and not file.is_file():
            _save(file, {"game_id": game_id, "report_id": report_id, "tipoff": game["tipoff"],
                         "captured_at": observed_at.isoformat(), "claims": list(by_game[game_id].values())})
    return sum(map(len, by_game.values()))


def adjudicate(claim, player, derived, game_values):
    """Evaluate a saved measurable expectation using the matching actual outcome."""
    metric = claim["metric"]
    if claim["subject"] == "game":
        actual = game_values.get(metric)
    elif player is None or player.get("played") is not True:
        actual = None
    elif claim["evidence_kind"] == "experimental_derived_projection":
        actual = (derived or {}).get(metric)
    else:
        actual = player.get(metric)
    state = "verified" if _valid(actual) else "unavailable"
    interval = claim.get("interval")
    within = None if state == "unavailable" or not interval else interval[0] <= actual <= interval[1]
    return claim | {"outcome_status": state, "actual": actual if state == "verified" else None,
                    "actual_minus_expected": actual - claim["expected"] if state == "verified" else None,
                    "within_saved_interval": within, "actual_played": (player or {}).get("played")}


def grade_claims(settings, view, now=None):
    """Append per-revision grades for genuinely published pregame reports."""
    root = settings.phase1.root
    env = settings.environment
    at = timestamp(now or utc_now())
    folder = Path(root) / "phase45" / env / "claims"
    latest_runs = Ledger(root, environment=env).official_evaluation_revisions()
    available = {item["game_id"]: item for item in latest_runs}
    opportunities, _ = read_saved(view, cutoff=at)
    batches = {}
    if not opportunities.empty:
        batches = opportunities.drop_duplicates("game_id").set_index("game_id")["batch_id"].to_dict()
    pending, current = [], []
    for directory in (folder / "pregame").glob("*"):
        if (item := available.get(directory.name)) is None:
            continue
        game = item["game_id"]
        captures = sorted((_read(p) for p in directory.glob("*.json")),
                          key=lambda row: row["captured_at"], reverse=True)
        first = next((row for row in captures if timestamp(row["captured_at"]) < timestamp(row["tipoff"])), None)
        if first is None:
            continue
        batch = batches.get(game, "box")
        file = folder / "evaluated" / game / f'{item["box_revision"]}-{first["report_id"]}-{batch}.json'
        if file.is_file():
            current.append(_read(file))
        else:
            pending.append((game, item["box_revision"], first, file))
    if pending:
        players, teams = latest_box(view, "players"), latest_box(view, "teams")
        schedule = view.read("games")
        for game, revision, report, target in pending:
            ps = players.loc[players.game_id.eq(game) & players.revision.eq(revision)] if not players.empty else players
            ts = teams.loc[teams.game_id.eq(game) & teams.revision.eq(revision)] if not teams.empty else teams
            if ts.empty or ps.empty:
                continue
            final = schedule.loc[schedule.game_id.eq(game)].sort_values("retrieved_at", kind="stable").tail(1)
            if final.empty:
                continue
            actual_tip = final.iloc[0].get("actual_tipoff_at")
            if pd.notna(actual_tip) and actual_tip and timestamp(report["captured_at"]) >= timestamp(actual_tip):
                continue
            by_player = ps.drop_duplicates("player_id").set_index("player_id").to_dict("index")
            game_metrics = {}
            home, away = ts.loc[ts.home.eq(True), "pts"], ts.loc[ts.home.eq(False), "pts"]
            if len(home) == len(away) == 1:
                h, a = float(home.iloc[0]), float(away.iloc[0])
                game_metrics = {"home_score": h, "away_score": a, "margin": h - a, "total": h + a}
            present = {}
            if not opportunities.empty:
                relevant = opportunities.loc[opportunities.game_id.eq(game) & opportunities.box_revision.eq(revision)]
                present = relevant.set_index("player_id").to_dict("index")
            expected = [adjudicate(claim, by_player.get(claim.get("player_id")), present.get(claim.get("player_id")),
                                   game_metrics) for claim in report["claims"]]
            bundle = report | {"box_revision": revision, "evaluated_at": at.isoformat(), "claims": expected}
            _save(target, bundle)
            current.append(bundle)
    counts = Counter(claim["outcome_status"] for bundle in current for claim in bundle["claims"])
    status = {"generated_at": at.isoformat(), "games": len(current), "graded_claims": counts["verified"],
              "unavailable_claims": counts["unavailable"],
              "pregame_games": sum(folder_.is_dir() for folder_ in (folder / "pregame").glob("*"))}
    _save(folder / "summary.json", status)
    return status
