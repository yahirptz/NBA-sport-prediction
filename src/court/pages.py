"""Slate, results, learning and operational views for CourtPredict."""
from collections import Counter
from datetime import timedelta
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.court.components import (
    AVAIL, GAME_PHASES, ROLE, chip, combination_cards, empty, game_cards, initials, label, leg_label, link_to,
    metric_tiles, number, pct, prediction_cards, section, team_logo, time_label,
)
from src.court.data import STATS, TEAMS, combine_cards
from src.court.full_slate import render_team_forecast, slate_cards, slate_feed, team_summary
from src.court.media import manifest, media_html
from src.phase1.pipeline import rows
from src.phase1.storage import timestamp
from src.phase2.runtime import usage_for
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelStore
from src.phase3.jobs import TrainingJournal, phase3_root, read_json
from src.phase4.calibration import read_calibration_report
from src.phase4.registry import JointRegistry
from src.phase46.failures import failure_path
from src.phase46.registry import DESCRIPTIONS, registry_path


def _running(data):
    state = data.status("service")
    heartbeat = state.get("heartbeat_at", state.get("started_at"))
    return state.get("status") == "running" and heartbeat and timedelta(0) <= data.now - timestamp(heartbeat) <= timedelta(
        seconds=max(180, data.service.poll_seconds * 6))


def _injury_counts(data, slate):
    injury = data.injuries()
    if injury.empty:
        return {}
    people = injury.loc[injury.player_id.notna() & injury.availability.isin(["confirmed_unavailable", "uncertain"])]
    counts = people.groupby("game_id").player_id.nunique().to_dict()
    relevant = {game["game_id"] for game in slate}
    submitted = injury.loc[~injury.submission_status.eq("not_yet_submitted") & injury.game_id.isin(relevant)]
    return {gid: counts.get(gid, 0) for gid in submitted.game_id.unique()}


def _cutoff_message(data, games):
    known = [value for game in games if (value := data.next_prediction(game)) is not None]
    if known:
        return f'Next scheduled forecast window is {time_label(min(known), data.zone, full=True)}.'
    if not _running(data):
        return "The background worker is offline. Saved analyses remain available."
    return "The service has no supported recommendations saved for these games."


def _upcoming(games, now):
    return [game for game in games if game["status"] == "scheduled" and timestamp(game["tipoff_at"]) > now]


def _training(data):
    return TrainingJournal(phase3_root(data.root, data.service.environment)).history(24)


def _learning_outcome(run):
    rejected = run.get("rejected") or []
    duplicate = "Identical model parameters were already registered on another dataset version"
    if (run.get("reason") == "No candidate fit and validated" and rejected
            and all(row.get("reason") == duplicate for row in rejected)):
        return "No new player model", f"{len(rejected)} fits matched registered models"
    return label(run.get("status")), run.get("reason")


def _predictions(data, games, records):
    from src.court.discovery import _sort_predictions, collect_predictions

    return _sort_predictions(collect_predictions(data, records, games), "Model reliability")


def _scored_results(data):
    return [row for row in data.ledger.evaluations(official_only=True, model_only=True) if row.get("brier") is not None]


def render_overview(data):
    slate = data.slate(today=True)
    records = data.records(slate)
    upcoming = _upcoming(slate, data.now)
    recommendations = [row for row in _predictions(data, upcoming, records) if row.get("eligible")]
    combinations = combine_cards(records, upcoming)
    multi = slate_feed(data)
    scored = _scored_results(data)
    learning = _training(data)
    last_fit = next((run for run in learning if run.get("status") == "completed"), {})
    pulse = "Worker online" if _running(data) else "Worker offline"
    quality = data.status("quality")
    refreshed = quality.get("last_successful_update") or quality.get("generated_at")
    stamp = time_label(refreshed, data.zone, full=True) if refreshed else "Refresh unavailable"
    saved_count = sum(len(record.get("recommendations", [])) for record in records.values())
    status = "Awaiting pregame analysis" if slate else "No games today"
    if records:
        noun = "game analysis" if len(records) == 1 else "game analyses"
        status = f"{len(records)} {noun} saved"
    st.html(f'<div class="cp-banner"><div class="cp-date">{escape(data.date.strftime("%A, %B %d, %Y"))}</div>'
            f'<div class="cp-pair"><span class="cp-meta">{escape(stamp)} · {escape(status)}</span>'
            f'<span class="cp-pulse {"" if _running(data) else "offline"}">{pulse}</span></div></div>')
    title, search = st.columns([2.5, 1.25], vertical_alignment="center")
    title.title("NBA Overview")
    title.caption("Saved pregame forecasts and verified game results")
    names = data.player_directory(records)
    if names:
        player_id = search.selectbox("Search players", sorted(names, key=names.get), index=None, format_func=names.get,
                                    placeholder="Search players", label_visibility="collapsed", key="cp_overview_search")
        if player_id is not None:
            search.html(link_to(f"Open {names[player_id]}", "players", action=True, player=player_id))
    analyzed = sum(player.get("state") == "analyzed" for record in records.values() for player in record["players"])
    metric_tiles([("Games today", len(slate)), ("Players analyzed", analyzed),
                  ("Available predictions", len(recommendations) or saved_count),
                  ("Slate research candidates", len(multi)),
                  ("Official predictions evaluated", len(scored)),
                  ("Last completed training", time_label(last_fit.get("updated_at"), data.zone, full=True) if last_fit else "Pending")])
    section("Today’s matchups")
    if slate:
        game_cards(slate, records, data.settings, data.zone, _injury_counts(data, slate),
                   {game["game_id"]: team_summary(data, game) for game in slate})
    else:
        empty("No games in today’s saved schedule", "The next schedule refresh will update the slate when data is available.")
    section("Daily research", "Matchup evidence, injury context and saved paper-research combinations.")
    st.html(link_to("Open daily research", "daily-research", action=True))
    section("Player predictions", "Ordered by model reliability. Player probabilities are conditional on participation.")
    if recommendations:
        prediction_cards(recommendations[:data.settings.overview_recommendations], data.settings, data.zone)
        st.html(link_to("Explore all predictions", "predictions"))
    else:
        empty("No qualifying predictions", _cutoff_message(data, upcoming))
    section("Full-slate combination research", "Experimental joint forecasts across players, teams, and games.")
    if multi:
        slate_cards(multi[:data.settings.overview_combinations], data.settings, data.zone)
        st.html(link_to("Explore combination research", "combinations"))
    elif combinations:
        st.caption("Previously saved same-player research")
        combination_cards(combinations[:data.settings.overview_combinations], data.settings, data.zone)
        st.html(link_to("Explore combinations", "combinations"))
    else:
        empty("No supported combinations available", _cutoff_message(data, upcoming))
    left, right = st.columns(2)
    with left:
        section("Recent prediction performance")
        if scored:
            latest = scored[-100:]
            loss = sum(row["brier"] for row in latest) / len(latest)
            st.metric("Brier score", number(loss, decimals=4), help=f"Most recent {len(latest)} scored official forecasts.")
            st.html(link_to("View model performance", "performance"))
        else:
            empty("Official forecasts are awaiting results", "Recent calibration appears after official results are verified.")
    with right:
        section("Learning activity")
        if learning:
            run = learning[0]
            status, detail = _learning_outcome(run)
            st.write(f'{status} · {time_label(run.get("updated_at"), data.zone, full=True)}')
            if detail:
                st.caption(detail)
        else:
            empty("No recorded training run", "Nightly readiness checks use newly verified player appearances.")
        st.html(link_to("View learning activity", "learning"))


def _matchup_label(game):
    separator = "vs" if game.get("game_type") == "cup_final" and game.get("neutral_site") else "at"
    return f'{game["away_team"]} {separator} {game["home_team"]}'


def render_games(data, *, game_id=None):
    st.title("Today’s Games")
    frame = data.games()
    chosen = data.date
    if game_id and not frame.empty:
        match = frame.loc[frame.game_id.eq(game_id), "tipoff_at"].dropna()
        if not match.empty:
            chosen = timestamp(match.iloc[0]).tz_convert(data.zone).date()
    selected_day = st.date_input("Slate date", value=chosen, key="p42_slate_date")
    games = []
    if not frame.empty:
        schedule_dates = pd.to_datetime(frame.tipoff_at, utc=True, errors="coerce", format="mixed").dt.tz_convert(data.zone).dt.date
        games = rows(frame.loc[schedule_dates.eq(selected_day)])
        if game_id and game_id not in {game["game_id"] for game in games}:
            games.extend(rows(frame.loc[frame.game_id.eq(game_id)]))
    if not games:
        empty("No scheduled games", "The local NBA schedule has no matchup for this date.")
        return
    records = data.records(games)
    game_cards(games, records, data.settings, data.zone, _injury_counts(data, games),
               {game["game_id"]: team_summary(data, game) for game in games})
    options = {game["game_id"]: game for game in games}
    gid = st.selectbox("Matchup details", list(options), index=list(options).index(game_id) if game_id in options else 0,
                       format_func=lambda key: f'{_matchup_label(options[key])} · {time_label(options[key]["tipoff_at"], data.zone)}',
                       key="cp_games_matchup")
    game = options[gid]
    section(_matchup_label(game), f'{label(game["status"])} · {time_label(game["tipoff_at"], data.zone, full=True)}')
    if phase := GAME_PHASES.get(game.get("game_type")):
        st.caption(" · ".join(filter(None, (phase, game.get("venue_name")))))
        st.caption("Forecasts for this phase use models validated on regular-season games.")
    if game.get("game_type") == "cup_final":
        st.link_button("Open NBA Game Center", f"https://www.nba.com/game/{gid}")
    render_team_forecast(data, game)
    if st.toggle("Show advanced team comparison", key=f"p42_team_comparison_{gid}"):
        from src.court.intelligence import render_team_efficiency

        left, right = st.columns(2)
        with left:
            render_team_efficiency(data, game["away_team"], key=gid)
        with right:
            render_team_efficiency(data, game["home_team"], key=gid)
    injuries = data.injuries(gid)
    if not injuries.empty:
        visible = injuries.loc[injuries.player_id.notna()].drop_duplicates(["team_id", "player_id"], keep="last")
        with st.expander("Latest injury information", expanded=not visible.empty):
            if visible.empty:
                st.caption("No identified players are listed in the saved reports.")
            else:
                st.dataframe(visible.reindex(columns=["player_name", "status", "description", "published_at"]).rename(columns={
                    "player_name": "Player", "status": "Designation", "description": "Reported reason", "published_at": "Published (UTC)"}),
                    hide_index=True)
    else:
        st.caption("Injury report unavailable for this matchup.")
    saved = records.get(gid)
    if not saved:
        empty("Pregame analysis has not been saved", _cutoff_message(data, [game]))
        return
    players = saved["players"]
    recommendations = _predictions(data, [game], {gid: saved})
    candidate_sets = combine_cards({gid: saved}, [game])
    counts = Counter(player.get("state") for player in players)
    metric_tiles([("Eligible analyses", counts["analyzed"]), ("Excluded", counts["excluded"]),
                  ("Individual forecasts", len(recommendations)), ("Combinations", len(candidate_sets))])
    for team in (game["away_team"], game["home_team"]):
        section(TEAMS.get(team, team))
        tiles = []
        for player in players:
            if player.get("team") != team:
                continue
            name = player.get("player_name") or "Unnamed player"
            status = player.get("availability_evidence") or player.get("availability")
            shot = media_html(data.settings, "player", player["player_id"], f"{name} portrait", initials(name))
            projections = player.get("projections", {})
            values = " · ".join(f'{number(projections[k]["mean"])} {STATS[k]}' for k in ("pts", "reb", "ast") if k in projections)
            verb = "Phase 4 shadow estimates" if values and not saved.get("champion") else "Joint projections" if values else "Forecast"
            tiles.append(f'<article class="cp-card"><div class="cp-person">{shot}<div class="cp-card-name">{escape(name)}</div></div>'
                         f'<p class="cp-meta">{escape(AVAIL.get(status, label(status)))} · {escape(label(player.get("state")))}</p>'
                         f'<p class="cp-note">{escape(verb)} · {escape(values or label(player.get("reason"), "Unavailable"))}</p>'
                         f'<div class="cp-card-footer">{link_to("View analysis", "players", action=True, player=player["player_id"], game=gid)}</div></article>')
        if tiles:
            st.html('<div class="cp-card-grid">' + "".join(tiles) + "</div>")
        else:
            empty("No saved roster for this team", "Check the local roster and pregame data coverage in Settings.")
    if recommendations:
        section("Saved individual predictions")
        prediction_cards(recommendations[:data.settings.recommendations_per_page], data.settings, data.zone)


def _history_rows(data, forecast_rows, *, key):
    if not forecast_rows:
        empty("No records match these filters", "Pregame forecasts and official evaluations remain in the local ledger.")
        return
    limit = data.settings.history_rows_per_page
    pages = (len(forecast_rows) + limit - 1) // limit
    page = st.selectbox("Page", list(range(1, pages + 1)), key=f"{key}_page") if pages > 1 else 1
    items = []
    for row in forecast_rows[(page - 1) * limit:page * limit]:
        player = row.get("player_name") or str(row.get("player_id") or "Player")
        shot = media_html(data.settings, "player", row.get("player_id"), f"{player} portrait", initials(player))
        time = time_label(row.get("scheduled_tipoff_at", row.get("tipoff_at", row.get("created_at"))), data.zone, full=True)
        recorded = time_label(row.get("created_at", row.get("cutoff_at")), data.zone, full=True)
        cutoff = time_label(row.get("cutoff_at"), data.zone, full=True)
        status = row.get("evaluation_status") or row.get("outcome_status") or row.get("status") or "Awaiting result"
        color = "good" if status in {"won", "correct"} else "warn" if status in {"lost", "incorrect", "void"} else ""
        version = str(row.get("model_version") or "Unavailable")
        result = row.get("actual")
        result = row.get("actual_value") if isinstance(result, dict) or result is None else result
        subtitle = " · ".join([label(status), f"Recorded {recorded}", f"Cutoff {cutoff}", f"Version {version[:16]}"])
        if reason := row.get("evaluation_reason"):
            subtitle += f" · {label(reason)}"
        if row.get("legs"):
            event = " · ".join(leg_label(leg, short=True) for leg in row["legs"])
            for leg in row.get("leg_results", []):
                symbol = label(leg.get("outcome"))
                subtitle += f" · {leg_label(leg, short=True)} {symbol}"
        else:
            event = leg_label(row)
            if result is not None:
                subtitle += f" · Actual {result}"
        validation = row.get("validation_status") or ("shadow" if row.get("kind") == "shadow" else None)
        tag = chip(ROLE.get(validation, label(validation)), "experiment" if validation == "shadow" else "") if validation else ""
        items.append(f'<article class="cp-card"><div class="cp-card-top"><div class="cp-person">{shot}'
                     f'<div><div class="cp-card-name">{escape(player)}</div><p class="cp-note">{escape(time)}</p></div></div>'
                     f'{chip(label(status), color)}</div><div class="cp-score-line"><span class="cp-event">{escape(event)}</span>'
                     f'<strong class="cp-prob">{pct(row.get("probability"))}</strong></div>'
                     f'<p class="cp-note">{escape(subtitle)}</p><div class="cp-card-footer">{tag}'
                     f'{link_to("View player", "players", player=row.get("player_id"), game=row.get("game_id"))}</div></article>')
    st.html('<div class="cp-card-grid">' + "".join(items) + "</div>")


def render_history(data):
    st.title("Prediction History")
    mode = st.segmented_control("Record type", ["Individual forecasts", "Paper selections", "Shadow combinations", "Backtests"],
                                default="Individual forecasts", key="cp_history_mode")
    if mode == "Backtests":
        st.caption("Historical benchmark metrics are separate from prospective records and simulated test runs.")
        _joint_metrics(data)
        return
    term = st.text_input("Search player or game ID", key="cp_history_search").strip().casefold()
    if mode != "Individual forecasts":
        group = "paper" if mode == "Paper selections" else "shadow"
        rows_ = data.paper.records(mode=group)
        report = data.paper.summary(mode=group)
        st.caption(f'{label(data.service.environment)} ledger · Original pregame probabilities and the latest verified settlement')
        metric_tiles([("Selections", report["total_selections"]), ("Evaluated", report["evaluated_selections"]),
                      ("Joint Brier", number(report.get("joint_brier_score"), decimals=3)),
                      ("Observed win rate", pct(report.get("observed_joint_success_rate")))])
        if report.get("calibration"):
            with st.expander("Reliability bins"):
                st.dataframe(pd.DataFrame(report["calibration"]), hide_index=True)
    else:
        official = st.toggle("Official snapshots only", value=True, key="cp_history_official")
        rows_ = []
        for row in data.ledger.predictions(official_only=official):
            if row.get("kind") not in {"model", "shadow"}:
                continue
            correct = row.get("correct")
            if correct is not None:
                row = row | {"evaluation_status": "correct" if bool(correct) else "incorrect"}
            rows_.append(row)
        st.caption(f'{label(data.service.environment)} ledger · Saved game snapshots')
    if term:
        rows_ = [row for row in rows_ if term in str(row.get("player_name", "")).casefold() or term in str(row.get("game_id", ""))]
    rows_ = sorted(rows_, key=lambda row: (str(row.get("created_at", row.get("cutoff_at", ""))), str(row.get("player_name", ""))),
                   reverse=True)
    _history_rows(data, rows_, key=str(mode))


def _joint_metrics(data):
    registry = JointRegistry(data.root, environment=data.service.environment, policy=data.props.promotion)
    bench = registry.benchmark()
    if bench.get("all"):
        st.dataframe(pd.DataFrame([{"Method": label(name), "Events": scores.get("n"), "Brier": scores.get("brier"),
                                    "Log loss": scores.get("log_loss"), "Calibration error": scores.get("ece")}
                                   for name, scores in bench["all"].items()]), hide_index=True)
    else:
        empty("Joint benchmark unavailable", "Run the local benchmark to save chronological metrics.")
    research = read_calibration_report(data.root)
    if research:
        holdout = research["holdout"]
        raw = holdout["raw_high_tail"]
        calibrated = holdout["chosen"]["original_high_probability_cohort"]
        st.caption("Calibration experiment · Chronological holdout · Experimental")
        metric_tiles([("High-probability events", raw["n"]), ("Raw mean", pct(raw["mean_probability"])),
                      ("Observed", pct(raw["observed_rate"])), ("Research recalibration", pct(calibrated["mean_probability"]))])


def render_performance(data):
    st.title("Model Performance")
    if st.query_params.get("section") == "reliability":
        from src.court.reliability import render_reliability

        render_reliability(data)
        return
    st.html(link_to("Prediction Reliability", "performance", action=True, section="reliability"))
    mode = st.segmented_control("Evidence", ["Prospective", "Model readiness", "Historical joint benchmark", "Academic holdout"],
                                default="Prospective", key="cp_perf_mode")
    if mode == "Model readiness":
        _readiness_panel(data)
        return
    if mode == "Historical joint benchmark":
        _joint_metrics(data)
        return
    if mode == "Academic holdout":
        path = Path("results/tables/test_results.csv")
        if path.is_file():
            test = pd.read_csv(path)
            st.dataframe(test.loc[test.model.eq("selected")], hide_index=True)
        else:
            empty("Academic results unavailable", "Saved academic metrics are loaded when the local report is present.")
        return
    scored = _scored_results(data)
    if not scored:
        empty("No scored official forecasts", "Calibration metrics appear after saved forecasts receive verified outcomes.")
    else:
        frame = pd.DataFrame(scored)
        groups = [name for name in ("target", "model_name", "model_version") if name in frame]
        report = frame.groupby(groups, dropna=False).brier.agg(["size", "mean"]).reset_index().rename(
            columns={"size": "Scored predictions", "mean": "Brier score"})
        st.dataframe(report, hide_index=True)
    section("Joint shadow evidence")
    data_ = data.paper.summary("shadow")
    metric_tiles([("Scored selections", data_["scored_selections"]), ("Brier score", number(data_.get("joint_brier_score"), decimals=4)),
                  ("Observed rate", pct(data_.get("observed_joint_success_rate")))])
    if data_.get("calibration"):
        st.dataframe(pd.DataFrame(data_["calibration"]), hide_index=True)

    from src.phase42.ledger import SlateLedger

    ledger = SlateLedger(data.root, environment=data.service.environment)
    section("Full-slate calibration", "Prospective results from frozen inputs and verified final boxes")
    view = st.segmented_control("Slate records", ["Shadow combinations", "Individual conditions"],
                                default="Shadow combinations", key="p42_performance_mode")
    slate = ledger.summary("individual" if view == "Individual conditions" else "shadow")
    if not slate["scored"]:
        empty("No scored full-slate records", "Calibration appears when official outcomes resolve these forecasts.")
        return
    metric_tiles([("Scored", slate["scored"]), ("Mean forecast", pct(slate["mean_probability"])),
                  ("Observed rate", pct(slate["observed_rate"])), ("Brier score", number(slate["brier"], decimals=4))])
    groups = []
    for key, values in slate["groups"].items():
        if not values["scored"]:
            continue
        kind, group = key.split(":", 1)
        gap = values["observed_rate"] - values["mean_probability"]
        groups.append({"Group": f"{group} legs" if kind == "length" else STATS.get(group, label(group)),
                       "Scored": values["scored"], "Observed minus forecast (pp)": round(gap * 100, 1),
                       "Brier score": round(values["brier"], 4)})
    st.dataframe(pd.DataFrame(groups), hide_index=True, width="stretch")


def _readiness_panel(data):
    registry = read_json(registry_path(data.root, data.service.environment))
    categories = registry.get("categories", {})
    if not categories:
        empty("Model readiness is pending", "The worker publishes category evidence alongside saved forecasts.")
        return
    names = STATS | {"moneyline": "Moneyline", "spread": "Spread", "team_total": "Team total",
                     "game_total": "Game total", "home_score": "Home score", "away_score": "Away score", "joint": "Joint"}
    st.dataframe(pd.DataFrame([{
        "Category": names.get(stat, label(stat)), "Readiness": DESCRIPTIONS[entry["readiness"]],
        "Custom thresholds": DESCRIPTIONS[entry["custom_readiness"]],
    } for stat, entry in categories.items()]), hide_index=True, width="stretch")
    stat = st.selectbox("Category evidence", tuple(categories), format_func=lambda key: names.get(key, label(key)))
    entries = categories[stat]["models"]
    if entries:
        rows_ = []
        for item in entries:
            shadow = item.get("prospective", {})
            decision = item.get("decision", {})
            historical = item.get("historical") or {}
            metrics = historical.get("candidate", historical)
            scopes = ", ".join(leg_label(condition, short=True) for condition in item.get("supported_thresholds", ()))
            rows_.append({"Model": label(item["identifier"]), "Version": item["version"][:12],
                          "Readiness": DESCRIPTIONS[item["readiness"]], "Scope": scopes or label(item["task"]),
                          "Training cutoff": item.get("training_cutoff"), "Validation cutoff": item.get("validation_cutoff"),
                          "Calibration": item.get("calibration"), "Historical Brier": metrics.get("brier"),
                          "Historical MAE": metrics.get("mae"), "Captured": shadow.get("captured", 0),
                          "Scored": shadow.get("scored", 0), "Scored dates": shadow.get("dates", 0),
                          "Prospective Brier": shadow.get("brier"), "Prospective MAE": shadow.get("mae"),
                          "Calibration error": shadow.get("ece"), "Decision": " · ".join(
                              dict.fromkeys([*(decision.get("reasons") or ()), *(decision.get("shadow_reasons") or ())]))})
        st.dataframe(pd.DataFrame(rows_), hide_index=True, width="stretch")
    gates = registry["quality_gates"]
    st.caption(f'Promotion requires at least {gates["minimum_historical_rows"]} matched historical observations on '
               f'{gates["minimum_historical_dates"]} dates and {gates["minimum_paired_prospective_rows"]} '
               f'paired prospective observations on {gates["minimum_paired_prospective_dates"]} dates. '
               'Probability calibration, coverage and improvement are evaluated separately.')


def render_learning(data):
    st.title("Learning Activity")
    state = _training(data)
    store = ModelStore(data.root, environment=data.service.environment)
    candidates = store.challengers()
    active = store.champions()
    report = JointRegistry(data.root, environment=data.service.environment, policy=data.props.promotion).status(data.paper)
    last = next((run for run in state if run.get("status") == "completed"), {})
    settings = LearningSettings.load(data.service.learning_config)
    local = data.now.tz_convert(data.zone)
    anchor = local.tz_localize(None).normalize() + timedelta(hours=settings.nightly_hour)
    if anchor <= local.tz_localize(None):
        anchor += timedelta(days=1)
    next_run = anchor.tz_localize(data.zone, ambiguous=False, nonexistent="shift_forward")
    metric_tiles([("Candidates", len(candidates)), ("Active Phase 3 models", len(active)),
                  ("Joint status", "Validated" if report.get("active") else "Shadow"),
                  ("Last completed fit", time_label(last.get("updated_at"), data.zone, full=True) if last else "—"),
                  ("Next training check", time_label(next_run, data.zone, full=True))])
    events = []
    for run in state:
        fitted = len(run.get("candidates") or run.get("trained") or [])
        status, detail = _learning_outcome(run)
        details = [detail or f'{run.get("new_games", 0)} new games · {run.get("new_appearances", 0)} new appearances']
        if fitted:
            details.append(f"{fitted} fitted candidates")
        if isinstance(run.get("training_elapsed"), (int, float)):
            details.append(f'{run["training_elapsed"]:.1f}s fit and comparison')
        events.append((run.get("updated_at"), f'{label(run.get("cadence"), "Training")} · {status}', " · ".join(details)))
    for item in store.history() + report.get("history", []):
        events.append((item.get("at", item.get("recorded_at")), label(item.get("event", "Model deployment")),
                       str(item.get("reason") or item.get("target_key") or "Version change")))
    quality = data.status("quality")
    if quality.get("generated_at"):
        events.append((quality["generated_at"], "Data validation", f'{quality.get("games_stored", 0):,} verified games in the cache'))
    evidence_root = data.root / "phase45" / data.service.environment
    opportunities = read_json(evidence_root / "opportunity-status.json")
    latest_season = max(opportunities.get("seasons", ()), default=None)
    if latest_season:
        recent = opportunities["seasons"][latest_season]
        events.append((opportunities["generated_at"], "Play-by-play opportunity coverage",
                       f'{recent["games_with_exposures"]:,} games · Latest {recent["last_game"]}'))
    claims = read_json(evidence_root / "claims" / "summary.json")
    if claims.get("generated_at"):
        events.append((claims["generated_at"], "Research claim evidence",
                       f'{claims.get("graded_claims", 0):,} graded expectations · '
                       f'{claims.get("pregame_games", 0):,} games with saved claims'))
    failures = read_json(failure_path(data.root, data.service.environment) / "summary.json")
    if failures.get("generated_at"):
        patterns = failures.get("patterns", ())
        events.append((failures["generated_at"], "Recurring forecast discrepancies",
                       f'{len(patterns)} supported patterns across {failures["analyzed_prediction_rows"]:,} graded rows'))
        if patterns:
            with st.expander("Failure pattern evidence"):
                st.dataframe(pd.DataFrame([{"Statistic": STATS.get(item["stat"], label(item["stat"])),
                                            "Context": label(item["scope"]), "Dates": item["dates"],
                                            "Records": item["rows"], "Mean residual": item["mean_residual"],
                                            "Counterexamples": item["frequency"]["counterexamples"],
                                            "State": label(item["resolution"])} for item in patterns]),
                             hide_index=True, width="stretch")
    automation = data.status("automation")
    joint_count = automation.get("prop_evaluated_in_cycle", 0) + automation.get("slate_evaluated_in_cycle", 0)
    if automation.get("evaluated_in_cycle") or joint_count:
        events.append((automation.get("at"), "Official evaluation", f'{automation.get("evaluated_in_cycle", 0)} individual forecasts · '
                       f'{joint_count} joint selections'))
    decisions = store.decisions()
    for decision in decisions[:8]:
        if not decision.get("qualified"):
            why = (decision.get("reasons") or decision.get("shadow_reasons") or ["Validation still pending"])[0]
            events.append((decision.get("recorded_at"), f'{decision.get("target_key", "Candidate")} · Retained in research', str(why)))
    section("Recent activity")
    if events:
        items = []
        for when, event, detail in sorted(events, key=lambda item: str(item[0] or ""), reverse=True)[:25]:
            items.append(f'<article class="cp-event-row"><strong>{escape(event)}</strong><span>{escape(time_label(when, data.zone, full=True))}'
                         f' · {escape(detail)}</span></article>')
        st.html('<div class="cp-timeline">' + "".join(items) + "</div>")
    else:
        empty("No learning activity saved", "The service logs collection, training and validation as those jobs run.")
    if candidates:
        with st.expander("Candidate evidence and promotion requirements"):
            _readiness_panel(data)


def _usage(data):
    automation = data.status("automation")
    report = usage_for(data.service).summary()
    today, month = report.get("today", {}), report.get("month", {})
    actual_credits = [row["month"].get("actual_credits") for row in report.get("providers", [])]
    known_credit = [amount for amount in actual_credits if amount is not None]
    if not known_credit and not data.props.market.get("enabled", False):
        known_credit = [0]
    refresh = automation.get("next_external_refresh_at") or automation.get("next_morning")
    metric_tiles([("Requests today", today.get("requests", 0)), ("Requests this month", month.get("requests", 0)),
                  ("Reported credits this month", f"{sum(known_credit):g}" if known_credit else "Unreported"),
                  ("Cache hit rate", pct(today.get("cache_hit_rate"))),
                  ("Avoided by cache today", today.get("cache_hits", 0)),
                  ("Duplicates prevented", today.get("duplicate_requests_prevented", 0))])
    if refresh:
        st.caption(f'Next external refresh · {time_label(refresh, data.zone, full=True)} · '
                   f'{label(automation.get("next_external_refresh_stage"), "Scheduled update")}')
    else:
        st.caption("The worker has not published its next external refresh time.")
    if report.get("providers"):
        st.dataframe(pd.DataFrame([{"Provider": row["provider"], "Today": row["today"]["requests"],
                                   "This month": row["month"]["requests"], "Failures today": row["today"]["failed"],
                                   "Cache hits today": row["today"]["cache_hits"],
                                   "Credits (measured)": row["month"].get("actual_credits"),
                                   "Credits (budget accounting)": row["month"].get("budgeted_credits"),
                                   "Requests left today": row["remaining"].get("daily_requests"),
                                   "Requests left this month": row["remaining"].get("monthly_requests"),
                                   "Credits left this month": row["remaining"].get("monthly_credits")}
                                  for row in report["providers"]]), hide_index=True)
    for warning in report.get("warnings", []):
        st.warning(str(warning))
    quality = data.status("quality")
    if quality:
        st.caption(f'Last validated data update · {time_label(quality.get("last_successful_update") or quality.get("generated_at"), data.zone, full=True)}')


def render_settings(data):
    from src.phase2.config import API_MODES, current_api_mode, save_api_mode

    st.title("Settings")
    section("API management", "Mode changes apply to the local background worker. Odds collection has a separate configuration.")
    current = current_api_mode(data.service)
    options = list(API_MODES)
    with st.form("cp_api_mode_form"):
        mode = st.selectbox("API usage mode", options, index=options.index(current), format_func=str.title,
                            key="cp_api_mode_choice")
        saved = st.form_submit_button("Save API mode")
    if saved:
        try:
            save_api_mode(data.service, mode)
            current = mode
            st.success(f"{mode.title()} mode saved.")
        except (ValueError, OSError) as error:
            st.error(str(error))
    st.caption(f'{current.title()} mode · Live market provider {"configured" if data.props.market.get("enabled") else "disabled"}')
    active = data.status("automation").get("api_usage_mode")
    if active and active != current:
        st.caption(f'The last worker cycle used {active.title()} mode.')
    elif not active and _running(data):
        st.caption("The running worker has not published an API mode. Restart after an upgrade to apply the new scheduler.")
    _usage(data)
    section("Local media")
    st.caption("Bundled Wikimedia Commons files load locally. Unavailable players and teams use initials or abbreviations.")
    with st.expander("Media sources and licenses"):
        assets = manifest() | manifest(Path(data.settings.media_cache) / "licenses.json")
        for key, asset in assets.items():
            st.markdown(f'**{asset.get("name", key)}** · {asset.get("author", "Creator listed at source")} · '
                        f'[{asset["license"]}]({asset.get("license_url") or asset["source"]}) · [Source]({asset["source"]})'
                        + (f' · {asset["changes"]}' if asset.get("changes") else ""))
    section("Research archive")
    st.caption("Open the original academic reports and the detailed data, automation and learning tools.")
    st.html(link_to("Open research archive", "research", action=True))
