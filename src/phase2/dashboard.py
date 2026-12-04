"""Read-only Streamlit views for autonomous predictions and service activity."""
from datetime import timedelta
import json

import pandas as pd
import streamlit as st

from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, latest, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase2.__main__ import service_status
from src.phase2.config import ServiceSettings
from src.phase2.evaluation import REPORT_FILE, build_report
from src.phase2.ledger import Ledger
from src.phase2.runtime import usage_for
from src.phase2.scheduler import pregame_jobs

TEAMS = {identifier: code for code, identifier in TEAM_IDS.items()}
SECTIONS = ("Today's Predictions", "Upcoming Games", "Prediction History", "Model Performance",
            "Error Analysis", "Data Pipeline", "API Usage", "Learning Activity")


def _time(value, settings):
    return timestamp(value).tz_convert(settings.phase1.timezone).strftime("%b %d · %I:%M %p %Z") if value else "Unavailable"


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _table(records, columns, settings, *, times=(), percentages=()):
    frame = pd.DataFrame(records).reindex(columns=list(columns))
    if frame.empty:
        return
    for name in times:
        frame[name] = frame[name].astype(object).where(frame[name].notna(), None).map(lambda stamp: _time(stamp, settings))
    st.dataframe(frame.rename(columns=columns), hide_index=True, column_config={
        columns[name]: st.column_config.NumberColumn(format="percent") for name in percentages if name in columns
    })


def _market(row):
    return f"{row['target'].upper()} {row.get('operator', '≥')} {row['threshold']:g}"


def _filter(frame, column, label, key):
    if frame.empty or column not in frame:
        return frame
    choices = sorted(frame[column].dropna().unique().tolist())
    choice = st.selectbox(label, ["All", *choices], key=key)
    return frame if choice == "All" else frame.loc[frame[column].eq(choice)]


def _today(games, ledger, now, settings):
    date = now.tz_convert(settings.phase1.timezone).date()
    today = [game for game in games if game.get("tipoff_at") and
             timestamp(game["tipoff_at"]).tz_convert(settings.phase1.timezone).date() == date]
    if not today:
        st.info("No matchups are available for today in the local schedule.")
        return
    game_index = {game["game_id"]: game for game in today}
    gid = st.selectbox("Game", game_index, format_func=lambda key: (
        f"{game_index[key]['away_team']} at {game_index[key]['home_team']} · {_time(game_index[key]['tipoff_at'], settings)}"
    ))
    game = game_index[gid]
    tracked = next(iter(ledger.games(gid)), {})
    st.write(f"Game status · {game['status'].replace('_', ' ').title()}  |  "
             f"Final prediction · {tracked.get('lifecycle', 'pending').replace('_', ' ').title()}")
    if tracked.get("locked_at"):
        st.caption(f"Lock time · {_time(tracked['locked_at'], settings)}")
    players = pd.DataFrame(ledger.snapshot_players(gid))
    if players.empty:
        st.info("The service has no pregame snapshot for this matchup.")
        return
    predictions = pd.DataFrame(ledger.predictions(gid))
    if not predictions.empty:
        predictions = predictions.loc[predictions.kind.eq("model") &
                                      predictions.snapshot_id.eq(players.snapshot_id.max())].copy()
        if not predictions.empty:
            predictions["target_label"] = [_market(row) for row in rows(predictions)]
    players["team_code"] = players.team_id.map(TEAMS)
    players = _filter(players, "team_code", "Team", "engine_today_team")
    players = _filter(players, "player_name", "Player", "engine_today_player")
    if not predictions.empty:
        predictions = _filter(predictions.loc[predictions.player_id.isin(players.player_id)], "target_label",
                              "Target", "engine_today_target")
    _table(rows(players), {"player_name": "Player", "team_code": "Team", "injury_status": "Report status",
                          "availability": "Availability", "eligibility": "Eligibility", "reason": "Reason",
                          "data_warnings": "Data warnings"}, settings)
    if not predictions.empty:
        _table(rows(predictions), {"player_name": "Player", "target_label": "Target", "probability": "Probability",
                                  "model_name": "Model", "created_at": "Saved (Central)", "stage": "Snapshot",
                                  "official": "Official"}, settings, times=("created_at",), percentages=("probability",))
    st.caption("Probabilities are conditional on participation. Missing availability is shown explicitly.")
    snapshots = ledger.snapshots(gid)
    if snapshots:
        freshness = snapshots[-1]["freshness"]
        st.write(f"Schedule last obtained · {_time(freshness.get('schedule_at'), settings)}")
        with st.expander("Source freshness and saved inputs"):
            st.json(freshness)


def _upcoming(games, ledger, automation, now, settings):
    counts = {row["game_id"]: row for row in ledger.coverage(latest_only=True)}
    started = {row["game_id"] for row in ledger.coverage() if row["stage"] == "initial"}
    records = []
    horizon = now + timedelta(days=7)
    for game in games:
        stamp = timestamp(game["tipoff_at"]) if game.get("tipoff_at") else None
        if game["status"] != "scheduled" or stamp is None or not now < stamp <= horizon:
            continue
        saved = counts.get(game["game_id"], {})
        planned = next((job for job in automation.get("pending_jobs", []) if job["game_id"] == game["game_id"]
                        and timestamp(job["due_at"]) > now), None)
        pending = planned["due_at"] if planned else next(
            (job.due_at for job in pregame_jobs(game, settings) if timestamp(job.due_at) > now), None)
        reports = ledger.snapshots(game["game_id"]) if saved else []
        freshness = reports[-1]["freshness"] if reports else {}
        teams = freshness.get("teams", {})
        injury_times = [row.get("injury_report_at") for row in teams.values() if row.get("injury_report_at")]
        records.append(game | {"minutes_remaining": int((stamp - now).total_seconds() / 60), "next": pending,
                               "injury_at": max(injury_times, default=None), "initial": game["game_id"] in started,
                               "coverage": saved.get("coverage")})
    if not records:
        st.info("No upcoming matchups are available in the next seven days.")
    _table(records, {"away_team": "Away", "home_team": "Home", "tipoff_at": "Scheduled (Central)",
                     "minutes_remaining": "Minutes to tipoff", "next": "Next window (Central)",
                     "injury_at": "Latest saved injury report", "coverage": "Prediction coverage", "initial": "Initial saved"},
           settings, times=("tipoff_at", "next", "injury_at"), percentages=("coverage",))


def _history(ledger, now, settings):
    today = now.tz_convert(settings.phase1.timezone).date()
    selected = st.date_input("Game date range", value=(today - timedelta(days=14), today), key="engine_history_dates")
    if not isinstance(selected, tuple) or len(selected) != 2:
        st.info("Select both dates.")
        return
    official = st.checkbox("Official pregame snapshots only", value=True, key="engine_official")
    forecasts = [row | {"target_label": _market(row), "team_code": TEAMS.get(row["team_id"]),
                         "local_date": timestamp(row["scheduled_tipoff_at"]).tz_convert(settings.phase1.timezone).date()}
                 for row in ledger.predictions(official_only=official, since=selected[0])
                 if row["kind"] == "model"]
    frame = pd.DataFrame([row for row in forecasts if selected[0] <= row["local_date"] <= selected[1]])
    if frame.empty:
        st.info("No prospective predictions match these dates.")
        return
    for name, label in (("target_label", "Target"), ("player_name", "Player"), ("team_code", "Team"), ("model_name", "Model")):
        frame = _filter(frame, name, label, f"engine_history_{name}")
    _table(rows(frame), {"local_date": "Game date", "game_id": "Game ID", "player_name": "Player", "team_code": "Team",
                         "target_label": "Target", "predicted_class": "Prediction", "probability": "Probability",
                         "actual_value": "Actual stat", "outcome": "Actual outcome", "correct": "Correct", "brier": "Brier error",
                         "created_at": "Saved (Central)", "model_version": "Model version", "evaluation_status": "Evaluation"},
           settings, times=("created_at",), percentages=("probability",))


def _performance(report, ledger, view, now, settings):
    st.caption("Prospective evaluation only. Original research metrics are in Model Comparison and External Validation.")
    custom = st.checkbox("Custom date range", key="engine_custom")
    if custom:
        today = now.tz_convert(settings.phase1.timezone).date()
        dates = st.date_input("Performance dates", value=(today - timedelta(days=30), today), key="engine_metrics_dates")
        if isinstance(dates, tuple) and len(dates) == 2:
            report = build_report(ledger, view, now, model_directory=settings.model_directory, date_range=dates,
                                  targets=settings.targets)
    metrics = pd.DataFrame(report.get("metrics", []))
    if metrics.empty:
        st.info("Performance and calibration appear when a saved pregame prediction has a validated final result.")
        return
    if custom and "custom" not in set(metrics.period):
        st.info("No prospective evaluations fall in the selected interval.")
        return
    period = st.selectbox("Period", ["custom"] if custom else sorted(set(metrics.period)))
    metrics = metrics.loc[metrics.period.eq(period)]
    for column, label in (("target", "Statistic"), ("stage", "Snapshot type")):
        metrics = _filter(metrics, column, label, f"engine_performance_{column}")
    _table(rows(metrics), {"target": "Target", "threshold": "Threshold", "operator": "Comparison", "model_name": "Model / baseline",
                           "model_version": "Version", "stage": "Snapshot", "n": "Sample size", "accuracy": "Accuracy",
                           "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "brier": "Brier",
                           "log_loss": "Log loss", "prevalence": "Prevalence", "predicted_positive_rate": "Predicted positive rate",
                           "tp": "TP", "tn": "TN", "fp": "FP", "fn": "FN"}, settings)
    if not metrics.empty:
        market = metrics.iloc[0]
        def selected(row):
            return all(row[key] == market[key] for key in ("target", "threshold", "model_name", "model_version", "stage"))
        matched = [entry for entry in report.get("calibration", []) if selected(entry)]
        if matched and matched[0]["bins"]:
            item = matched[0]
            st.subheader("Calibration")
            st.caption(f"All recorded games · {item['n']} outcomes · ECE {item['expected_calibration_error']:.3f}")
            st.scatter_chart(pd.DataFrame(item["bins"]), x="mean_probability", y="observed_frequency")
            st.dataframe(pd.DataFrame(item["bins"]), hide_index=True)
        rolling = [row for row in report.get("rolling", []) if selected(row)]
        if rolling:
            st.subheader("Rolling performance")
            frame = pd.DataFrame(rolling).set_index("date")
            st.line_chart(frame[["accuracy", "brier", "roc_auc", "f1", "missing_input_frequency"]].astype(float))
            st.bar_chart(frame["n"])
    if coverage := ledger.coverage(latest_only=True):
        st.subheader("Prediction coverage by game")
        coverage_frame = pd.DataFrame(coverage).tail(100)
        st.dataframe(coverage_frame, hide_index=True)
        if "coverage" in coverage_frame and "game_date" in coverage_frame:
            st.line_chart(coverage_frame.groupby("game_date").coverage.mean())


def _errors(report, settings):
    frame = pd.DataFrame(report.get("errors", []))
    if frame.empty:
        st.info("No evaluated prospective predictions are available for error analysis.")
        return
    frame = _filter(frame, "dimension", "Grouping", "engine_errors_group")
    frame = _filter(frame, "target", "Statistic", "engine_errors_target")
    st.caption("Signed error is predicted probability minus observed outcome. Direction is shown when the game-level interval supports it.")
    _table(rows(frame), {"dimension": "Grouping", "group": "Cohort", "target": "Target", "stage": "Snapshot",
                         "model_version": "Model version", "n": "Outcomes", "games": "Games", "signed_error": "Signed error",
                         "brier": "Brier", "direction": "Direction", "game_mean_error_interval": "Game-level interval"}, settings)


def _pipeline(status, settings):
    quality, automation = status.get("quality", {}), status.get("automation", {})
    st.write(f"Background service · {status['service'].get('status', 'stopped').title()}")
    st.write(f"Latest successful data update · {_time(quality.get('last_successful_update'), settings)}")
    game = quality.get("latest_completed_game") or {}
    if game:
        st.write(f"Latest completed game · {game['away_team']} at {game['home_team']} · {game['game_date']}")
    st.write(f"Latest injury publication · {_time(quality.get('injuries', {}).get('latest_publication'), settings)}")
    lineups = quality.get("lineups", {})
    st.write(f"Pregame lineup games · {lineups.get('tracked_pregame_games', 0)}")
    st.write(f"Latest pregame lineup retrieval · {_time(lineups.get('latest_pregame_retrieval'), settings)}")
    st.write(f"Missing finals · {len(quality.get('missing_games', []))}")
    for warning in quality.get("warnings", []):
        st.warning(warning)
    st.subheader("Upcoming jobs")
    _table(automation.get("pending_jobs", []), {"game_id": "Game", "stage": "Stage", "due_at": "Due (Central)"}, settings,
           times=("due_at",))
    st.subheader("Recent failed, waiting, or missed jobs")
    _table(automation.get("failed_jobs", []), {"game_id": "Game", "stage": "Stage", "attempted_at": "Attempt (Central)",
                                              "result": "Result", "message": "Details"}, settings, times=("attempted_at",))


def _usage(settings, automation):
    report = usage_for(settings).summary()
    daily, monthly = report["today"], report["month"]
    for tile, label, value in zip(st.columns(4), ("Requests today", "Requests this month", "Estimated credits today", "Cache hit rate"),
                                  (daily["requests"], monthly["requests"], daily["estimated_credits"],
                                   f"{daily['cache_hit_rate']:.1%}" if daily["cache_hit_rate"] is not None else "Unavailable"), strict=True):
        tile.metric(label, value)
    st.write(f"Actual credits · {daily['actual_credits'] if daily['actual_credits'] is not None else 'Unreported by provider'}")
    st.write(f"Duplicates prevented · {daily['duplicate_requests_prevented']}  |  "
             f"Requests avoided by batching · {daily['requests_avoided_by_batch']}")
    for warning in report.get("warnings", []):
        st.warning(warning["message"])
    for key in ("providers", "endpoints"):
        if report.get(key):
            st.subheader(key.title())
            st.dataframe(pd.json_normalize(report[key], sep=" · "), hide_index=True)
    external = [job for job in automation.get("pending_jobs", []) if job["stage"] != "final"]
    st.subheader("Upcoming external collection windows")
    st.caption(f"Next morning schedule refresh · {_time(automation.get('next_morning'), settings)}")
    _table(external, {"game_id": "Game", "stage": "Stage", "due_at": "Due (Central)"}, settings, times=("due_at",))


def _learning(report, settings):
    st.caption("Learning activity tracks new data and labeled examples. The frozen model parameters are unchanged by this service.")
    daily = report.get("daily", {})
    if not daily:
        st.info("No service learning report is available yet.")
        return
    for tile, label, key in zip(st.columns(4), ("Games collected", "Player rows collected", "Predictions evaluated", "Training examples"),
                                ("collected_games", "player_rows_collected", "predictions_evaluated", "new_training_examples"), strict=True):
        tile.metric(label, daily.get(key, 0))
    st.caption(f"Daily report · {daily['date']}")
    _table(report.get("model_versions", []), {"target": "Target", "model_name": "Frozen model", "model_version": "SHA-256",
                                             "trained_at": "Trained at", "role": "Role"}, settings)
    _table(daily.get("observed_error_patterns", []), {"dimension": "Grouping", "group": "Cohort", "direction": "Direction",
                                                      "n": "Outcomes", "games": "Games", "brier": "Brier"}, settings)
    with st.expander("Training readiness", expanded=True):
        st.json(report.get("training_readiness", {}))
    if targets := report.get("targets"):
        with st.expander("Registered targets"):
            st.dataframe(pd.DataFrame(targets), hide_index=True)


@st.fragment(run_every=30)
def render_engine(settings=None):
    settings = ServiceSettings.load() if settings is None else settings
    root = settings.phase1.root
    ledger = Ledger(root, environment=settings.environment)
    now = timestamp(utc_now())
    if settings.environment == "simulation":
        st.warning("Simulation store")
    section = st.segmented_control("Autonomous engine", SECTIONS, selection_mode="single",
                                   default=SECTIONS[0], key="autonomous_section") or SECTIONS[0]
    st.subheader(section)
    status = service_status(root)
    view = ParquetStore(root).view()
    games = []
    if section in SECTIONS[:2]:
        available = latest(view.read("games"), ["game_id"])
        if not available.empty:
            games = rows(available.sort_values("tipoff_at"))
    report = _read(root / REPORT_FILE) if section in {SECTIONS[3], SECTIONS[4], SECTIONS[7]} else {}
    if section == SECTIONS[0]:
        _today(games, ledger, now, settings)
    elif section == SECTIONS[1]:
        _upcoming(games, ledger, status.get("automation", {}), now, settings)
    elif section == SECTIONS[2]:
        _history(ledger, now, settings)
    elif section == SECTIONS[3]:
        _performance(report, ledger, view, now, settings)
    elif section == SECTIONS[4]:
        _errors(report, settings)
    elif section == SECTIONS[5]:
        _pipeline(status, settings)
    elif section == SECTIONS[6]:
        _usage(settings, status.get("automation", {}))
    else:
        _learning(report, settings)
