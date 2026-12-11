"""Phase 3 prediction, training, and experimental simulation views."""
from datetime import timedelta
import json
import subprocess
import sys

import pandas as pd
import streamlit as st

from src.phase1.pipeline import rows
from src.phase1.storage import JobBusy, ParquetStore, job_lock, latest, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase2.config import ServiceSettings
from src.phase2.evaluation import REPORT_FILE, build_report, model_versions
from src.phase2.ledger import Ledger
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelError, ModelStore
from src.phase3.distribution import (
    CORRELATION_STATS, DEFAULT_EVENTS, SUPPORTED_TARGETS, OutcomeDistribution, history_from_view,
)
from src.phase3.evidence import production_series, prospective_examples
from src.phase3.jobs import TrainingJournal, next_training, phase3_root
from src.phase3.learning import readiness

SECTIONS = ("Player Forecasts", "Player Performance", "Model Performance", "Learning Activity",
            "Training Controls", "Experimental Simulation")
TEAM_CODES = {value: key for key, value in TEAM_IDS.items()}
LABELS = {
    "minutes": "Minutes", "pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "Three-pointers",
    "stl": "Steals", "blk": "Blocks", "tov": "Turnovers", "fga": "Field goal attempts", "fgm": "Field goals",
    "fg3a": "Three-point attempts", "fta": "Free throw attempts", "ftm": "Free throws",
    "pts_reb": "Points + rebounds", "pts_ast": "Points + assists", "reb_ast": "Rebounds + assists",
    "pts_reb_ast": "Points + rebounds + assists", "stl_blk": "Steals + blocks", "double_double": "Double-double",
    "triple_double": "Triple-double", "usage_pct": "Usage", "oreb": "Offensive rebounds", "dreb": "Defensive rebounds",
    "ft_pct": "Free-throw conversion",
}
LINES = {"pts": 19.5, "reb": 5.5, "ast": 4.5, "minutes": 29.5, "fg3m": 2.5, "pts_reb_ast": 34.5}


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _time(value, zone):
    return timestamp(value).tz_convert(zone).strftime("%b %d · %I:%M %p %Z") if value else "Unavailable"


def _table(records, columns=None, percentages=()):
    frame = pd.DataFrame(records)
    if frame.empty:
        return
    if columns:
        frame = frame.reindex(columns=list(columns)).rename(columns=columns)
    config = {field: st.column_config.NumberColumn(format="percent") for field in percentages}
    st.dataframe(frame, hide_index=True, column_config=config, width="stretch")


def _select(frame, field, label, key):
    if frame.empty or field not in frame:
        return frame
    options = sorted(frame[field].dropna().unique().tolist())
    selected = st.selectbox(label, ["All", *options], key=key)
    return frame if selected == "All" else frame.loc[frame[field].eq(selected)]


def _commit_key(view, *tables):
    return tuple(part.name for part in view.commits if any((part / f"{table}.parquet").exists() for table in tables))


@st.cache_resource(max_entries=4, show_spinner=False)
def _historical_boxes(root, commits, cutoff):
    view = ParquetStore(root).view()
    data = history_from_view(view, cutoff)
    columns = list(dict.fromkeys([
        "player_id", "player_name", "game_id", "game_date", "home", "opponent", "opponent_id", "season",
        "played", *LABELS, "observed_at", "completed_at", "published_at",
    ]))
    if data.empty:
        return data
    game_dates = pd.to_datetime(data.game_date.astype("string").str[:10], errors="coerce").dropna()
    day = timestamp(cutoff).tz_convert("America/New_York").tz_localize(None).normalize()
    visible = data.loc[game_dates.loc[game_dates.lt(day)].index, [field for field in columns if field in data]]
    return visible.assign(game_date=game_dates.reindex(visible.index))


@st.cache_resource(max_entries=4, show_spinner=False)
def _donor_model(root, commits, cutoff):
    return OutcomeDistribution.fit(_historical_boxes(root, commits, cutoff), cutoff=cutoff)


def _history(root, view, cutoff):
    return _historical_boxes(root, _commit_key(view, "box_versions", "players"), cutoff)


def _played(data):
    return data.loc[data.played.eq(True)] if "played" in data else data


def _select_player(data, key):
    if data.empty:
        st.info("Verified player-game history is unavailable.")
        return None
    names = (data[["player_id", "player_name"]].dropna().drop_duplicates("player_id", keep="last")
             .sort_values(["player_name", "player_id"]).set_index("player_id").player_name.to_dict())
    if not names:
        st.info("Verified player identifiers and names are unavailable.")
        return None
    return st.selectbox("Player", names, key=key, format_func=lambda pid: f"{names[pid]} · {pid}")


def _projections(player):
    entries = (player.get("context_features") or {}).get("phase3_projections") or {}
    result = []
    for market, estimates in entries.items():
        estimates = [estimates] if isinstance(estimates, dict) else estimates
        for estimate in estimates:
            if estimate.get("role") == "shadow":
                continue
            statistic = estimate.get("statistic", market.split(":")[-1])
            result.append(dict(
                statistic=LABELS.get(statistic, statistic), expected=estimate.get("expected", estimate.get("mean", estimate.get("value"))),
                lower=estimate.get("lower"), median=estimate.get("median"), upper=estimate.get("upper"),
                interval_level=estimate.get("interval_level"), version=estimate.get("version", estimate.get("model_version")),
                role=estimate.get("role"), point_statistic=estimate.get("point_statistic", "mean"),
            ))
    return result


def _benchmark(root):
    for name in ("joint.json", "joint-benchmark.json"):
        report = _read(root / "benchmarks" / name)
        if report:
            return report
    return {}


def _threshold(forecast, key, benchmark=None):
    left, center, right = st.columns([2, 1, 1])
    available = forecast.available_targets
    stat = left.selectbox("Statistic", available, index=available.index("pts"),
                          format_func=LABELS.get, key=f"{key}_target")
    operator = center.selectbox("Comparison", (">", ">=", "<", "<="), key=f"{key}_op")
    line = right.number_input("Statistical line", min_value=0., value=LINES.get(stat, 1.5), step=.5, key=f"{key}_line_{stat}")
    result = forecast.threshold(stat, line, operator)
    for column, heading, value in zip(st.columns(4), ("Comparison", "Over", "Under", "Push"),
                                      (result["probability"], result["over"], result["under"], result["push"]), strict=True):
        column.metric(heading, f"{value:.1%}")
    projection = forecast.summary(stat)
    method_n = forecast.quality["effective_sample_size"]
    st.caption(f"Historical distribution scenario, conditional on participation. Expected {projection['mean']:.2f} · "
               f"central 80% interval {projection['lower']:g}–{projection['upper']:g} · "
               f"{forecast.own_games} player games and {forecast.pooled_games} peer games · "
               f"effective donor size {method_n:.1f}.")
    if measured := (benchmark or {}).get("thresholds", {}).get(f"{stat}{operator}{line}"):
        st.caption(f"Chronological threshold benchmark · {measured['n']:,} outcomes · Brier {measured['brier']:.3f} · "
                   f"expected calibration error {measured['ece']:.3f}.")
        with st.expander("Historical threshold calibration"):
            _table(measured.get("calibration"))
    return stat


def _scenario(root, view, cutoff, player_id, *, context=None):
    try:
        return _donor_model(root, _commit_key(view, "box_versions", "players"), cutoff).forecast(
            player_id, context=context)
    except ValueError as error:
        st.info(str(error))
        return None


def _forecasts(root, view, ledger, now, zone, training_root, store):
    games = latest(view.read("games"), ["game_id"])
    if games.empty:
        st.info("An upcoming schedule will appear after the service collects games.")
        return
    tips = pd.to_datetime(games.tipoff_at, utc=True, format="mixed", errors="coerce")
    upcoming = {game["game_id"]: game for game in rows(
        games.loc[games.status.eq("scheduled") & tips.gt(now) & tips.le(now + timedelta(days=7))]
    )}
    if not upcoming:
        st.info("The stored schedule has no upcoming games in the next seven days.")
        return
    game_id = st.selectbox("Upcoming game", sorted(upcoming, key=lambda gid: upcoming[gid]["tipoff_at"]),
                           format_func=lambda gid: f"{upcoming[gid]['away_team']} at {upcoming[gid]['home_team']} · "
                                                   f"{_time(upcoming[gid]['tipoff_at'], zone)}",
                           key="phase3_game")
    game = upcoming[game_id]
    snapshot = ledger.snapshot_players(game_id)
    if not snapshot:
        st.info("Pregame roster snapshot pending for this matchup.")
        return
    players = {int(player["player_id"]): player for player in snapshot}
    player_id = st.selectbox("Player", sorted(players, key=lambda pid: players[pid].get("player_name") or str(pid)),
                             format_func=lambda pid: f"{players[pid].get('player_name') or pid} · "
                                                     f"{TEAM_CODES.get(players[pid].get('team_id'), 'Unknown team')}",
                             key="phase3_forecast_player")
    player = players[player_id]
    context = player.get("context_features") or {}
    home = player.get("team_id") == game["home_team_id"]
    opponent = game["away_team"] if home else game["home_team"]
    left, middle, right = st.columns(3)
    left.metric("Opponent", opponent)
    middle.metric("Availability", str(player.get("availability") or "Unknown").replace("_", " ").title())
    right.metric("Last saved prediction", _time(player.get("created_at"), zone))
    st.caption(f"Scheduled tipoff · {_time(game['tipoff_at'], zone)} · {player.get('stage', 'pregame').title()} snapshot")
    out = str(player.get("availability") or "").lower() in {"out", "confirmed_unavailable"}
    if out or player.get("eligibility") != "eligible":
        reason = str(player.get("reason") or player.get("eligibility") or "unknown").replace("_", " ")
        st.info(f"Forecast unavailable for this snapshot. {reason.capitalize()}.")
    else:
        predictions = [entry for entry in ledger.predictions(game_id) if entry["snapshot_id"] == player["snapshot_id"]
                       and entry["player_id"] == player_id and entry.get("kind") == "model"]
        _table(
            predictions,
            {"target": "Statistic", "threshold": "Line", "probability": "Saved probability", "model_version": "Model version"},
            percentages=("Saved probability",),
        )
        if projections := _projections(player):
            st.subheader("Saved exact projections")
            _table(projections, {"statistic": "Statistic", "expected": "Point estimate", "point_statistic": "Estimate type", "median": "Median",
                                 "lower": "Lower", "upper": "Upper", "interval_level": "Interval level",
                                 "role": "Model role", "version": "Model version"}, percentages=("Interval level",))
        else:
            st.info("Validated exact projections are unavailable in this snapshot.")
        if predictions:
            with st.expander("Model inputs for this snapshot"):
                version = st.selectbox("Saved model", range(len(predictions)),
                                       format_func=lambda index: f"{predictions[index]['target'].upper()} · "
                                                                 f"{predictions[index]['model_version'][:12]}",
                                       key="phase3_saved_model")
                chosen = predictions[version]
                st.json(chosen.get("features") or {})
                st.caption("These are the stored inputs used for the estimate.")
                try:
                    importance = store.manifest(chosen["model_version"]).get("permutation_importance") or {}
                except (ModelError, OSError, ValueError):
                    importance = {}
                if importance:
                    influential = sorted(importance.items(), key=lambda pair: pair[1], reverse=True)[:12]
                    _table([{"Feature": field, "Permutation importance": score} for field, score in influential])
                    st.caption("Permutation scores describe held-out prediction sensitivity.")
    absent = context.get("confirmed_unavailable_teammate_ids") or []
    st.write(f"Injury report status · {player.get('injury_status') or 'Unknown'} · "
             f"Reported unavailable teammates · {len(absent)}")
    with st.expander("Availability and source freshness"):
        st.json({"snapshot": player.get("freshness") or {}, "unavailable_teammate_ids": absent,
                 "data_warnings": player.get("data_warnings", []), "missing_inputs": player.get("missing_inputs", [])})
    history = _history(root, view, player.get("cutoff_at") or now.floor("min").isoformat())
    if not history.empty:
        recent = _played(history.loc[history.player_id.eq(player_id)]).sort_values("game_date").tail(5)
        if not recent.empty:
            st.subheader("Recent appearances")
            _table(recent, {"game_date": "Game date", "minutes": "Minutes", "pts": "Points", "reb": "Rebounds",
                            "ast": "Assists", "fga": "Field goal attempts"})
    if not out and player.get("eligibility") == "eligible":
        st.subheader("Custom statistical thresholds")
        cutoff = player.get("cutoff_at") or now.floor("min").isoformat()
        forecast = _scenario(root, view, cutoff, player_id,
                             context={"home": home, "opponent": opponent, "opponent_id": player.get("opponent_id")})
        if forecast is not None:
            _threshold(forecast, "phase3_market", _benchmark(training_root))


def _player_history(root, view, now):
    data = _history(root, view, now.floor("min").isoformat())
    player_id = _select_player(data, "phase3_history_player")
    if player_id is None:
        return
    player = _played(data.loc[data.player_id.eq(player_id)]).sort_values("game_date")
    if player.empty:
        st.info("No completed appearances are available.")
        return
    options = [stat for stat in (*CORRELATION_STATS, "fga", "usage_pct") if stat in player]
    selected = st.multiselect("Statistics", options, default=[col for col in ("minutes", "pts", "fga") if col in options],
                              format_func=LABELS.get, key="phase3_history_stats")
    window = st.segmented_control("Recent appearances", (5, 10, 20), default=20, key="phase3_history_window") or 20
    if not selected:
        return
    recent = player.tail(window)
    st.line_chart(recent.set_index("game_date")[selected].rename(columns=LABELS))
    summaries = []
    for count in (5, 10, 20):
        sample = player.tail(count)
        summaries.append({"Window": f"Last {count}", "Appearances": len(sample)} | sample[selected].mean().rename(index=LABELS).to_dict())
    if "season" in player:
        seasons = player.groupby("season", dropna=True)
        summaries.extend({"Window": season, "Appearances": len(group)} | group[selected].mean().rename(index=LABELS).to_dict()
                         for season, group in seasons)
    _table(summaries)
    if "home" in player:
        splits = player.assign(Venue=player.home.map({1: "Home", 0: "Away"})).groupby("Venue")
        _table([{"Venue": name, "Appearances": len(group)} | group[selected].mean().rename(index=LABELS).to_dict()
                for name, group in splits])
    if "opponent" in player:
        opponents = sorted(player.opponent.dropna().astype(str).unique())
        if opponents:
            opponent = st.selectbox("Past opponent", opponents, key="phase3_history_opponent")
            games = player.loc[player.opponent.astype("string").eq(opponent)]
            _table(games.tail(10), {"game_date": "Game date", **{col: LABELS[col] for col in selected}})
    statistic = st.selectbox("Historical threshold statistic", selected, format_func=LABELS.get, key="phase3_history_hit")
    line = st.number_input("At least", min_value=0., value=LINES.get(statistic, 1.0), step=.5, key=f"phase3_history_line_{statistic}")
    available = recent[statistic].dropna()
    hit = f"{available.ge(line).mean():.1%}" if not available.empty else "Unavailable"
    st.caption(f"Observed hit rate · {hit} across {len(available)} recent appearances. "
               f"{sum(recent[col].isna().sum() for col in selected)} selected data cells are missing.")


def _manifest_row(manifest, role):
    metrics = manifest.get("validation_metrics") or manifest.get("metrics") or {}
    if isinstance(metrics.get("validation"), dict):
        metrics = metrics["validation"]
    return {"Role": role, "Target": manifest.get("target_key", manifest.get("target")), "Algorithm": manifest.get("algorithm", manifest.get("model_name")),
            "Version": manifest.get("version", manifest.get("model_version")),
            "Trained through": manifest.get("fitted_through", manifest.get("trained_through")),
            "Validation coverage": manifest.get("validation_coverage"),
            "Validation start": manifest.get("validation_start"), "Validation end": manifest.get("validation_end"),
            "Samples": metrics.get("n", manifest.get("validation_rows")),
            **{field.upper(): metrics.get(field) for field in ("brier", "log_loss", "accuracy", "f1", "roc_auc", "ece", "mae", "rmse", "interval_coverage")}}


def _models(store, service, reports, now, view, ledger):
    champions = store.champions()
    active = []
    for version in champions.values():
        try:
            active.append(store.manifest(version))
        except (ModelError, OSError) as error:
            st.warning(f"An active version could not be read. {error}")
    variants = [_manifest_row(manifest, "Champion") for manifest in active]
    variants += [_manifest_row(manifest, "Challenger") for manifest in store.challengers()]
    if variants:
        frame = pd.DataFrame(variants)
        for field in ("Target", "Algorithm", "Version", "Role"):
            frame = _select(frame, field, field, f"phase3_models_{field}")
        _table(frame)
    else:
        st.info("The Phase 3 registry has no candidates yet. Eligible fixed targets use the archived reference models.")
    with st.expander("Archived academic references"):
        _table([_manifest_row(version, "Academic reference") for version in model_versions(service.model_directory)])
    decisions = store.decisions()
    if decisions:
        st.subheader("Candidate comparisons")
        _table([{"Version": row["version"], "Target": row["target_key"], "Qualified": row["qualified"],
                 "Historical sample": (row.get("historical") or {}).get("n"), "Shadow sample": (row.get("shadow") or {}).get("n"),
                 "Reasons": row.get("reasons") or row.get("historical_reasons") or row.get("shadow_reasons") or []}
                for row in decisions[:30]])
    st.subheader("Prospective evaluation")
    if st.checkbox("Custom evaluation dates", key="phase3_eval_dates_enabled"):
        today = now.tz_convert(service.phase1.timezone).date()
        dates = st.date_input("Evaluation dates", value=(today - timedelta(days=30), today), key="phase3_eval_dates")
        if isinstance(dates, tuple) and len(dates) == 2:
            reports = build_report(ledger, view, now, model_directory=service.model_directory,
                                   date_range=dates, targets=service.targets)
            reports["metrics"] = [row for row in reports.get("metrics", []) if row.get("period") == "custom"]
    metrics = pd.DataFrame(reports.get("metrics", []))
    if metrics.empty:
        st.info("No scored prospective forecasts are available for this period.")
    else:
        for field in ("target", "model_name", "model_version", "stage", "kind", "period"):
            metrics = _select(metrics, field, field.replace("_", " ").title(), f"phase3_prospective_{field}")
        _table(metrics.reindex(columns=["target", "threshold", "model_name", "model_version", "kind", "stage", "period",
                                        "n", "accuracy", "f1", "roc_auc", "brier", "log_loss"]))
        _prospective_charts(metrics, reports)
    if regressions := [manifest for manifest in active if manifest["task"] == "regression"]:
        st.subheader("Prospective projections")
        examples = prospective_examples(ledger)
        comparison = []
        for manifest in regressions:
            predictions = production_series(examples, manifest)
            if predictions.empty:
                continue
            difference = predictions.prediction - predictions.actual
            coverage = predictions.actual.between(predictions.lower, predictions.upper).mean()
            comparison.append({"Statistic": LABELS.get(manifest["target"], manifest["target"]), "Version": manifest["version"],
                               "Samples": len(predictions), "MAE": difference.abs().mean(), "RMSE": (difference ** 2).mean() ** .5,
                               "Bias": difference.mean(), "Interval coverage": coverage})
        if comparison:
            _table(comparison, percentages=("Interval coverage",))
        else:
            st.caption("Scored production projections appear after validated finals.")


def _prospective_charts(metrics, reports):
    fields = ["target", "threshold", "model_version", "kind", "stage"]
    selection = {tuple(row[field] for field in fields) for row in rows(metrics)}
    rolling = [row for row in reports.get("rolling", []) if tuple(row[field] for field in fields) in selection
               and row.get("brier") is not None]
    if rolling:
        frame = pd.DataFrame(rolling).sort_values("date")
        frame["Series"] = frame.target + " · " + frame.stage + " · " + frame.model_version.str[:10]
        st.line_chart(frame, x="date", y="brier", color="Series")
    bins = next((item for item in reports.get("calibration", [])
                 if tuple(item[field] for field in fields) in selection and item.get("bins")), {})
    if bins:
        st.caption(f"Reliability of the {bins['target']} {bins['stage']} model across scored prospective records.")
        st.scatter_chart(pd.DataFrame(bins["bins"]), x="mean_probability", y="observed_frequency")


def _learning(training_root, store, reports, zone, now, learning, quality):
    daily = reports.get("daily", {})
    for col, label, key in zip(st.columns(4), ("Games collected", "Player rows", "Forecasts evaluated", "New labeled examples"),
                                ("collected_games", "player_rows_collected", "predictions_evaluated", "new_training_examples"), strict=True):
        col.metric(label, daily.get(key, "Unavailable"))
    if final := quality.get("latest_completed_game"):
        st.write(f"Last completed game collected · {final['away_team']} at {final['home_team']} · "
                 f"{_time(final.get('tipoff_at'), zone)}")
    st.write(f"Next scheduled training · {_time(next_training(now, zone, learning), zone) if learning.enabled else 'Disabled'}")
    runs = TrainingJournal(training_root).history()
    if runs:
        st.write(f"Most recent training job · {runs[0]['status'].title()} · {_time(runs[0].get('updated_at'), zone)}")
        _table([{**run, "reported_at": _time(run.get("updated_at"), zone),
                 "candidate_count": len(run.get("candidates") or [])} for run in runs],
               {"slot": "Run", "status": "Status", "reported_at": "Updated", "candidate_count": "Candidates",
                "duration_seconds": "Seconds", "reason": "Reason"})
    else:
        st.info("No training jobs have been recorded.")
    st.subheader("Promotion and rollback history")
    _table(store.history(), {"target_key": "Model slot", "action": "Action", "at": "Recorded",
                             "previous_version": "Previous version", "active_version": "Active version", "reason": "Reason"})
    st.subheader("Possible drift")
    reports = sorted((training_root / "drift").glob("*.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    _table([_read(path) for path in reports[:20]], {"target_key": "Target", "version": "Version", "status": "Status",
                                                   "recent_end": "Window end", "signals": "Signals"})
    if not reports:
        st.caption("No drift windows have been recorded.")


def _launch_training(root, training_root):
    log = training_root / "training.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as handle:
        subprocess.Popen([sys.executable, "-m", "src.phase3", "--root", str(root.resolve()), "train"],
                         stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)


def _controls(root, training_root, store, reports, learning, view, now):
    journal = TrainingJournal(training_root)
    check = readiness(view, journal, learning, now)
    prospective = reports.get("training_readiness", {})
    left, middle, right = st.columns(3)
    left.metric("New verified games", check["new_games"])
    middle.metric("New played appearances", check["new_appearances"])
    right.metric("Labeled prospective examples", prospective.get("labeled_examples", "Unavailable"))
    st.write(f"Training readiness · {'Ready' if check['ready'] else check.get('reason', 'Pending')}")
    st.caption(f"Runs require {learning.minimum_new_games} new verified games and "
               f"{learning.minimum_new_appearances} new played appearances. Forecasts and training use separate locks.")
    with st.expander("Training readiness details"):
        st.json({"box_score_readiness": check, "prospective_readiness": prospective})
    if st.button("Start candidate training", key="phase3_train"):
        try:
            with job_lock(journal.lock_root):
                _launch_training(root, training_root)
        except JobBusy:
            st.info("A training job is already active.")
        except OSError as error:
            st.error(f"The training worker could not start. {error}")
        else:
            st.success("Training requested. Check Learning Activity for the worker result.")
    champions = store.champions()
    if not champions:
        return
    st.subheader("Restore a previous champion")
    with st.form("phase3_rollback"):
        slot = st.selectbox("Production model slot", sorted(champions))
        shown_version = champions[slot]
        st.caption(f"Current artifact · {shown_version}")
        reason = st.text_input("Rollback reason")
        confirmed_version = st.text_input("Enter the displayed artifact version to confirm")
        submit = st.form_submit_button("Restore champion")
    if not submit:
        return
    if confirmed_version.strip() != shown_version or not reason.strip():
        st.error("Enter a reason and the displayed artifact version.")
        return
    try:
        restored = store.rollback(slot, reason.strip(), expected_version=shown_version)
    except (JobBusy, ModelError, OSError) as error:
        st.error(f"Rollback did not complete. {error}")
    else:
        if restored:
            st.success("The rollback was recorded.")
        else:
            st.warning("The active version changed. Reload the slot before trying again.")


def _simulation(root, view, now, training_root, learning):
    st.caption("Experimental statistical scenarios use intact verified box scores and are conditional on participation.")
    cutoff = now.floor("min").isoformat()
    player_id = _select_player(_history(root, view, cutoff), "phase3_sim_player")
    if player_id is None:
        return
    forecast = _scenario(root, view, cutoff, player_id)
    if forecast is None:
        return
    benchmark = _benchmark(training_root)
    stat = _threshold(forecast, "phase3_sim_market", benchmark)
    left, right = st.columns(2)
    n = left.number_input("Simulated outcomes", min_value=100, max_value=100_000, step=100,
                          value=max(100, min(100_000, learning.experimental_simulations)), key="phase3_sim_count")
    seed = right.number_input("Random seed", min_value=0, value=42, step=1, key="phase3_sim_seed")
    sample = forecast.simulate(int(n), seed=int(seed))
    frequencies = sample[stat].value_counts(normalize=True).sort_index()
    st.bar_chart(frequencies.rename("Simulated frequency"))
    with st.expander("Correlations across statistical outcomes", expanded=False):
        st.dataframe(forecast.correlations().rename(index=LABELS, columns=LABELS).round(2))
    label = st.selectbox("Joint statistical event", list(DEFAULT_EVENTS), key="phase3_sim_events",
                         format_func=lambda key: " and ".join(f"{LABELS[stat]} {operator} {line:g}"
                                                            for stat, operator, line in DEFAULT_EVENTS[key]))
    event = DEFAULT_EVENTS[label]
    baseline = _donor_model(root, _commit_key(view, "box_versions", "players"), cutoff).forecast(player_id, empirical=True)
    left, right = st.columns(2)
    left.metric("Conditioned joint probability", f"{forecast.joint(event):.1%}")
    right.metric("Observed prior joint hit rate", f"{baseline.joint(event):.1%}")
    if measured := benchmark.get("joint", {}).get(label):
        st.subheader("Historical joint validation")
        st.caption(f"Recorded span · {benchmark['start']} to {benchmark['end']}")
        _table([{"method": key, **values} for key, values in measured.items()],
               {"method": "Method", "n": "Outcomes", "observed_rate": "Observed hit rate", "brier": "Brier",
                "log_loss": "Log loss", "ece": "Calibration error"})
    else:
        st.caption("Historical joint validation is available after running the local benchmark.")


@st.fragment(run_every=30)
def render_phase3(service=None):
    service = service or ServiceSettings.load()
    root, zone = service.phase1.root, service.phase1.timezone
    training_root = phase3_root(root, service.environment)
    learning = LearningSettings.load(service.learning_config)
    store = ModelStore(root, environment=service.environment)
    ledger = Ledger(root, environment=service.environment)
    view = ParquetStore(root).view()
    now = timestamp(utc_now())
    if service.environment == "simulation":
        st.warning("Simulation store")
    current = st.segmented_control("Phase 3", SECTIONS, default=SECTIONS[0], key="phase3_section") or SECTIONS[0]
    st.subheader(current)
    reports = _read(root / REPORT_FILE)
    if current == SECTIONS[0]:
        _forecasts(root, view, ledger, now, zone, training_root, store)
    elif current == SECTIONS[1]:
        _player_history(root, view, now)
    elif current == SECTIONS[2]:
        _models(store, service, reports, now, view, ledger)
    elif current == SECTIONS[3]:
        _learning(training_root, store, reports, zone, now, learning, _read(root / "quality.json"))
    elif current == SECTIONS[4]:
        _controls(root, training_root, store, reports, learning, view, now)
    else:
        _simulation(root, view, now, training_root, learning)
