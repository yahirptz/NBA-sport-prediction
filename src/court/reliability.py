"""Expose live paired evidence and chronological research on Model Performance."""
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from src.court.components import empty, label, link_to, metric_tiles, number, pct, section, time_label
from src.court.data import STATS
from src.phase1.storage import timestamp
from src.phase3.deployment import ModelStore
from src.phase3.jobs import TrainingJournal, phase3_root, read_json
from src.phase44.audit import _event, _pregame, classification_metrics
from src.phase5.store import AnalysisStore
from src.phase61.history import prediction_history


ARTIFACTS = Path(__file__).resolve().parents[2] / "docs" / "phase62"
MARKETS = STATS | {"game_total": "Game total", "team_total": "Team total",
                   "pra": "Points + rebounds + assists", "pts_reb_ast": "Points + rebounds + assists"}
PERIODS = {"full": "Full game", "full_game": "Full game", "q1": "First quarter", "q2": "Second quarter",
           "q3": "Third quarter", "q4": "Fourth quarter", "h1": "First half", "h2": "Second half"}


def _name(market):
    return MARKETS.get(market, label(market))


def _score_row(name, scores):
    return {"Model": name, "Scored": scores.get("n", 0), "Brier": scores.get("brier"),
            "Log loss": scores.get("log_loss"), "Calibration error": scores.get("ece"),
            "ROC-AUC": scores.get("roc_auc"), "Accuracy": scores.get("accuracy"),
            "Precision": scores.get("precision"), "Recall": scores.get("recall")}


def _calibration(scores):
    bins = [row for row in scores.get("reliability", ()) if row["n"]]
    if not bins:
        return
    fixed = []
    for row in bins:
        interval = row.get("observed_rate_day_interval")
        fixed.append({"Forecast": f'{row["lower"]:.0%}–{row["upper"]:.0%}', "Scored": row["n"],
                      "Mean prediction": pct(row["forecast"]), "Observed rate": pct(row["actual"]),
                      "Observed interval": f'{pct(interval[0])}–{pct(interval[1])}' if interval and interval[0] is not None else "—"})
    points = [{"Mean forecast": row["forecast"], "Ideal": row["forecast"], "Observed": row["actual"]} for row in bins]
    if len(points) > 1:
        st.line_chart(pd.DataFrame(points).set_index("Mean forecast"), y_label="Observed rate")
    st.dataframe(fixed, hide_index=True, width="stretch")


def _recent_production(data):
    section("Recent production forecasts")
    days = st.selectbox("Recent window", (7, 14, 30), index=1, format_func=lambda value: f"Last {value} days")
    after = (data.date - timedelta(days=days - 1)).isoformat()
    by_market = defaultdict(dict)
    for row in data.ledger.predictions(official_only=True, since=after):
        if (row["kind"] == "model" and row.get("evaluation_status") == "evaluated" and _pregame(row)
                and row.get("evaluated_at") and timestamp(row["evaluated_at"]) <= data.now):
            by_market[row["target"]].setdefault(_event(row), row)
    if not by_market:
        empty("No recent verified production outcomes", "Calibration appears after production forecasts are settled.")
        return
    markets = sorted(by_market, key=_name)
    market = st.selectbox("Production market", markets, format_func=_name)
    scores = classification_metrics(list(by_market[market].values()))
    metric_tiles([("Scored", scores["n"]), ("Accuracy", pct(scores["accuracy"])),
                  ("Brier score", number(scores.get("brier"), decimals=4)),
                  ("Log loss", number(scores.get("log_loss"), decimals=4))])
    _calibration(scores)


def _shadows(data):
    from src.phase62.shadows import shadow_summary

    report = shadow_summary(data.root, data.service.environment, now=data.now)
    section("Prospective production versus experiment")
    metric_tiles([("Captured games", report.get("games", 0)),
                  ("Full-game pairs", report.get("full_pairs", 0)),
                  ("Period pairs", report.get("period_pairs", 0)),
                  ("Settled conditions", report.get("settled", 0)),
                  ("Pending conditions", report.get("pending", 0)),
                  ("Voided conditions", report.get("void", 0))])
    st.caption("Full-game pairs use the production estimate for the same condition. Period pairs use the comparator listed for each condition.")
    v63 = report.get("v63") or {}
    st.caption(f'V6.3 opportunity simulation · {v63.get("games", 0):,} games · {v63.get("captured", 0):,} forecasts · '
               f'{v63.get("settled", 0):,} verified results')
    v64 = report["v64"]
    section("V6.4 period specialists")
    metric_tiles([("Captured games", v64["games"]), ("Forecasts", v64["captured"]), ("Settled", v64["settled"]),
                  ("Pending", v64["pending"]), ("Voided", v64["void"])])
    markets = report.get("markets") or ()
    if not markets:
        empty("No matched shadow results yet", "Saved experiments receive scores when a verified result is available.")
        return
    rows = []
    for row in markets:
        paired = row.get("paired_brier") or {}
        interval = paired.get("day_block_95_interval")
        matched_v62 = (row.get("matched_v62") or {}).get("paired_brier") or {}
        matched_v63 = (row.get("matched_v63") or {}).get("paired_brier") or {}
        rows.append({"Period": PERIODS.get(row.get("period"), label(row.get("period"))), "Market": _name(row.get("market")),
                     "Line": f'{row["operator"]} {row["threshold"]:g}', "Experiment": label(row.get("challenger")),
                     "Reference": label(row.get("reference_kind")), "Captured": row.get("captured", 0),
                     "Scored": row.get("n", 0), "Dates": row.get("dates", 0),
                     "Reference Brier": (row.get("reference") or {}).get("brier"),
                     "Experiment Brier": (row.get("experimental") or {}).get("brier"),
                     "Brier change": paired.get("delta"),
                     "95% interval": " to ".join(f"{bound:+.4f}" for bound in interval) if interval else "—",
                     "Matched V6.2 results": matched_v62.get("n"), "Brier change vs V6.2": matched_v62.get("delta"),
                     "Matched V6.3 results": matched_v63.get("n"), "Brier change vs V6.3": matched_v63.get("delta")})
    st.dataframe(rows, hide_index=True, width="stretch")
    scored = [index for index, row in enumerate(markets) if row.get("n")]
    if scored:
        index = st.selectbox("Paired calibration", scored,
                             format_func=lambda item: " · ".join(rows[item][field] for field in ("Period", "Market", "Line", "Experiment")))
        series = markets[index]
        choice = st.radio("Chart model", ("reference", "experimental"), horizontal=True, format_func=label)
        _calibration(series.get(choice) or {})


def _historical():
    section("Chronological model comparisons", "Retrospective tests with held-out game dates")
    report = read_json(ARTIFACTS / "model-benchmarks.json")
    historical = report.get("historical") or {}
    if not historical:
        empty("Model comparison unavailable", "The local chronological benchmark produces a report for this panel.")
        return
    key = st.selectbox("Historical market", tuple(historical), format_func=_name)
    market = historical[key]
    st.caption(f'{market.get("rows", 0):,} matched observations across {market.get("dates", 0)} game dates')
    approaches = market.get("approaches") or {}
    st.dataframe([_score_row(label(name), results.get("metrics", results)) for name, results in approaches.items()],
                 hide_index=True, width="stretch")
    if approaches:
        selected = st.selectbox("Calibration curve", tuple(approaches), format_func=label)
        model = approaches[selected]
        _calibration(model.get("metrics", model))
    skipped = report.get("unavailable_approaches")
    if skipped:
        st.caption("Unavailable model families · " + ", ".join(str(name) for name in skipped))
    st.caption("The live prospective panel uses separately frozen estimates.")


def _joint_and_learning(data):
    section("Published AI research")
    history = prediction_history(AnalysisStore(data.root, data.service.environment), zone=data.zone, as_of=data.now)
    metrics = history["summary"]
    metric_tiles([("Published", metrics["published"]), ("Settled", metrics["settled"]),
                  ("Observed success", pct(metrics["rate"])), ("Brier", number(metrics.get("brier"), decimals=4))])
    st.html(link_to("Open AI Prediction History", "ai-research", section="history"))
    report = read_json(ARTIFACTS / "joint-evidence.json")
    if report.get("feeds"):
        st.dataframe([{"Archive": label(name), "Scored": result["original"]["n"],
                       "Original Brier": result["original"].get("brier"),
                       "Independence Brier": result["independence"].get("brier"),
                       "Chronological candidate rows": result["chronological_shrinkage"]["shrunk"]["n"]}
                      for name, result in report["feeds"].items()], hide_index=True, width="stretch")

    section("Training and model decisions")
    environment = data.service.environment
    runs = TrainingJournal(phase3_root(data.root, environment)).history(20)
    if runs:
        st.dataframe([{"Date": time_label(row.get("updated_at"), data.zone, full=True), "Status": label(row.get("status")),
                       "New games": row.get("new_games"), "New appearances": row.get("new_appearances"),
                       "Candidates": len(row.get("candidates") or ()), "Reason": row.get("reason")}
                      for row in runs], hide_index=True, width="stretch")
    decisions = ModelStore(data.root, environment=environment).history()
    if decisions:
        st.dataframe([{"Date": time_label(row.get("recorded_at"), data.zone, full=True), "Market": row.get("target_key"),
                       "Decision": label(row.get("action")), "Reason": row.get("reason")}
                      for row in reversed(decisions[-20:])], hide_index=True, width="stretch")
    errors = read_json(ARTIFACTS / "error-analysis.json")
    if errors:
        st.caption("The implementation report includes the archived error breakdown and its evidence limits.")


def render_reliability(data):
    st.header("Prediction Reliability")
    st.html(link_to("Model Performance overview", "performance"))
    scope = st.segmented_control("Evidence scope", ["Prospective", "Chronological tests", "Learning and AI"],
                                 default="Prospective")
    if scope == "Chronological tests":
        _historical()
    elif scope == "Learning and AI":
        _joint_and_learning(data)
    else:
        _shadows(data)
        _recent_production(data)
