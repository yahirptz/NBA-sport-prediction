"""Read-only performance and original forecast cards for published AI research."""

from datetime import date
from html import escape
from numbers import Real

import pandas as pd
import streamlit as st

from src.court.ai_learning import _analyst_dashboard, _comparison_dashboard, render_postgame
from src.court.ai_results import _condition, _market
from src.court.components import chip, empty, initials, label, number, pct, team_logo
from src.court.data import STATS, TEAMS
from src.court.media import media_html
from src.phase1.storage import timestamp
from src.phase5.settings import MODES


OUTCOMES = {"won": "Won", "lost": "Lost", "pending": "Pending", "partial": "Pending",
            "push": "Push", "void": "Void", "unavailable": "Pending", "archive": "Archive only"}
TONES = {"won": "good", "lost": "history-loss"}
ROLES = {"primary": "Main forecast", "alternative": "Experimental alternative"}
COHORTS = {"primary": "Main published forecasts", "alternative": "Published experimental alternatives"}
MARKETS = {"moneyline": "Team win", "spread": "Scoring margin", "game_total": "Game total",
           "team_total": "Team total"}


def _category(key):
    return STATS.get(key, MARKETS.get(key, label(key)))


def _leg_category(leg):
    return leg.get("stat") if leg.get("market_type") == "player_prop" else leg.get("market_type")


def _when(value, zone):
    return timestamp(value).tz_convert(zone).strftime("%b %d, %Y · %I:%M %p %Z") if value else "Date unavailable"


def _outcome(status):
    return chip(OUTCOMES.get(status, "Pending"), TONES.get(status, ""))


def _score(game, leg):
    away, home = game.get("away_score"), game.get("home_score")
    if not isinstance(away, Real) or not isinstance(home, Real):
        return ""
    away_team = game.get("away_team") or leg.get("away_team")
    home_team = game.get("home_team") or leg.get("home_team")
    return f"{away_team or 'Away'} {away:g} · {home_team or 'Home'} {home:g}"


def _leg_html(leg, game, settings):
    team = leg.get("team")
    player = leg.get("player_id")
    name = leg.get("player_name") or leg.get("name") or TEAMS.get(team, team) or leg.get("matchup") or _market(leg)
    portrait = media_html(settings, "player", player, f"{name} portrait", initials(name)) if player else ""
    home, away = leg.get("home_team") or game.get("home_team"), leg.get("away_team") or game.get("away_team")
    logos = "".join(team_logo(settings, symbol) for symbol in dict.fromkeys((team,) if team else (away, home)) if symbol)
    actual = leg.get("actual_value")
    expected = leg.get("expected", leg.get("expected_value"))
    facts = " · ".join(part for part in (
        f"Projected {expected:g}" if isinstance(expected, Real) else "",
        f"Actual {actual:g}" if isinstance(actual, Real) else "",
        _score(game, leg),
    ) if part)
    probability = leg.get("probability")
    details = f'<small>{escape(facts)}</small>' if facts else ""
    estimate = f'<small>{pct(probability)} estimated</small>' if probability is not None else ""
    return (f'<li class="cp-history-leg"><div class="cp-history-images">{portrait}{logos}</div>'
            f'<div class="cp-history-condition"><strong>{escape(str(name))}</strong>'
            f'<span>{escape(str(_condition(leg)))}</span>{details}</div>'
            f'<div class="cp-history-outcome">{_outcome(leg.get("status"))}{estimate}</div></li>')


def _card(row, data):
    games = row.get("game_context") or {}
    scheduled = row.get("games") or {}
    legs = "".join(_leg_html(leg, scheduled.get(str(leg["game_id"]), {}) | games.get(str(leg["game_id"]), {}), data.settings)
                   for leg in row["legs"])
    title = row.get("title") or f'{len(row["legs"])}-leg combination'
    mode = MODES.get(row.get("mode"), label(row.get("mode"), "Research"))
    created = _when((row.get("combination") or {}).get("prediction_timestamp") or row.get("created_at")
                    or row["published_at"], data.zone)
    role = row["role"]
    return (f'<article class="cp-history-card" data-outcome="{escape(row.get("status") or "pending")}">'
            f'<header><div>{chip(ROLES.get(role, "Published research"), "experiment" if role == "alternative" else "")}'
            f'<h3>{escape(title)}</h3><p>Generated {escape(created)} · {escape(mode)}</p></div>'
            f'<div class="cp-history-probability">{_outcome(row.get("status"))}'
            f'<strong>{pct(row.get("probability"))}</strong><small>Original probability</small></div></header>'
            f'<ul aria-label="Published selections">{legs}</ul></article>')


def _metrics(summary):
    gap = summary.get("calibration_gap")
    individual = summary["leg_accuracy"]
    items = (
        ("Published predictions", summary["published"]),
        ("Settled predictions", summary["settled"]),
        ("Wins / losses", f'{summary["wins"]} / {summary["losses"]}'),
        ("Observed success rate", pct(summary.get("success_rate"))),
        ("Average predicted probability", pct(summary.get("average_probability"))),
        ("Calibration gap", f'{100 * gap:+.1f} pp' if gap is not None else "—"),
        ("Individual selection accuracy", pct(individual.get("rate"))),
        ("Brier score", number(summary.get("brier"), decimals=4)),
        ("Log loss", number(summary.get("log_loss"), decimals=4)),
    )
    tiles = "".join(f'<div><span>{escape(name)}</span><strong>{escape(str(value))}</strong></div>' for name, value in items)
    st.html(f'<div class="cp-history-metrics" aria-label="Published forecast performance">{tiles}</div>')
    st.caption(f'{summary["scored"]} verified binary outcomes · {individual["n"]} unique graded selections. '
               'Pushes and voids count as settled.')


def _performance(store, result):
    measured = [row for row in result.get("timeline", ()) if row.get("scored")]
    with st.expander("Performance over time and by category", expanded=bool(measured)):
        if measured:
            frame = pd.DataFrame([{"Date": row["date"], "Observed": row["success_rate"],
                                   "Predicted": row["mean_probability"]} for row in measured]).set_index("Date")
            st.line_chart(frame, y_label="Success rate")
        else:
            st.caption("Verified wins and losses will appear in the performance chart.")
        if categories := result.get("categories"):
            st.dataframe([{"Category": _category(key), "Graded selections": row["n"],
                           "Selection accuracy": pct(row.get("rate")),
                           "Average prediction": pct(row["calibration"].get("mean_probability"))}
                          for key, row in categories.items()], hide_index=True, width="stretch")
    _analyst_dashboard(store)
    _comparison_dashboard(store)


def _filter(records):
    modes = sorted({row["mode"] for row in records if row.get("mode")})
    sizes = sorted({len(row["legs"]) for row in records})
    categories = sorted({key for row in records for leg in row["legs"] if (key := _leg_category(leg))}, key=_category)
    with st.expander("Filter predictions", expanded=True):
        a, b, c = st.columns(3)
        status = a.selectbox("Result", ("all", "won", "lost", "pending", "push", "void"),
                             format_func=lambda item: OUTCOMES.get(item, "All predictions"))
        role = b.selectbox("Publication", ("all", *ROLES, "archive"),
                           format_func=lambda item: ROLES.get(item, "Archive only" if item == "archive" else "All published"))
        size = c.selectbox("Number of legs", (None, *sizes), format_func=lambda item: str(item) if item else "Any number")
        a, b = st.columns(2)
        stat = a.selectbox("Statistical category", (None, *categories),
                           format_func=lambda item: _category(item) if item else "All categories")
        mode = b.selectbox("AI analysis mode", (None, *modes),
                           format_func=lambda item: MODES.get(item, label(item, "All modes")))
        a, b = st.columns(2)
        start = a.date_input("From date", value=None)
        end = b.date_input("Through date", value=None)
    if start and end and start > end:
        st.error("Choose an end date on or after the start date.")
        return []
    visible = []
    for row in records:
        day = date.fromisoformat(row["day"])
        outcome = OUTCOMES.get(row.get("status"), "Pending").lower()
        included = row["status"] == "archive" if role == "archive" else row["published_at"] and (role in {"all", row["role"]})
        if (included and (status == "all" or status == outcome)
                and (not size or size == len(row["legs"])) and (not mode or mode == row["mode"])
                and (not stat or any(stat == _leg_category(leg) for leg in row["legs"]))
                and (not start or day >= start) and (not end or day <= end)):
            visible.append(row)
    return visible


def _details(store, row, data):
    with st.expander("Original AI reasoning"):
        reasoning = row.get("reasoning")
        if isinstance(reasoning, str):
            st.write(reasoning)
        elif reasoning:
            st.json(reasoning, expanded=1)
        else:
            st.caption("This publication has no saved reasoning.")
    if row.get("evaluated_at"):
        render_postgame(store, row["run_id"], data.zone, case_id=row["id"])


def render_prediction_history(store, data):
    from src.phase61.history import prediction_history, summarize_records

    archive = prediction_history(store, zone=data.zone, as_of=data.now)
    st.subheader("AI Prediction History")
    main = archive["roles"].get("primary", {}).get("published", 0)
    alternatives = archive["roles"].get("alternative", {}).get("published", 0)
    st.caption(f'{main} main published · {alternatives} experimental alternatives published')
    cohort = st.selectbox("Performance cohort", tuple(COHORTS), format_func=COHORTS.get,
                          index=int(not main and bool(alternatives)))
    performance = summarize_records([row for row in archive["records"] if row["role"] == cohort])
    _metrics(performance["summary"])
    _performance(store, performance)
    records = _filter(archive["records"])
    if not records:
        empty("No predictions match", "Published forecasts will appear here as soon as a research session registers them.")
        return
    page_size = 5
    pages = range(1, (len(records) + page_size - 1) // page_size + 1)
    page = st.selectbox("Results page", pages, key="cp-history-page") if len(pages) > 1 else 1
    for row in records[(page - 1) * page_size:page * page_size]:
        st.html(_card(row, data))
        _details(store, row, data)
