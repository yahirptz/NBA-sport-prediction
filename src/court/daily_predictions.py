"""Read daily NBA forecasts, immutable research and paper results."""

from calendar import Calendar, day_name
from datetime import date, timedelta
from html import escape
from math import isfinite
from numbers import Real
import os
from pathlib import Path
from urllib.parse import urlencode

import altair as alt
import pandas as pd
import streamlit as st

from src.court.components import chip, empty, initials, label, link_to, metric_tiles, number, pct, section, team_logo, time_label
from src.court.data import STATS
from src.court.full_slate import MARKETS, TEAM_CODES
from src.court.media import media_html
from src.court.reliability import _calibration
from src.phase1.storage import timestamp
from src.phase4.market_pricing import american_to_decimal, decimal_to_american
from src.phase5.store import AnalysisBusy, AnalysisStore


VIEW = "daily-predictions"
PERIODS = {"full_game": "Full game", "q1": "First quarter", "q2": "Second quarter", "q3": "Third quarter",
           "q4": "Fourth quarter", "h1": "First half", "h2": "Second half"}
STAT_NAMES = STATS | {"pts_reb_ast": "Points + rebounds + assists", "pra": "Points + rebounds + assists"}
DIRECTIONS = {">": "OVER", "<": "UNDER", ">=": "AT LEAST", "<=": "AT MOST", "=": "EXACTLY", "==": "EXACTLY"}
STATUS_TONES = {"won": "good", "lost": "loss", "pending": "warn", "push": "", "void": ""}
TABS = {"forecasts": "Forecasts", "history": "History", "performance": "Performance"}
PAGE_SIZE = 9
MARKET_LABELS = MARKETS | {"spread": "Spread"}
COUNT_STATS = STAT_NAMES.keys() - {"minutes", "usage_pct"}


def _numeric(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _date(value, default):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return default


def _team(leg):
    return leg.get("team") or TEAM_CODES.get(leg.get("team_id"))


def _label_market(leg):
    market = leg.get("market_type") or "player_prop"
    if market == "player_prop":
        return STAT_NAMES.get(leg.get("stat"), label(leg.get("stat"), "Player statistic"))
    return MARKET_LABELS.get(market, label(market))


def _condition(leg):
    market = leg.get("market_type") or "player_prop"
    team, line = _team(leg), leg.get("threshold")
    direction = DIRECTIONS.get(leg.get("operator"), "")
    if market == "moneyline":
        return f"{team or 'Team'} to win"
    if market == "spread" and _numeric(line):
        verb = "to cover" if leg.get("operator") in {">", ">="} else "to fall short of"
        return f"{team or 'Team'} {verb} {line:+g}"
    if _numeric(line):
        count_stat = market in {"team_total", "game_total"} or market == "player_prop" and leg.get("stat") in COUNT_STATS
        if count_stat and float(line).is_integer():
            if leg.get("operator") == ">=":
                direction, line = "OVER", line - .5
            elif leg.get("operator") == "<=":
                direction, line = "UNDER", line + .5
        if market in {"team_total", "game_total"}:
            return f"{direction} {line:g} {team + ' points' if team else 'total points'}"
        return f"{direction} {line:g} {_label_market(leg)}"
    return _label_market(leg)


def _period(leg):
    return PERIODS.get(leg.get("period") or "full_game", label(leg.get("period")))


def _forecasts(preview, history):
    from src.phase65.slate import forecast_key

    known = {forecast_key(row["legs"]) for row in history}
    preview = sorted(preview, key=lambda row: not row.get("featured"))
    return [*(row | {"_published": True} for row in history),
            *(row | {"_published": False} for row in preview if forecast_key(row["legs"]) not in known)]


def _quote_kind(quote):
    if not quote:
        return None
    if quote.get("price_kind") in {"verified", "verified_quote"} or quote.get("verified_actual") is True:
        return "Verified"
    if quote.get("price_kind") in {"manual", "manual_quote", "reported_quote"} or quote.get("source_kind") == "manual":
        return "Reported"
    return None


def _display_quote(row):
    odds = row.get("odds") or {}
    if row.get("_published") and row.get("status") in {"won", "lost", "push", "void"}:
        return odds.get("original") or odds.get("closing") or odds.get("current")
    return odds.get("current") or odds.get("original") or row.get("market_quote")


def _odds_values(quote):
    if not quote or not _quote_kind(quote):
        return None, None, None
    american, decimal = quote.get("american_odds"), quote.get("decimal_odds")
    try:
        if not _numeric(decimal):
            decimal = american_to_decimal(american)
        if not _numeric(american):
            american = decimal_to_american(decimal)
    except (TypeError, ValueError, ArithmeticError):
        return None, None, None
    return american, decimal, 1 / decimal if decimal > 1 else None


def _fit_prices(rows):
    choice = st.selectbox("Price filter", ("Any price", "Verified +100 to +200", "Custom verified range"), key="cp_daily_price")
    if choice == "Any price":
        return rows
    low, high = 100, 200
    if choice == "Custom verified range":
        left, right = st.columns(2)
        low = left.number_input("Minimum American odds", value=100, step=10, key="cp_daily_odds_low")
        high = right.number_input("Maximum American odds", value=200, step=10, key="cp_daily_odds_high")
    if low > high:
        st.warning("The minimum odds must be at or below the maximum.")
        return []
    output = []
    for row in rows:
        quote = _display_quote(row)
        american, _, _ = _odds_values(quote)
        if _quote_kind(quote) == "Verified" and american is not None and low <= american <= high:
            output.append(row)
    return output


def _scope(rows, *, history=False):
    first, second, third = st.columns(3)
    key = "history" if history else "forecasts"
    kind = first.selectbox("Forecast type", ("All forecasts", "Individual", "Two legs", "Three legs"), key=f"cp_daily_{key}_kind")
    period = second.selectbox("Period", ("All periods", "Full game", "First quarter", "First half", "Mixed periods"),
                              key=f"cp_daily_{key}_period")
    fields = sorted({_label_market(leg) for row in rows for leg in row.get("legs", ())})
    market = third.selectbox("Market", ("All markets", *fields), key=f"cp_daily_{key}_market")
    market_legs = [leg for row in rows for leg in row.get("legs", ()) if market == "All markets" or _label_market(leg) == market]
    lines = sorted({leg["threshold"] for leg in market_legs if _numeric(leg.get("threshold"))
                    and leg.get("market_type") != "moneyline"})
    line = st.selectbox("Threshold", (None, *lines), format_func=lambda value: "Any threshold" if value is None else f"{value:g}",
                        key=f"cp_daily_{key}_threshold") if len(lines) > 1 else None
    status = st.selectbox("Result", ("Any status", "Won", "Lost", "Pending", "Push", "Void"), key="cp_daily_history_status") if history else "Any status"
    sizes = {"Individual": 1, "Two legs": 2, "Three legs": 3}
    picked = []
    for row in rows:
        legs = row.get("legs", ())
        periods = {_period(leg) for leg in legs}
        if kind in sizes and len(legs) != sizes[kind]:
            continue
        if period != "All periods" and period != (next(iter(periods), "") if len(periods) <= 1 else "Mixed periods"):
            continue
        if not any((market == "All markets" or _label_market(leg) == market)
                   and (line is None or leg.get("threshold") == line) for leg in legs):
            continue
        if status != "Any status" and status.lower() != row.get("status"):
            continue
        picked.append(row)
    return picked if history else _fit_prices(picked)


def _leg_media(leg, settings):
    name = leg.get("player_name") or leg.get("name") or _team(leg) or "Game total"
    if player_id := leg.get("player_id"):
        return media_html(settings, "player", player_id, f"{name} portrait", initials(name))
    return team_logo(settings, _team(leg))


def _leg_rows(row):
    settled = (row.get("settlement") or {}).get("legs") or []
    return [(leg, settled[index] if index < len(settled) else {}) for index, leg in enumerate(row.get("legs") or ())]


def _card(row, token, day, tab, data, games):
    status = row.get("status") or "pending"
    card_status = label(status) if row["_published"] else "Pregame preview"
    probability = pct(row.get("probability"))
    legs = _leg_rows(row)
    parts = []
    for leg, result in legs:
        game_id = str(leg.get("game_id"))
        game = games.get(game_id) or (row.get("games") or {}).get(game_id) or leg
        team = _team(leg)
        player = leg.get("player_name") or leg.get("name") or team
        matchup = f'{game.get("away_team")} at {game.get("home_team")}' if game.get("away_team") and game.get("home_team") else ""
        if not player:
            player = matchup or "Game total"
        tip = time_label(leg.get("tipoff_at") or game.get("tipoff_at"), data.zone)
        meta = [_period(leg), tip]
        if game and leg.get("player_id") and matchup:
            meta.insert(0, matchup)
        actual = result.get("actual", result.get("actual_value"))
        if row["_published"]:
            meta.append(label(result.get("status"), "Pending"))
        if _numeric(actual):
            meta.append(f"Actual {actual:g}")
        badge = team_logo(data.settings, team) if team and leg.get("player_id") else ""
        parts.append(f'<div class="cp-daily-leg">{_leg_media(leg, data.settings)}<div><strong>{escape(str(player))}</strong>'
                     f'<p class="cp-daily-line">{escape(_condition(leg))}</p><p class="cp-note">{escape(" · ".join(meta))}</p></div>{badge}</div>')
    quote = _display_quote(row)
    american, decimal, _ = _odds_values(quote)
    if american is None:
        price = '<span class="cp-meta">Price unavailable</span>'
    else:
        price = f'<span class="cp-daily-price">{american:+g} <small>{decimal:.2f} · {_quote_kind(quote)} price</small></span>'
    link = link_to("View breakdown", VIEW, day=day, tab=tab, focus=token)
    name = f"{len(legs)}-leg paper parlay" if len(legs) > 1 else "Individual forecast"
    return (f'<article class="cp-card cp-daily-card"><div class="cp-card-top"><span class="cp-meta">{name}</span>'
            f'{chip(card_status, STATUS_TONES.get(status, "") if row["_published"] else "")}</div>{"".join(parts)}'
            f'<div class="cp-daily-pricing"><div><span class="cp-meta">Model probability</span>'
            f'<strong class="cp-prob">{probability}</strong></div>{price}</div><div class="cp-card-footer">{link}</div></article>')


def _enumerate(rows):
    return {row.get("id") or f"preview-{index}": row for index, row in enumerate(rows)}


def _show_cards(rows, data, games, day, tab):
    indexed = _enumerate(rows)
    pages = (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE
    focused = st.query_params.get("focus")
    default = min(next((index // PAGE_SIZE for index, key in enumerate(indexed) if key == focused), 0) + 1, pages)
    cards = st.container()
    page = st.selectbox("Forecast page", range(1, pages + 1), index=default - 1, key=f"cp_daily_{tab}_page_{day}_{pages}") if pages > 1 else 1
    selection = list(indexed.items())[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]
    cards.html('<div class="cp-card-grid cp-daily-grid">' + ''.join(_card(row, token, day, tab, data, games)
                                                                  for token, row in selection) + '</div>')
    section("Research breakdowns")
    for token, row in selection:
        legs = row.get("legs") or ()
        if not legs:
            continue
        name = f"{len(legs)}-leg paper parlay" if len(legs) > 1 else legs[0].get("player_name") or _team(legs[0]) or "Game forecast"
        title = f"{name} · {_condition(legs[0])}"
        detail = st.expander(title, expanded=token == focused, key=f"cp_daily_{tab}_detail_{token}_{focused}", on_change="rerun")
        if detail.open:
            with detail:
                _breakdown(row, data)


def _history_plot(logs, threshold):
    values = [{"Game": row["game_date"], "Value": row["value"], "Result": label(row.get("outcome")),
               "Game ID": row.get("game_id")} for row in logs[-20:] if row.get("game_date") and _numeric(row.get("value"))]
    if not values:
        return
    bars = alt.Chart(pd.DataFrame(values)).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Game:O", axis=alt.Axis(labelAngle=-36), title=None, sort="ascending"), y=alt.Y("Value:Q", title="Actual"),
        color=alt.Color("Result:N", scale=alt.Scale(domain=["Won", "Lost", "Push", "Hit", "Miss"],
                                                  range=["#63e4ac", "#ff9f9f", "#a8b7d0", "#63e4ac", "#ff9f9f"])),
        tooltip=["Game", "Value", "Result", "Game ID"])
    if _numeric(threshold):
        line = alt.Chart(pd.DataFrame([{"Line": threshold}])).mark_rule(color="#f7c778", strokeDash=[6, 4]).encode(y="Line:Q")
        bars = bars + line
    st.altair_chart(bars.properties(height=195), width="stretch")


def _summary_row(row, title):
    dates = row.get("date_range") or ()
    validation = row.get("validation") or {}
    delta = row.get("difference_from_baseline")
    held_out = (validation.get("holdout") or {}).get("holm_p_value")
    return {"Sample": title, "Hits": row.get("hits", 0), "Scored": row.get("n", 0), "Hit rate": pct(row.get("rate")),
            "Mean": number(row.get("mean")), "Pushes": row.get("pushes", 0),
            "vs. baseline": f"{delta * 100:+.1f} pp" if _numeric(delta) else "—", "Holdout adjusted p": number(held_out, decimals=3),
            "Dates": " – ".join(str(value) for value in dates),
            "Evidence": label(validation.get("status") or row.get("sample_status"), "Descriptive")}


def _trends(packet, leg, key):
    if not packet:
        st.caption("No verified historical trend report was saved for this condition.")
        return
    baseline = packet.get("baseline") or {}
    baseline_row = _summary_row(baseline, "All eligible appearances")
    st.markdown("**Threshold history**")
    samples = [baseline_row, *(_summary_row(item, item["label"]) for item in packet.get("splits", ()))]
    st.dataframe(samples, hide_index=True, width="stretch", height=min(360, 36 * len(samples) + 40))
    if note := packet.get("validation_note"):
        st.caption(note)
    logs = packet.get("logs") or []
    _history_plot(logs, leg.get("threshold"))
    if logs:
        with st.expander("Verified game logs"):
            st.dataframe([{"Date": item.get("game_date"), "Actual": item.get("value"), "Result": label(item.get("outcome")),
                           "Minutes": item.get("minutes"), "Attempts": item.get("fga"), "Game ID": item.get("game_id"),
                           "Source": item.get("source"), "Observed at": item.get("available_at")}
                          for item in reversed(logs)], hide_index=True, width="stretch", height=290)
    workload = packet.get("workload") or {}
    if metrics := workload.get("metrics"):
        with st.expander("Recent workload changes"):
            st.caption(workload["comparison"])
            st.dataframe([{"Measurement": row["measurement"], "Recent average": number(row.get("recent_mean")),
                           "Recent appearances": row.get("recent_n"), "Earlier average": number(row.get("reference_mean")),
                           "Earlier appearances": row.get("reference_n"), "Change": number(row.get("difference"))}
                          for row in metrics.values()], hide_index=True, width="stretch")
    transitions = packet.get("transitions") or ()
    if transitions:
        st.markdown("**Results after previous overs and unders**")
        st.dataframe([_summary_row(item, item["label"]) for item in transitions], hide_index=True, width="stretch", height=182)
        with st.expander("Chronological transition logs"):
            options = {item["label"]: item for item in transitions}
            selection = st.selectbox("Sequence", tuple(options), key=f"cp_daily_transition_{key}")
            records = options[selection].get("logs") or []
            if records:
                st.dataframe([{"Earlier game(s)": " · ".join(f'{past["game_date"]} ({past["value"]:g})' for past in item["previous"]),
                               "Following game": item["following"]["game_date"], "Actual": item["following"]["value"],
                               "Result": label(item["following"].get("outcome"))} for item in records],
                             hide_index=True, width="stretch", height=235)
            else:
                st.caption("No complete verified game sequences matched this condition.")


def _odds_panel(row, data):
    odds = row.get("odds") or {}
    prices = [(title, odds.get(field)) for title, field in (("Published", "original"), ("Current", "current"), ("Closing", "closing"))]
    if not row["_published"]:
        prices = [("Current", row.get("market_quote"))]
    elif (last := odds.get("last_verified_pregame")) and last not in [quote for _, quote in prices]:
        prices.append(("Last verified pregame", last))
    manual = next((quote for quote in reversed(odds.get("snapshots") or ()) if _quote_kind(quote) == "Reported"), None)
    if manual and manual not in [quote for _, quote in prices]:
        prices.append(("Manual receipt", manual))
    table = []
    for title, quote in prices:
        american, decimal, implied = _odds_values(quote)
        table.append({"Receipt": title, "Sportsbook": quote.get("sportsbook") if quote else None,
                      "American": f"{american:+g}" if american is not None else "—",
                      "Decimal": number(decimal, decimals=2), "Implied": pct(implied), "Evidence": _quote_kind(quote) or "Unavailable",
                      "Observed": time_label(quote.get("retrieved_at"), data.zone, full=True) if quote and quote.get("retrieved_at") else "—"})
    st.markdown("**Prices and movement**")
    st.dataframe(table, hide_index=True, width="stretch", height=36 * len(table) + 40)
    assessment = row.get("market_assessment") or {}
    current = odds.get("current") or row.get("market_quote") or {}
    original = odds.get("original") or {}
    ev = odds.get("expected_unit_return", current.get("expected_unit_return", assessment.get("expected_unit_return")))
    clv = odds.get("clv")
    if (_quote_kind(original) == _quote_kind(current) == "Verified"
            and all(original.get(key) == current.get(key) for key in ("provider", "sportsbook"))):
        _, start, _ = _odds_values(original)
        _, latest, _ = _odds_values(current)
        if start is not None and latest is not None and abs(latest - start) > .00001:
            st.caption(f"Price movement {latest - start:+.2f} in decimal odds from publication to the current receipt.")
    if _numeric(ev):
        st.caption(f"Estimated expected value {ev:+.1%} per paper unit at the applicable verified price.")
    if _numeric(clv):
        st.caption(f"Closing line value {clv:+.2%} from published decimal odds divided by closing decimal odds, minus one.")
    if (_quote_kind(odds.get("current")) != "Verified" and row["_published"] and row.get("lock_at")
            and timestamp(row["lock_at"]) > data.now):
        _manual_price(row, data)


def _manual_price(row, data):
    from src.phase65.archive import DailyArchive

    with st.expander("Report a manual price"):
        with st.form(f'cp_daily_manual_{row["id"]}'):
            st.caption("A manual receipt is labeled reported and saved separately from the published price.")
            book = st.text_input("Sportsbook", max_chars=80)
            fmt = st.selectbox("Odds format", ("American", "Decimal"))
            value = st.text_input("Price", placeholder="+150" if fmt == "American" else "2.50")
            if st.form_submit_button("Save reported price"):
                try:
                    price = float(value)
                    named = {"american_odds" if fmt == "American" else "decimal_odds": price}
                    DailyArchive(data.root, data.service.environment).save_manual_odds(row["id"], sportsbook=book, **named)
                except (OSError, ValueError, ArithmeticError) as error:
                    st.error(str(error))
                else:
                    st.rerun()


def _bullets(title, values):
    lines = [str(value) for value in values or () if isinstance(value, (str, int, float))]
    if lines:
        st.html(f'<div class="cp-daily-evidence"><strong>{escape(title)}</strong><ul>' +
                "".join(f'<li>{escape(value)}</li>' for value in lines) + '</ul></div>')


def _leg_evidence(condition, leg):
    context = condition.get("context") or {}
    workload = context.get("workload_evidence") or {}
    observations = []
    expected = condition.get("expected") or {}
    minutes = expected.get("minutes") or {}
    if _numeric(minutes.get("mean")):
        estimate = f'Expected playing time {minutes["mean"]:g} minutes'
        if _numeric(minutes.get("p10")) and _numeric(minutes.get("p90")):
            estimate += f' with an interval of {minutes["p10"]:g} to {minutes["p90"]:g} minutes'
        observations.append(estimate)
    for field, name in (("projected_minutes", "Projected minutes"), ("recent_minutes_mean_10", "Recent minutes average"),
                        ("opponent_points_allowed_10", "Opponent points allowed over its recent sample"), ("days_rest", "Rest days")):
        value = context.get(field)
        if _numeric(value):
            observations.append(f"{name} {value:g}")
    for value, name in ((context.get("injury_status") or context.get("availability") or leg.get("availability"), "Availability"),
                        (context.get("lineup_status") or leg.get("lineup_status"), "Lineup")):
        observations.append(f'{name} {label(value, "Unreported")}')
    if _numeric(workload.get("minutes_cap")):
        observations.append(f'Reported minutes cap {workload["minutes_cap"]:g}')
    _bullets("Pregame matchup and availability", observations)
    matchup = condition.get("defense") or {}
    defense = matchup.get("team") or {}
    if metrics := defense.get("metrics"):
        relevant = (("points_per100", "Points allowed per 100 estimated possessions"), ("effective_field_goal_pct", "Effective field goal percentage"),
                    ("rebounds_per100", "Rebounds allowed per 100 estimated possessions"),
                    ("assists_per100", "Assists allowed per 100 estimated possessions"), ("three_makes_per100", "Made threes allowed per 100 estimated possessions"),
                    ("free_throw_attempts_per100", "Free throw attempts allowed per 100 estimated possessions"))
        stats = [{"Opponent defense": name, "Observed": number(metrics[field].get("observed"), decimals=2),
                  "Adjusted": number(metrics[field].get("adjusted"), decimals=2), "Sample games": metrics[field].get("games")}
                 for field, name in relevant if field in metrics]
        if stats:
            st.dataframe(stats, hide_index=True, width="stretch", height=min(240, 36 * len(stats) + 40))
    role = matchup.get("role") or {}
    role_metric = ((role.get("by_role") or {}).get("metrics") or {}).get(leg.get("stat")) or {}
    if _numeric(adjusted := role_metric.get("opponent_adjusted_delta_per36")):
        st.caption(f'{label(role.get("role"))} role matchup · {adjusted:+.2f} adjusted difference per 36 minutes over '
                   f'{role_metric["adjusted_games"]} verified opponent games.')
    _bullets("Supporting evidence", condition.get("supports") or condition.get("supporting"))
    _bullets("Risks and uncertainty", condition.get("risks") or condition.get("cautions") or context.get("warnings"))


def _breakdown(row, data):
    research = row.get("research") or {}
    header = [("Model probability", pct(row.get("probability"))), ("Analyst", row.get("analyst") or "Statistical engine"),
              ("Evidence cutoff", time_label(row.get("cutoff_at"), data.zone, full=True))]
    if row["_published"]:
        header.append(("Published", time_label(row.get("published_at"), data.zone, full=True)))
    metric_tiles(header)
    if model := row.get("model_version"):
        st.text(f"Model version {model}")
    if validation := row.get("validation_status"):
        st.caption(f"Validation status {label(validation)}")
    interval = research.get("probability_interval") or row.get("mc_interval")
    if isinstance(interval, (tuple, list)) and len(interval) == 2 and all(map(_numeric, interval)):
        st.caption(f"Probability interval {interval[0]:.1%} to {interval[1]:.1%}")
    if summary := research.get("method") or research.get("summary"):
        if isinstance(summary, str):
            st.text(summary)
    _bullets("Evidence limits", research.get("limitations"))
    _odds_panel(row, data)
    conditions = research.get("conditions") or []
    for index, (leg, result) in enumerate(_leg_rows(row)):
        st.markdown(f"**{escape(_condition(leg))} · {escape(_period(leg))}**")
        if leg.get("operator") in {">=", "<="} and _numeric(leg.get("threshold")):
            st.caption(f'Saved condition {DIRECTIONS[leg["operator"]].lower()} {leg["threshold"]:g}')
        if value := result.get("reason"):
            st.text(value)
        condition = conditions[index] if index < len(conditions) else {}
        _leg_evidence(condition, leg)
        evidence = condition.get("trends") or condition.get("evidence") or condition.get("historical")
        _trends(evidence if isinstance(evidence, dict) else None, leg, f'{row.get("id")}_{index}')
    if settlement := row.get("settlement"):
        review = settlement.get("review") or row.get("postgame_review")
        if isinstance(review, dict):
            st.markdown("**Postgame review**")
            if comparisons := review.get("measurements"):
                st.dataframe([{"Metric": label(item.get("metric")), "Expected": item.get("expected"),
                               "Actual": item.get("actual"), "Difference": item.get("actual_minus_expected"),
                               "Status": label(item.get("status"))} for item in comparisons], hide_index=True, width="stretch")
            for comparison in review.get("conditions", ()):
                leg = next((leg for leg, _ in _leg_rows(row) if leg.get("leg_id") == comparison.get("leg_id")), None)
                for key, group in (("recent_history", "recent games"), ("matchup_history", "recorded matchup sample")):
                    receipt = comparison.get(key)
                    if receipt and leg:
                        finding = "matched" if receipt["matches_recorded_majority"] else "differed from"
                        st.text(f'{_condition(leg)} {finding} the majority in {group} '
                                f'({receipt["hits"]}/{receipt["n"]} previous games met this condition).')
            if comment := review.get("evidence_limit"):
                st.caption(comment)
        elif isinstance(review, str):
            st.text(review)
    report = research.get("report") or {}
    if isinstance(report, dict) and (text := report.get("text") or report.get("markdown")) and isinstance(text, str):
        with st.expander("Original AI research report"):
            st.text(text)


def _calendar(day, calendar_rows):
    dates = calendar_rows if isinstance(calendar_rows, dict) else {str(row.get("date", row.get("day"))): row for row in calendar_rows}
    first = date(day.year, day.month, 1)
    previous = first - timedelta(days=1)
    following = date(first.year + (first.month == 12), 1 if first.month == 12 else first.month + 1, 1)
    left = link_to("Previous month", VIEW, tab="performance", day=previous)
    right = link_to("Next month", VIEW, tab="performance", day=following)
    st.html(f'<div class="cp-daily-calendar-nav">{left}<strong>{day:%B %Y}</strong>{right}</div>')
    cells = [f'<span class="cp-meta" title="{name}">{name[:3]}</span>' for name in day_name]
    for week in Calendar().monthdatescalendar(day.year, day.month):
        for current in week:
            if current.month != day.month:
                cells.append('<span class="cp-daily-outside" aria-hidden="true"></span>')
                continue
            report = dates.get(str(current)) or {}
            wins, losses = report.get("won", report.get("wins", 0)), report.get("lost", report.get("losses", 0))
            games = report.get("forecasts", report.get("total", report.get("pending", 0)))
            outcome = f"{wins}–{losses}" if wins or losses else f"{games} saved" if games else "—"
            href = "?" + urlencode({"view": VIEW, "tab": "history", "day": current})
            cells.append(f'<a href="{escape(href)}" class="cp-daily-day" target="_self" aria-label="{current}, {escape(outcome)}">'
                         f'<time datetime="{current}">{current.day}</time><span>{escape(outcome)}</span></a>')
    st.html('<div class="cp-daily-calendar" aria-label="Research results by date">' + "".join(cells) + '</div>')


def _stat_rows(group, category):
    if isinstance(group, dict):
        group = [values | {"name": name} for name, values in group.items()]
    names = PERIODS if category == "by_period" else STAT_NAMES | MARKET_LABELS if category == "by_market" else {}
    return [{"Group": " / ".join(names.get(value, value) for value in str(row.get("name", row.get("label"))).split(" / ")),
             "Won": row.get("won", row.get("wins", 0)),
             "Lost": row.get("lost", row.get("losses", 0)), "Hit rate": pct(row.get("hit_rate", row.get("rate"))),
             "Brier": number(row.get("brier"), decimals=4), "Paper units": number(row.get("units", row.get("flat_units")), decimals=2),
             "Paper ROI": pct(row.get("roi"))} for row in group]


def _performance(archive, data, day):
    section("Daily research performance", "Results and flat-stake returns from paper research.")
    month_start = date(day.year, day.month, 1)
    month_end = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    window = st.date_input("Performance dates", value=(month_start, min(month_end, max(day, data.date))),
                           format="YYYY-MM-DD", key=f"cp_daily_performance_dates_{day}")
    if len(window) != 2:
        st.caption("Choose a start and end date.")
        return
    report = archive.performance(start=window[0], end=window[1], now=data.now)
    values = report.get("overall") or {}
    kinds = report.get("by_kind") or {}
    if isinstance(kinds, list):
        kinds = {item.get("name", item.get("label")): item for item in kinds}
    singles, parlays = kinds.get("individual", kinds.get("single", {})), kinds.get("parlay", {})
    wins, losses = values.get("won", values.get("wins", 0)), values.get("lost", values.get("losses", 0))
    metric_tiles([("Wins", wins), ("Losses", losses), ("Individual hit rate", pct(singles.get("hit_rate", singles.get("rate")))),
                  ("Parlay hit rate", pct(parlays.get("hit_rate", parlays.get("rate")))),
                  ("Brier score", number(values.get("brier"), decimals=4)), ("Paper ROI", pct(values.get("roi")))])
    units = values.get("units", values.get("flat_units"))
    clv = values.get("mean_clv", values.get("clv"))
    metric_tiles([("Flat-stake paper units", number(units, decimals=2)), ("Mean closing line value", pct(clv))])
    section("Results calendar")
    _calendar(day, report.get("calendar") or {})
    if not wins and not losses:
        empty("No scored forecasts in this range", "Verified results appear here after publication and settlement.")
    for field, title in (("by_period", "By period"), ("by_market", "By market"), ("by_analyst", "By analyst"), ("by_odds", "By odds range")):
        if group := report.get(field):
            with st.expander(title):
                st.dataframe(_stat_rows(group, field), hide_index=True, width="stretch")
    if reliability := report.get("calibration") or values.get("calibration"):
        if isinstance(reliability, dict):
            section("Probability calibration")
            _calibration(reliability)


def _run_research(data, day, games):
    from src.phase65.slate import start_research

    active = AnalysisStore(data.root, data.service.environment).active()
    upcoming = any(game.get("status") == "scheduled" and game.get("tipoff_at") and timestamp(game["tipoff_at"]) > data.now for game in games)
    if st.button("Run Daily Research", type="primary", key="cp_daily_run_research", disabled=bool(active) or not upcoming):
        try:
            start_research(data.service, day, service_config=os.environ.get("COURTPREDICT_CONFIG", "phase1.toml"),
                           research_config=os.environ.get("COURTPREDICT_RESEARCH_CONFIG", "phase5.toml"), now=data.now)
        except AnalysisBusy:
            st.rerun()
        except (OSError, ValueError, RuntimeError) as error:
            st.error(str(error))
        else:
            st.rerun()
    if active:
        st.caption("An AI research run is active.")
        st.html(link_to("View analyst progress", "ai-research"))
    else:
        st.caption("AI runs on request for games that have yet to start.")


def _schedule(games, data):
    if not games:
        return
    cards = []
    for row in games:
        away, home = row.get("away_team"), row.get("home_team")
        if not away or not home:
            continue
        stamp = time_label(row.get("tipoff_at"), data.zone)
        cards.append(f'<article><div class="cp-team">{team_logo(data.settings, away)}<span>{escape(str(away))}</span>'
                     f'<span class="cp-meta">at</span>{team_logo(data.settings, home)}<span>{escape(str(home))}</span></div>'
                     f'<p class="cp-meta">{escape(stamp)} · {escape(label(row.get("status")))}</p></article>')
    if cards:
        section("Scheduled games")
        st.html('<div class="cp-daily-schedule">' + ''.join(cards) + '</div>')


def render_daily_predictions(data):
    from src.phase65.archive import DailyArchive
    from src.phase65.slate import scan

    st.html(f'<style>{Path(__file__).with_name("daily_predictions.css").read_text(encoding="utf-8")}</style>')
    st.title("Daily Predictions")
    tab = st.query_params.get("tab", "forecasts")
    if tab not in TABS:
        tab = "forecasts"
    day = _date(st.query_params.get("day"), data.date)
    st.html('<nav class="cp-daily-nav" aria-label="Daily Predictions">' + ''.join(
        link_to(title, VIEW, action=tab == name, tab=name, day=day) for name, title in TABS.items()) + '</nav>')
    archive = DailyArchive(data.root, data.service.environment)
    if tab == "performance":
        _performance(archive, data, day)
        return
    selected = st.date_input("Slate date", value=day, key=f"cp_daily_{tab}_{day}", format="YYYY-MM-DD")
    if selected != day:
        st.query_params.from_dict({"view": VIEW, "tab": tab, "day": str(selected)})
        st.rerun()
    history = archive.history(start=day, end=day, now=data.now)
    if tab == "history":
        rows = _forecasts((), history)
        section("Published forecasts", "Saved conditions and verified results for the selected game date.")
        if rows:
            with st.expander("Filters"):
                picked = _scope(rows, history=True)
            if picked:
                _show_cards(picked, data, {}, day, tab)
            else:
                empty("No matches", "Change the result, market, or forecast filters.")
        else:
            empty("No published forecasts", "Select a different date to review earlier forecasts.")
        return

    slate = scan(data.service, day, now=data.now, view=data.view)
    games = slate.get("games") or []
    rows = _forecasts(slate.get("candidates") or (), history)
    metric_tiles([("Games on slate", len(games)), ("Eligible players scanned", (slate.get("coverage") or {}).get("eligible_players", 0)),
                  ("Published forecasts", len(history)), ("Pregame previews", len(rows) - len(history))])
    _run_research(data, day, games)
    section("Featured forecasts")
    if rows:
        with st.expander("Filters"):
            picked = _scope(rows)
        if picked:
            _show_cards(picked, data, {str(game["game_id"]): game for game in games}, day, tab)
        else:
            empty("No forecasts match these filters", "Try another period, market, or price range.")
    else:
        empty("No qualified forecasts yet", "Forecasts appear here when the local research has enough pregame evidence.")
        _schedule(games, data)
