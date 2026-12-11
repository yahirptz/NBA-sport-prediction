"""Read-only views over saved player analyses and the prospective paper ledger."""
from collections import Counter
import pandas as pd
import streamlit as st

from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, latest, timestamp, utc_now
from src.phase2.__main__ import service_status
from src.phase2.config import ServiceSettings
from src.phase2.dashboard import _usage as _service_usage
from src.phase2.evaluation import REPORT_FILE
from src.phase3.config import LearningSettings
from src.phase3.dashboard import LABELS, LINES, _learning as _service_learning, _read
from src.phase3.deployment import ModelStore
from src.phase3.distribution import CORRELATION_STATS, SUPPORTED_TARGETS, history_from_view
from src.phase3.jobs import phase3_root
from src.phase4.analysis import MARKET_WINDOWS, PropEngine, describe_price, replay_player
from src.phase4.config import PropSettings
from src.phase4.joint import SIMULATION_COUNTS, PropLeg
from src.phase4.paper import _breakdown, _summary

SECTIONS = (
    "Today's Player Analysis", "Combination Analyzer", "Paper-Testing Suggestions", "Player Profile",
    "Probability Distributions", "Correlations", "Paper-Testing Performance", "Learning Activity", "API Usage",
)
_PAPER_METRICS = {
    "total_selections": "Selections", "evaluated_selections": "Evaluated", "pending_selections": "Pending",
    "scored_selections": "Scored", "observed_joint_success_rate": "Observed hit rate",
    "average_predicted_probability": "Mean prediction", "joint_brier_score": "Brier score",
    "joint_log_loss": "Log loss", "priced_evaluations": "Priced outcomes",
    "theoretical_return_per_unit": "Theoretical return per unit",
}


def _label(value):
    return str(value).replace("_", " ").capitalize() if value else "Unavailable"


def _pct(value):
    return f"{value:.1%}" if value is not None else "Unavailable"


def _time(value, zone, *, full=True):
    if not value:
        return "Unavailable"
    pattern = "%b %d, %Y · %I:%M %p %Z" if full else "%I:%M %p %Z"
    return timestamp(value).tz_convert(zone).strftime(pattern)


def _day(value, zone):
    return timestamp(value).tz_convert(zone).date()


def _table(data, *, percentages=()):
    if len(data):
        config = {field: st.column_config.NumberColumn(format="percent") for field in percentages}
        st.dataframe(pd.DataFrame(data), hide_index=True, column_config=config, width="stretch")


def _options(widget, label, values, key, *, format_func=str):
    options = list(dict.fromkeys(value for value in values if value is not None))
    return widget.selectbox(label, [None, *options], key=key,
                            format_func=lambda value: "All" if value is None else format_func(value))


def _event(legs):
    conditions = (PropLeg.parse(leg) for leg in legs)
    return " + ".join(f"{LABELS[leg.stat]} {leg.operator} {leg.line:g}" for leg in conditions)


def _matchup(game):
    if game.get("away_team") and game.get("home_team"):
        return f"{game['away_team']} at {game['home_team']}"
    return str(game.get("game_id") or "Game")


def _record_caption(record, zone):
    st.caption(f"{_matchup(record['game'])} · {_time(record['game']['tipoff_at'], zone)} · "
               f"{_label(record['stage'])} snapshot · Cutoff {_time(record['cutoff_at'], zone)}")


def _reference_mean(player, stat):
    donors = player.get("donors")
    if not donors:
        return None
    index = donors["columns"].index(stat)
    return sum(row[index] * weight for row, weight in zip(donors["data"], donors["weights"], strict=True))


def _today(engine, root, now, zone):
    central_day = now.tz_convert(zone).date()
    records = {row["game_id"]: row for row in reversed(engine.analyses.listing())
               if _day(row["tipoff_at"], zone) == central_day}
    schedule = latest(ParquetStore(root).view().read("games"), ["game_id"])
    games = {str(game["game_id"]): game for game in rows(schedule) if game.get("tipoff_at")
             and _day(game["tipoff_at"], zone) == central_day}
    for game_id, record in records.items():
        if game_id not in games:
            saved = engine.analyses.get(record["snapshot_id"])
            if saved:
                games[game_id] = saved["game"]
    if not games:
        st.info(f"No games for {central_day:%B %d} appear in the verified local schedule.")
        return
    ordered = sorted(games, key=lambda key: games[key]["tipoff_at"])
    _table([{"Game": _matchup(games[key]), "Tipoff": _time(games[key]["tipoff_at"], zone, full=False),
             "Schedule": _label(games[key].get("status")),
             "Player analysis": _label(records[key]["stage"]) if key in records else "Awaiting saved analysis"}
            for key in ordered])
    game_id = st.selectbox("Today's game", ordered, key="p4_today_game",
                           format_func=lambda key: _matchup(games[key]))
    if game_id not in records:
        st.info("The autonomous service has yet to save a pregame analysis for this game.")
        return
    record = engine.analyses.get(records[game_id]["snapshot_id"])
    if not record:
        return
    _record_caption(record, zone)
    players = record["players"]
    counts = Counter(player["state"] for player in players)
    st.caption(f"{counts['analyzed']} analyzed · {counts['excluded']} excluded · "
               f"{counts['insufficient_support']} with insufficient history")
    _freshness(record, zone)
    if not players:
        st.info("The saved game has no verified eligible roster entries.")
        return
    team, availability, model = st.columns(3)
    team = _options(team, "Team", (row.get("team") for row in players), "p4_today_team")
    availability = _options(availability, "Availability", (row.get("availability") for row in players),
                            "p4_today_availability", format_func=_label)
    model = _options(model, "Model version", (row.get("model_version") for row in players), "p4_today_model")
    person, stat = st.columns(2)
    player = _options(person, "Player", (row.get("player_name") for row in players), "p4_today_player")
    stat = stat.selectbox("Statistic", SUPPORTED_TARGETS, index=SUPPORTED_TARGETS.index("pts"),
                          format_func=LABELS.get, key="p4_today_stat")
    items = []
    for entry in players:
        if any(choice is not None and entry.get(key) != choice for choice, key in (
            (team, "team"), (availability, "availability"), (model, "model_version"), (player, "player_name"),
        )):
            continue
        span = entry.get("projections", {}).get(stat, {})
        minutes = entry.get("minutes_source", {})
        version = entry.get("model_version")
        role = "Champion" if version == record.get("champion") else "Shadow"
        items.append({"Player": entry.get("player_name"), "Team": entry.get("team"),
                      "Availability": _label(entry.get("availability")), "Status": _label(entry["state"]),
                      "Joint validation": role if version else "Unavailable",
                      f"Expected {LABELS[stat].lower()}": span.get("mean"),
                      "Phase 3 reference": _reference_mean(entry, stat), "Interval low": span.get("lower"),
                      "Interval high": span.get("upper"), "Minutes estimate": minutes.get("expected"),
                      "Minutes interval low": minutes.get("lower"), "Minutes interval high": minutes.get("upper"),
                      "Minutes model": minutes.get("version") or _label(minutes.get("source")),
                      "Version": version,
                      "Data through": entry.get("latest_appearance_date"),
                      "Data warnings": ", ".join(map(_label, entry.get("data_warnings") or ())),
                      "Reason": _label(entry["reason"]) if entry.get("reason") else None})
    _table(items)
    if not items:
        st.info("No players match these filters.")
    if counts["analyzed"]:
        st.caption("The expected statistic and its interval use the Phase 4 joint model. All projections are conditional "
                   "on the player appearing. Model and roster status are from the saved cutoff.")
    if player is not None:
        selected = next((row for row in players if row.get("player_name") == player and
                         (team is None or row.get("team") == team)), None)
        if selected and selected["state"] == "analyzed":
            _player_details(selected, zone)


def _player_details(player, zone):
    with st.expander("Automatically evaluated statistical combinations"):
        combinations = player.get("combinations", [])
        if not combinations:
            st.info("No qualifying statistical combination met the saved analysis criteria.")
        _table([{"Conditions": _event(result["legs"]), "Joint probability": result["probability"],
                 "Prior games": result["own_games"], "Support": " · ".join(result.get("drivers", [])),
                 "Paper selection issues": ", ".join(map(_label, result.get("paper_reasons", [])))}
                for result in combinations], percentages=("Joint probability",))
    quotes = [quote for quote in player.get("markets", []) if len(quote["legs"]) == 1]
    if quotes:
        with st.expander("Recorded individual prop markets"):
            _table([{"Prop": _event(quote["legs"]), "Sportsbook": quote["sportsbook"], "Source": quote["provider"],
                     "Verified offer": quote["verified_actual"], "Quote provenance": _label(quote["source_kind"]),
                     "Recorded decimal odds": quote["decimal_odds"], "Price state": _label(quote.get("freshness")),
                     "Retrieved": _time(quote["retrieved_at"], zone), "Two-sided no-vig probability": quote.get(
                         "no_vig_probability")}
                    for quote in quotes], percentages=("Two-sided no-vig probability",))


def _freshness(record, zone):
    evidence = record.get("freshness") or {}
    teams = evidence.get("teams") or {}
    if not evidence:
        return
    with st.expander("Pregame data sources"):
        stale_schedule = ("Stale" if evidence.get("schedule_is_stale") else "Within configured age"
                          if evidence.get("schedule_at") else "Schedule timestamp unavailable")
        st.write(f"Schedule · {_time(evidence.get('schedule_at'), zone)} · {stale_schedule}")
        _table([{"Team ID": team_id, "Roster": _time(team.get("roster_at"), zone),
                 "Injury report": _time(team.get("injury_report_at"), zone),
                 "Lineup": _time(team.get("lineup_at"), zone),
                 "Stale sources": ", ".join(name for name, flag in (
                     ("roster", team.get("roster_is_stale")), ("injuries", team.get("injury_report_is_stale")),
                     ("lineup", team.get("lineup_is_stale")),
                 ) if flag)}
                for team_id, team in teams.items()])


def _saved_player(engine, zone, key):
    choices = {}
    for listing in engine.analyses.listing(limit=250):
        choices.setdefault(listing["game_id"], listing)
    if not choices:
        st.info("No saved pregame analyses are available. The service creates them at the scheduled forecast windows.")
        return None, None
    game_id = st.selectbox("Saved game", list(choices), key=f"{key}_game",
                           format_func=lambda key: f"{_time(choices[key]['tipoff_at'], zone)} · {key}")
    record = engine.analyses.get(choices[game_id]["snapshot_id"])
    if not record:
        return None, None
    _record_caption(record, zone)
    eligible = {row["player_id"]: row for row in record["players"] if row["state"] == "analyzed"}
    if not eligible:
        st.info("The saved game has no players with sufficient eligible box-score history.")
        return record, None
    player_id = st.selectbox("Player", sorted(eligible, key=lambda pid: eligible[pid].get("player_name") or ""),
                             key=f"{key}_player_{game_id}",
                             format_func=lambda pid: eligible[pid].get("player_name") or str(pid))
    return record, eligible[player_id]


def _historical_context(player):
    context = player.get("context") or {}
    st.caption(f"{_label(player.get('availability'))} · {_label(player.get('state'))} · "
               f"{player.get('model_version', 'Model unavailable')}")
    if warnings := player.get("data_warnings"):
        st.warning(", ".join(map(_label, warnings)))
    if context:
        with st.expander("Saved role and availability context"):
            _table([{"Input": _label(key), "Value": str(value)} for key, value in context.items() if value is not None])


def _legs(key, sizes=(2, 3, 4), *, statistics=SUPPORTED_TARGETS):
    count = st.selectbox("Number of legs", sizes, key=f"{key}_count")
    conditions = []
    for index in range(count):
        left, middle, right = st.columns([2, 1, 1])
        default = ("pts", "reb", "ast", "fg3m")[index]
        stat = left.selectbox(f"Statistic for leg {index + 1}", statistics,
                              index=statistics.index(default), format_func=LABELS.get, key=f"{key}_{index}_stat")
        operator = middle.selectbox(f"Direction for leg {index + 1}", (">", "<", ">=", "<="),
                                    key=f"{key}_{index}_op")
        line = right.number_input(f"Threshold for leg {index + 1}", min_value=0., value=LINES.get(stat, 1.5),
                                  step=.5, key=f"{key}_{index}_{stat}_line")
        conditions.append(PropLeg(stat, operator, line))
    return conditions


def _bounds(interval):
    return f"{interval[0]:.1%} to {interval[1]:.1%}"


def _result(result):
    st.caption(f"{_label(result['status'])} model · {result['model_version']} · "
               f"{result['simulations']:,} shared outcomes · {result['own_games']} prior appearances · "
               f"{result['effective_n']:.1f} effective donors")
    for column, key, title in zip(st.columns(4), ("probability", "phase3_joint", "historical_joint", "independence"),
                                  ("Joint probability", "Phase 3 reference", "Historical joint hit rate",
                                   "Independence baseline"), strict=True):
        column.metric(title, _pct(result[key]))
    _table([{"Leg": _event([leg]), "Model probability": leg["probability"], "Push probability": leg["push_probability"]}
            for leg in result["leg_details"]], percentages=("Model probability", "Push probability"))
    st.write(f"95% Monte Carlo interval · {_bounds(result['mc_interval'])}")
    st.write(f"Donor-support interval · {_bounds(result['donor_interval'])}")
    st.caption("The Monte Carlo interval measures simulation noise. The donor interval summarizes weighted sample "
               "support and has no prospective calibration. All statistics are conditional on participation.")
    if result["push_probability"] > 0:
        st.caption(f"Unbeaten combinations with at least one potential push · {_pct(result['push_probability'])}. "
                   "Payouts depend on the applicable settlement rules.")
    if result["overlapping_statistics"]:
        st.caption("Some legs share box-score components. Each simulated outcome uses the same component values.")


def _price(result, engine, record, player, zone, now):
    priced = describe_price(result, player.get("markets", []), engine.markets, record["cutoff_at"],
                            engine.settings.max_quote_age)
    quote = priced.get("quote")
    left, middle, right = st.columns(3)
    fair = priced["fair_decimal_odds"]
    left.metric("Model-implied fair odds", f"{fair:.2f}" if fair is not None else "Unavailable")
    offered = quote.get("decimal_odds") if quote and quote.get("verified_actual") else None
    middle.metric("Recorded combined market odds", f"{offered:.2f}" if offered is not None else "Unavailable")
    available_ev = priced.get("theoretical_ev") if (not priced.get("price_issue") and
                   priced.get("market_state") in {"current", "recently_cached"}) else None
    right.metric("Theoretical expected value at cutoff", _pct(available_ev))
    if offered is not None:
        active = now < timestamp(record["game"]["tipoff_at"]) and not engine.markets.quote_issue(
            quote, now, engine.settings.max_quote_age)
        st.caption(f"{quote['sportsbook']} · {quote['provider']} · Retrieved {_time(quote['retrieved_at'], zone)} · "
                   f"{'Recent at render time' if active else 'Recorded price only'}")
    if reason := priced.get("price_issue"):
        st.caption(f"Market comparison status · {_label(reason)}.")
    if result["settlement"]["reduced"] and priced.get("theoretical_ev") is None:
        st.caption("The fair-odds figure treats partial pushes as losses and entirely pushed combinations as refunds."
                   " An actual reduced payout needs a verified settlement price.")


def _analyzer(engine, zone, now):
    record, player = _saved_player(engine, zone, "p4_combination")
    if player is None:
        return
    _historical_context(player)
    analysis = replay_player(record, player["player_id"])
    legs = _legs("p4_combination", tuple(engine.settings.selection.leg_counts), statistics=analysis.forecast.available_targets)
    try:
        result = analysis.evaluate(legs)
    except ValueError as error:
        st.warning(str(error))
        return
    if result["model_version"] == record.get("champion"):
        result["status"] = "champion"
    _result(result)
    _price(result, engine, record, player, zone, now)
    selected = tuple(dict.fromkeys(leg.stat for leg in legs))
    if len(selected) > 1:
        with st.expander("Correlations among selected statistics"):
            st.dataframe(analysis.correlations(selected).rename(index=LABELS, columns=LABELS).round(3),
                         width="stretch")


def _date_value(row, zone):
    value = row.get("tipoff_at") or row.get("cutoff_at")
    return _day(value, zone) if value else None


def _paper_picks(engine, zone):
    mode = st.radio("Selection type", ("paper", "shadow"), format_func=lambda value: (
        "Validated paper selections" if value == "paper" else "Shadow experiments"), horizontal=True, key="p4_picks_mode")
    items = engine.paper.records(mode=mode)
    if not items:
        st.info("No qualifying statistical combination has been saved for this mode.")
        last = next((event for event in reversed(engine.paper.audit()) if event["kind"] == "final"), None)
        if last:
            details = last["details"]
            st.caption(f"Latest recorded decision · {_label(details.get('reason'))}.")
        elif mode == "paper" and not engine.registry.active():
            st.caption("The joint model has no validated champion for ordinary paper selection.")
        return
    left, middle, right = st.columns(3)
    game = _options(left, "Game", (row["game_id"] for row in items), "p4_pick_game")
    player = _options(middle, "Player", (row.get("player_name") for row in items), "p4_pick_player")
    model = _options(right, "Model version", (item["model_version"] for item in items), "p4_pick_version")
    left, middle, right = st.columns(3)
    size = _options(left, "Number of legs", (len(row["legs"]) for row in items), "p4_pick_size")
    stat = _options(middle, "Statistic", (leg["stat"] for row in items for leg in row["legs"]),
                    "p4_pick_stat", format_func=LABELS.get)
    state = _options(right, "Validation status", (row.get("validation_status") for row in items), "p4_pick_status",
                     format_func=_label)
    low, high = st.slider("Joint probability range (%)", 0, 100, (0, 100), key="p4_pick_probability")
    shown = []
    for row in reversed(items):
        if any(choice is not None and row.get(key) != choice for choice, key in (
            (game, "game_id"), (player, "player_name"), (model, "model_version"), (state, "validation_status"),
        )):
            continue
        if (size is not None and size != len(row["legs"])) or (
            stat is not None and not any(leg["stat"] == stat for leg in row["legs"])
        ) or not low / 100 <= row["probability"] <= high / 100:
            continue
        quote = row.get("quote") or {}
        shown.append({"Player": row.get("player_name"), "Opponent": row.get("opponent"), "Game ID": row["game_id"],
                      "Tipoff": _time(row.get("tipoff_at"), zone), "Conditions": _event(row["legs"]),
                      "Joint probability": row["probability"], "Prior appearances": row.get("own_games"),
                      "Version": row["model_version"], "Validation": _label(row.get("validation_status")),
                      "Data cutoff": _time(row.get("cutoff_at"), zone),
                      "Recorded odds": quote.get("decimal_odds") if quote.get("verified_actual") else None,
                      "Paper status": _label(row.get("settlement_status"))})
    _table(shown, percentages=("Joint probability",))
    if not shown:
        st.info("No saved combinations match these filters.")


@st.cache_data(max_entries=3, show_spinner=False)
def _history(root, commits, cutoff):
    history = history_from_view(ParquetStore(root).view(), cutoff)
    columns = {"player_id", "player_name", "game_date", "played", "opponent", "home", "started",
               "usage_pct", *SUPPORTED_TARGETS}
    return history.loc[:, [name for name in history if name in columns]]


def _profile(root, zone, now):
    view = ParquetStore(root).view()
    known = _history(root, tuple(commit.name for commit in view.commits), now.floor("h").isoformat())
    if known.empty or not {"player_id", "player_name", "game_date"} <= set(known):
        st.info("Verified player-game results are unavailable.")
        return
    available = known.loc[known.played.eq(True)] if "played" in known else known
    names = (available[["player_id", "player_name"]].dropna().drop_duplicates("player_id", keep="last")
             .sort_values(["player_name", "player_id"]).set_index("player_id").player_name.to_dict())
    if not names:
        st.info("Verified player identities are unavailable.")
        return
    player_id = st.selectbox("Player", names, format_func=names.get, key="p4_profile_player")
    periods = {"Last 10 appearances": 10, "Last 25 appearances": 25, "Last 50 appearances": 50, "All appearances": None}
    period = st.selectbox("Time window", periods, key="p4_profile_window")
    played = available.loc[available.player_id.eq(player_id)].sort_values("game_date")
    if periods[period]:
        played = played.tail(periods[period])
    played = played.copy()
    played["Date"] = pd.to_datetime(played.game_date.astype("string").str[:10], errors="coerce")
    st.caption(f"{len(played):,} verified historical appearances · Dates from completed games")
    available_stats = [key for key in (*SUPPORTED_TARGETS, "usage_pct") if key in played and played[key].notna().any()]
    main = [key for key in ("pts", "reb", "ast", "minutes") if key in available_stats]
    if available_stats:
        stats = st.multiselect("Trend statistics", available_stats, default=main, format_func=LABELS.get,
                               key="p4_profile_stats")
        if stats:
            st.line_chart(played.rename(columns=LABELS), x="Date", y=[LABELS[key] for key in stats])
    base = ["Date", "opponent", "home", "started", "pts", "reb", "ast", "minutes", "fg3m", "fga", "usage_pct"]
    _table(played.reindex(columns=base).sort_values("Date", ascending=False).rename(
        columns=LABELS | {"opponent": "Opponent", "home": "Home", "started": "Started"}))
    for group, title in (("home", "Home and away performance"), ("opponent", "Opponent splits")):
        if group in played and main:
            with st.expander(title):
                means = played.groupby(group, dropna=False)[main].agg("mean").round(2)
                means["Appearances"] = played.groupby(group, dropna=False).size()
                _table(means.reset_index().rename(columns=LABELS | {group: _label(group)}))
    if {"pts", "reb", "ast"} <= set(played):
        st.write(f"Historical 20+ points · {_pct(played.pts.ge(20).mean())}  |  "
                 f"5+ rebounds · {_pct(played.reb.ge(5).mean())}  |  "
                 f"20+ points, 5+ rebounds and 3+ assists · {_pct((played.pts.ge(20) & played.reb.ge(5) & played.ast.ge(3)).mean())}")
    st.caption("Game logs contain observed results. Availability for a specific future game appears on Today's Player Analysis.")


def _distribution(engine, zone):
    record, player = _saved_player(engine, zone, "p4_distribution")
    if player is None:
        return
    _historical_context(player)
    stat_col, count_col = st.columns(2)
    statistics = tuple(stat for stat in SUPPORTED_TARGETS if stat in player["donors"]["columns"])
    stat = stat_col.selectbox("Statistic", statistics, format_func=LABELS.get, key="p4_distribution_stat",
                              index=statistics.index("pts"))
    count = count_col.selectbox("Simulation sample count", SIMULATION_COUNTS,
                                index=SIMULATION_COUNTS.index(record["simulations"]), key="p4_distribution_count")
    analysis = replay_player(record, player["player_id"], simulations=count)
    own = analysis.phase3.draws.iloc[:analysis.phase3.own_games]
    normalizer = (lambda values: values.round()) if stat == "minutes" else (lambda values: values)
    chart = pd.concat({
        "Simulated frequency": normalizer(analysis.sample[stat]).value_counts(normalize=True),
        "Prior observed frequency": normalizer(own[stat]).value_counts(normalize=True),
    }, axis=1).fillna(0).sort_index()
    chart.index.name = LABELS[stat] + (" (minute bins)" if stat == "minutes" else "")
    st.bar_chart(chart)
    estimate = analysis.forecast.summary(stat)
    for column, name, value in zip(st.columns(3), ("Expected value", "Median", "Prediction interval"),
                                    (f"{estimate['mean']:.2f}", f"{estimate['median']:.2f}",
                                     f"{estimate['lower']:g} to {estimate['upper']:g}"), strict=True):
        column.metric(name, value)
    if stat == "minutes" and player.get("minutes", {}).get("validation_status") == "shadow":
        widened = player["minutes"]
        st.caption(f"Historical interval challenger · {widened['lower']:.1f} to {widened['upper']:.1f} minutes · "
                   f"{widened['calibration_n']} earlier calibration appearances.")
    line_col, direction_col = st.columns(2)
    line = line_col.number_input("Statistical threshold", min_value=0., value=LINES.get(stat, 1.5), step=.5,
                                 key=f"p4_distribution_line_{stat}")
    direction = direction_col.selectbox("Threshold direction", (">", "<", ">=", "<="), key="p4_distribution_op")
    leg = PropLeg(stat, direction, line)
    result = analysis.threshold(stat, line, direction)
    known = leg.masks(own[stat].to_numpy())[0].mean()
    _table([{"Threshold": _event([leg]), "Model probability": result["probability"], "Historical frequency": known,
             "Push": result["push_probability"], "Prior appearances": len(own), "Simulation draws": count}],
           percentages=("Model probability", "Historical frequency", "Push"))


def _correlation(engine, zone):
    record, player = _saved_player(engine, zone, "p4_correlation")
    if player is None:
        return
    _historical_context(player)
    analysis = replay_player(record, player["player_id"])
    own = analysis.phase3.draws.iloc[:analysis.phase3.own_games]
    ax, ay = st.columns(2)
    x = ax.selectbox("First statistic", CORRELATION_STATS, index=1, format_func=LABELS.get, key="p4_corr_x")
    y = ay.selectbox("Second statistic", CORRELATION_STATS, index=2, format_func=LABELS.get, key="p4_corr_y")
    st.caption(f"{len(own)} earlier player appearances · {record['simulations']:,} shared simulation draws")
    columns = list(CORRELATION_STATS)
    left, right = st.columns(2)
    left.markdown("**Observed correlations**")
    left.dataframe(own[columns].corr().rename(index=LABELS, columns=LABELS).round(2), width="stretch")
    right.markdown("**Context-weighted correlations**")
    right.dataframe(analysis.correlations().rename(index=LABELS, columns=LABELS).round(2), width="stretch")
    if x != y:
        joint = analysis.sample.groupby([x, y]).size().rename("frequency").reset_index()
        st.scatter_chart(joint.rename(columns=LABELS), x=LABELS[x], y=LABELS[y], size="frequency")
        a, b = st.columns(2)
        x_line = a.number_input("First threshold (at least)", min_value=0., value=float(round(LINES.get(x, 1.5))),
                                key=f"p4_corr_x_line_{x}")
        y_line = b.number_input("Second threshold (at least)", min_value=0., value=float(round(LINES.get(y, 1.5))),
                                key=f"p4_corr_y_line_{y}")
        try:
            result = analysis.evaluate([(x, ">=", x_line), (y, ">=", y_line)])
        except ValueError as error:
            st.warning(str(error))
        else:
            _result(result)
    st.caption("Correlation measures association. A player's statistical relationships can change with role, "
               "playing time and opposition.")


def _performance(engine, zone, now):
    mode = st.radio("Ledger mode", ("paper", "shadow"), horizontal=True, key="p4_performance_mode")
    items = engine.paper.records(mode=mode)
    if not items:
        st.info("No prospective selections have been recorded for this mode.")
        return
    today = now.tz_convert(zone).date()
    days = [day for row in items if (day := _date_value(row, zone))]
    oldest, latest_day = min(days, default=today), max(days, default=today)
    start, end = st.columns(2)
    start = start.date_input("Start date", oldest, key="p4_performance_start")
    end = end.date_input("End date", latest_day, key="p4_performance_end")
    version = _options(st, "Model version", (row["model_version"] for row in items), "p4_performance_version")
    items = [row for row in items if (day := _date_value(row, zone)) and start <= day <= end
             and (version is None or version == row["model_version"])]
    details = _summary(items)
    for column, label, key in zip(st.columns(4), ("Selections", "Evaluated", "Pending", "Scored"),
                                  ("total_selections", "evaluated_selections", "pending_selections",
                                   "scored_selections"), strict=True):
        column.metric(label, details[key])
    _table([{label: details[key] for key, label in _PAPER_METRICS.items()}],
           percentages=("Observed hit rate", "Mean prediction", "Theoretical return per unit"))
    if not details["priced_evaluations"]:
        st.caption("Theoretical paper returns require verified offered prices and applicable settlement rules.")
    if bins := details["calibration"]:
        st.caption("Prospective calibration by probability bin")
        _table(bins, percentages=("mean_probability", "observed_rate"))
    if details["scored_selections"]:
        scored = pd.DataFrame([{"Date": _date_value(row, zone), "Observed frequency": row["joint_hit"],
                                "Model prediction": row["probability"], "Brier score": row["brier"]}
                               for row in items if row.get("joint_hit") is not None])
        st.line_chart(scored.groupby("Date")[["Observed frequency", "Model prediction", "Brier score"]].mean())
    group = st.selectbox("Performance breakdown", ("leg_count", "statistic", "model_version", "probability_range",
                                                    "price_range"), format_func=_label, key="p4_performance_breakdown")
    _table([{"Group": LABELS.get(label, label), **{name: values[key] for key, name in _PAPER_METRICS.items()}}
            for label, values in _breakdown(items, group).items()],
           percentages=("Observed hit rate", "Mean prediction", "Theoretical return per unit"))


def _learning(engine, service, now):
    registry = engine.registry.status(engine.paper)
    report = engine.paper.summary("shadow")
    daily = _read(service.phase1.root / REPORT_FILE)
    for column, name, value in zip(st.columns(3), ("Joint experiment outcomes", "Joint model champion", "Shadow pending"),
                                    (report["scored_selections"], registry.get("active") or "None",
                                     report["pending_selections"]), strict=True):
        column.metric(name, value)
    benchmark = registry.get("historical") or {}
    if isinstance(benchmark, dict) and benchmark.get("all"):
        st.caption(f"Historical experiment · {benchmark['start']} to {benchmark['end']} · "
                   f"{benchmark['forecasted']:,} player-games · {benchmark['game_days']:,} game days")
        _table([{"Method": name, "Outcomes": fields["n"], "Brier": fields.get("brier"),
                 "Log loss": fields.get("log_loss"), "Calibration error": fields.get("ece")}
                for name, fields in benchmark["all"].items()])
    validation = registry.get("validation")
    if validation:
        with st.expander("Latest joint model validation decision"):
            st.write("Promotion criteria met" if validation["ready"] else "Promotion criteria pending")
            for reason in validation.get("reasons", []):
                st.write(reason)
            _table([{"Legs": size, "Paired outcomes": values["n"], "Game days": values["game_days"],
                     "Player-games": values["player_games"], "Brier improvement": values.get("brier_improvement")}
                    for size, values in validation.get("prospective", {}).items()])
    else:
        st.caption("A joint model promotion requires enough paired prospective outcomes and a qualified historical benchmark.")
    if report["scored_selections"]:
        errors = engine.paper.summary("shadow", group_by="statistic")
        _table([{"Statistic": LABELS.get(key, key), "Scored": value["scored_selections"],
                 "Mean probability error": value["mean_probability_error"], "Brier": value["joint_brier_score"]}
                for key, value in errors.items()], percentages=("Mean probability error",))
    _table([{"Model version": version, "Role": _label(role)} for version, role in registry.get("versions", {}).items()])
    if history := registry.get("history"):
        with st.expander("Joint promotion and rollback history"):
            _table([{"Date": _time(event["at"], service.phase1.timezone), "Model before": event.get("previous"),
                     "Model after": event.get("active"), "Reason": _label(event["reason"])} for event in history])
    st.caption("Joint model evaluation measures saved predictions. Parameter training is recorded in the training runs.")
    root = service.phase1.root
    learning = LearningSettings.load(service.learning_config)
    with st.expander("Individual forecast learning and training"):
        _service_learning(phase3_root(root, service.environment), ModelStore(root, environment=service.environment),
                          daily, service.phase1.timezone, now, learning, _read(root / "quality.json"))


def _usage(engine, service):
    market = engine.settings.market
    st.caption("Statistical projections, shared simulations, replays, and ledger scoring run locally without API credits.")
    st.write(f"Market polling · {'Enabled' if market.get('enabled') else 'Disabled'}  |  "
             f"Quote age limit · {engine.settings.max_quote_age:g} minutes")
    st.caption("The market provider shares the game's pregame collection windows and provider budgets in phase1.toml. "
               "An exact combination quote is shown only when recorded with verified provenance.")
    automation = service_status(service.phase1.root).get("automation", {})
    _service_usage(service, automation)
    _table([{"Game": job.get("game_id"), "Market collection window": _label(job.get("stage")),
             "Scheduled": _time(job.get("due_at"), service.phase1.timezone)}
            for job in automation.get("pending_jobs", []) if job.get("stage") in MARKET_WINDOWS])


@st.fragment(run_every=30)
def render_phase4(service=None):
    service = service or ServiceSettings.load()
    root, zone = service.phase1.root, service.phase1.timezone
    engine = PropEngine(root, PropSettings.load(service.prop_config), environment=service.environment)
    now = timestamp(utc_now())
    if service.environment == "simulation":
        st.warning("Simulation store")
    section = st.selectbox("Phase 4 view", SECTIONS, key="p4_section")
    st.subheader(section)
    pages = (
        lambda: _today(engine, root, now, zone), lambda: _analyzer(engine, zone, now),
        lambda: _paper_picks(engine, zone), lambda: _profile(root, zone, now),
        lambda: _distribution(engine, zone), lambda: _correlation(engine, zone),
        lambda: _performance(engine, zone, now), lambda: _learning(engine, service, now),
        lambda: _usage(engine, service),
    )
    pages[SECTIONS.index(section)]()
