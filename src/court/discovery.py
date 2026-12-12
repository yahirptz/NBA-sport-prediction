"""Read-only discovery and a local shared-sample combination builder."""
from datetime import timedelta
from hashlib import sha256

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.court.components import (ROLE, combination_cards, empty, label, leg_label, metric_tiles, number,
                                  pct, prediction_cards, section, time_label)
from src.court.data import PRODUCTION_ROLES, STATS, combine_cards
from src.phase1.storage import timestamp
from src.phase2.ledger import Ledger
from src.phase3.distribution import SUPPORTED_TARGETS
from src.phase4.joint import SIMULATION_COUNTS, PropLeg
from src.phase4.markets import MarketStore
from src.phase4.market_pricing import (american_to_decimal, fair_decimal_odds, implied_probability,
                                      market_no_vig, quote_freshness, validate_decimal)
from src.phase4.recommendations import STATUS_PRIORITY, ranked, snapshot_recommendations
from src.phase43.odds import assess_price

CATEGORIES = {"All": None, "Points": "pts", "Rebounds": "reb", "Assists": "ast", "Three-pointers": "fg3m",
              "PRA": "pts_reb_ast", "Steals": "stl", "Blocks": "blk", "Other": "other"}
SORT_FIELDS = {"Model reliability": ("reliability_score", True), "Market-relative value": ("expected_unit_return", True),
               "Statistical probability": ("probability", True), "Historical hit rate": ("historical_hit_rate", True),
               "Prediction uncertainty": ("uncertainty_interval", False), "Game start time": ("tipoff_at", False)}
DEFAULT_LEG_STATS = ("pts", "reb", "ast", "fg3m")


@st.cache_data(max_entries=48, show_spinner=False)
def _earlier_predictions(root, environment, game_id, snapshot_id, policy, _record):
    # The snapshot ID binds these immutable model rows, even if later box results arrive.
    predictions = Ledger(root, environment=environment).predictions(game_id)
    return snapshot_recommendations(_record, policy, predictions)


def _prediction_price(row, available, now, max_age):
    exact = (row["stat"], row["operator"], row["threshold"])
    base = {"game_id": str(row["game_id"]), "market_type": "player_prop", "player_id": row["player_id"],
            "tipoff_at": row["tipoff_at"]}
    forecast = row | {"legs": [base | {"stat": exact[0], "operator": exact[1], "threshold": exact[2]}]}
    sources = [(quote, quote["legs"][0]) for quote in available
               if quote["player_id"] == row["player_id"] and len(quote["legs"]) == 1]
    assessed = []
    for quote, leg in sources:
        if (leg["stat"], leg["operator"], leg["threshold"]) != exact:
            continue
        price = assess_price(forecast, quote | {"legs": [base | leg]}, at=now, max_age_minutes=max_age)
        peer = next((else_quote for else_quote, else_leg in sources if else_quote["bookmaker"] == quote["bookmaker"]
                     and else_quote["provider"] == quote["provider"] and else_leg["stat"] == leg["stat"]
                     and else_leg["threshold"] == leg["threshold"] and {else_leg["operator"], leg["operator"]} == {">", "<"}), None)
        if peer and price["price_kind"] == "verified_quote" and (market := market_no_vig(quote, peer, at=now,
                                                                                         max_age_minutes=max_age)):
            price["no_vig"] = market
        assessed.append(price)
    return max(assessed, key=lambda a: (a["price_kind"] == "verified_quote", a["decimal_odds"] or 0),
               default=assess_price(forecast, at=now))


def collect_predictions(data, records, games, *, flagged=False):
    """Use saved rows, or match an older snapshot to its original local model probabilities."""
    gathered = []
    markets = MarketStore(data.root, environment=data.service.environment, initialize=False)
    for game in games:
        game_id = game["game_id"]
        record = records.get(game_id)
        if record is None:
            continue
        if flagged:
            items = [row for player in record.get("players", ()) for row in player.get("individual_predictions", ())
                     if not row.get("eligible")]
        elif "recommendations" in record:
            items = record["recommendations"]
        else:
            items = _earlier_predictions(str(data.root), data.service.environment, game_id, record["snapshot_id"],
                                         data.props.recommendations, record)
        available = markets.quotes(game_id, cutoff=data.now) if items else ()
        for row in items:
            price = _prediction_price(row, available, data.now, data.props.max_quote_age)
            gathered.append(row | {"game_status": game["status"], "snapshot_id": record["snapshot_id"],
                                   "market_assessment": price, "expected_unit_return": price["expected_unit_return"]})
    return ranked(gathered)


def _upcoming(data, game_id=None):
    return [game for game in data.slate() if (game_id is None or str(game["game_id"]) == str(game_id))
            and game["status"] == "scheduled" and not game.get("actual_tipoff_at")
            and timestamp(game["tipoff_at"]) > data.now]


def _matchup(game, zone):
    return f"{game['away_team']} at {game['home_team']} · {time_label(game['tipoff_at'], zone, full=True)}"


def _sort_predictions(items, preference):
    field, descending = SORT_FIELDS[preference]
    if field == "uncertainty_interval":
        def value(row):
            interval = row.get(field)
            return interval[1] - interval[0] if interval else float("inf")
    elif field == "tipoff_at":
        def value(row):
            return timestamp(row[field])
    else:
        def value(row):
            number = row.get(field)
            return -number if number is not None and descending else float("inf")
    if field == "expected_unit_return":
        items = [row for row in items if row.get(field) is not None]
    return sorted(items, key=lambda row: (value(row), STATUS_PRIORITY.get(row["validation_status"], 4)))


def _threshold_key(row):
    return row["stat"], row["operator"], row["threshold"]


def _availability(row):
    return row.get("availability_evidence") or row.get("availability") or "missing"


def _prediction_filters(data, games, items, category, game_id, preference):
    if category == "other":
        items = [row for row in items if row["stat"] not in CATEGORIES.values()]
    elif category is not None:
        items = [row for row in items if row["stat"] == category]
    selected_games = {game["game_id"]: game for game in games}
    with st.expander("Filter predictions", expanded=True):
        left, middle, right = st.columns(3)
        game = left.selectbox("Game", [None, *selected_games], index=0 if game_id is None or game_id not in selected_games else 1,
                              format_func=lambda value: _matchup(selected_games[value], data.zone) if value else "All matchups")
        team = middle.selectbox("Team", [None, *sorted({row["team"] for row in items if row.get("team")})],
                                format_func=lambda value: value or "All teams")
        player = right.text_input("Player", placeholder="Search by name").strip().casefold()
        left, middle, right = st.columns(3)
        thresholds = sorted({_threshold_key(row) for row in items})
        threshold = left.selectbox("Threshold", [None, *thresholds], format_func=lambda value: (
            leg_label(dict(zip(("stat", "operator", "threshold"), value, strict=True))) if value else "All thresholds"))
        availability = middle.selectbox("Availability", [None, *sorted({_availability(row) for row in items})],
                                        format_func=lambda value: label(value, "All availability states"))
        role = right.selectbox("Model validation", [None, *dict.fromkeys(row["validation_status"] for row in items)],
                               format_func=lambda value: ROLE.get(value, "All model states"))
        left, middle, right = st.columns(3)
        probability = left.slider("Minimum model probability", 0, 100, 0, format="%d%%") / 100
        history = middle.number_input("Minimum prior appearances", min_value=0, value=0, step=1)
        start = right.selectbox("Game start", ("Any time", "Next 4 hours", "Today", "Tomorrow"))
    def within_window(row):
        tip = timestamp(row["tipoff_at"])
        if start == "Next 4 hours":
            return data.now < tip <= data.now + timedelta(hours=4)
        if start == "Today":
            return tip.tz_convert(data.zone).date() == data.date
        if start == "Tomorrow":
            return tip.tz_convert(data.zone).date() == data.date + timedelta(days=1)
        return True

    matching = [row for row in items if (game is None or row["game_id"] == game)
                and (team is None or row.get("team") == team)
                and (not player or player in (row.get("player_name") or "").casefold())
                and (threshold is None or _threshold_key(row) == threshold)
                and (availability is None or _availability(row) == availability)
                and (role is None or row["validation_status"] == role)
                and row["probability"] >= probability and row["sample_size"] >= history and within_window(row)]
    return _sort_predictions(matching, preference)


def _page(items, page_size, key):
    pages = (len(items) + page_size - 1) // page_size
    st.caption(f"{len(items):,} saved candidates")
    if pages <= 1:
        return items
    if st.session_state.get(key, 1) > pages:
        st.session_state[key] = 1
    page = st.selectbox("Result page", range(1, pages + 1), key=key)
    start = (page - 1) * page_size
    return items[start:start + page_size]


def _awaiting(data, games):
    due = [value for game in games if (value := data.next_prediction(game)) is not None]
    return (f"Next scheduled forecast at {time_label(min(due), data.zone, full=True)}."
            if due else "The saved schedule has no remaining pregame forecast window.")


def render_predictions(data, *, game_id=None):
    section("Player Predictions", "Saved pregame forecasts and individual statistical research.")
    games = [game for game in data.slate() if game["status"] in {"scheduled", "in_progress", "final"}
             and (game_id is None or game["game_id"] == game_id)]
    if not games:
        empty("No matching matchups", "The saved NBA slate has no matchups for this view.")
        return
    records = data.records(games)
    if not records:
        empty("Predictions are pending", _awaiting(data, games))
        return
    qualifying = collect_predictions(data, records, games)
    flagged = collect_predictions(data, records, games, flagged=True)
    options = ("Qualifying candidates", "Flagged forecasts")
    show_flagged = bool(flagged) and st.radio("Show", options, horizontal=True, key="cp_prediction_visibility") == options[1]
    items = flagged if show_flagged else qualifying
    if not items:
        empty("No qualifying predictions", "The saved forecasts did not meet the configured research criteria for this slate.")
        return
    category = st.pills("Statistical category", tuple(CATEGORIES), default="All", key="cp_prediction_category") or "All"
    preference = st.selectbox("Rank by", tuple(SORT_FIELDS))
    filtered = _prediction_filters(data, games, items, CATEGORIES[category], game_id, preference)
    if not filtered:
        if preference == "Market-relative value":
            empty("No validated value candidates", "Value ranking requires a fresh exact quote, verified settlement terms, and calibrated model evidence.")
            return
        empty("No matching predictions", "Change the filters to show another group of saved forecasts.")
        return
    visible = _page(filtered, data.settings.recommendations_per_page, "cp_prediction_page")
    if show_flagged:
        st.caption("These saved forecasts were excluded by the recommendation policy. The cards retain the model and data limitations.")
    if any(item.get("retrospective_display") for item in visible):
        st.caption("This page includes older snapshots reconstructed from saved pregame inputs for display.")
    if any(timestamp(item["tipoff_at"]) <= data.now for item in visible):
        st.caption("Games past tipoff show the forecasts saved before the game.")
    prediction_cards(visible, data.settings, data.zone)


def _browse_combinations(data, *, game_id):
    games = _upcoming(data, game_id)
    if not games:
        empty("No upcoming games", "There are no matching pregame matchups in the saved NBA schedule.")
        return
    records = data.records(games)
    if not records:
        empty("Combination analysis is pending", _awaiting(data, games))
        return
    limits = sorted(set(data.props.selection.leg_counts))
    left, middle, right = st.columns(3)
    sizes = left.multiselect("Number of legs", limits, default=limits)
    matchups = {row["game_id"]: row for row in games}
    chosen = middle.selectbox("Game", [None, *matchups], format_func=lambda key: (
        _matchup(matchups[key], data.zone) if key else "All upcoming games"), key="cp_combo_game_filter")
    text = right.text_input("Player", placeholder="Search by name", key="cp_combo_player_filter").strip().casefold()
    mode = st.pills("Research status", ("All", "Validated", "Experimental"), default="All", key="cp_combo_mode") or "All"
    combinations = [row for row in combine_cards(records, games, allowed=sizes)
                    if ((mode == "All") or (row["validation_status"] in PRODUCTION_ROLES) == (mode == "Validated"))
                    and (chosen is None or row["game_id"] == chosen)
                    and (not text or text in (row.get("player_name") or "").casefold())]
    if not combinations:
        empty("No qualifying combinations", "The saved same-player analyses do not meet these filters and support requirements.")
        return
    if not any(row["validation_status"] in PRODUCTION_ROLES for row in combinations):
        st.info("The displayed combinations are experimental research. Their saved joint models have no validated deployment for these snapshots.")
    visible = _page(combinations, data.settings.recommendations_per_page, "cp_combinations_page")
    for roles, title in ((PRODUCTION_ROLES, "Validated combinations"), ({"shadow"}, "Experimental combinations")):
        group = [row for row in visible if row["validation_status"] in roles]
        if group:
            section(title)
            combination_cards(group, data.settings, data.zone)


def _prefilled(token):
    if not token or len(token) > 200:
        return ()
    try:
        legs = tuple(PropLeg(stat, op, float(line)) for part in token.split("|") for stat, op, line in (part.split(":"),))
    except (TypeError, ValueError):
        return ()
    return legs if len(legs) in (2, 3, 4) else ()


def _saved_records(data):
    games = {game["game_id"]: game for game in data.slate()}
    recent = data.analyses.listing(limit=48)
    if recent:
        frame = data.games()
        if not frame.empty:
            known_ids = {row["game_id"] for row in recent} - games.keys()
            games.update((row["game_id"], row) for row in frame.loc[frame.game_id.isin(known_ids)].to_dict("records"))
    return data.records(list(games.values()))


def _leg_controls(data, defaults, identity):
    lengths = (2, 3, 4)
    count = st.selectbox("Number of conditions", lengths, index=lengths.index(len(defaults)) if defaults else 0,
                         key=f"cp_combo_leg_count_{identity}")
    st.caption("Every condition applies to the selected player in the selected game.")
    choices = []
    for i in range(count):
        preset = defaults[i] if i < len(defaults) else None
        left, middle, right = st.columns((2, 1, 1))
        stat = left.selectbox(f"Statistic for leg {i + 1}", SUPPORTED_TARGETS,
                              index=SUPPORTED_TARGETS.index(preset.stat if preset else DEFAULT_LEG_STATS[i]),
                              format_func=STATS.get, key=f"cp_combo_stat_{identity}_{i}")
        directions = (">", "<", ">=", "<=")
        op = middle.selectbox(f"Direction for leg {i + 1}", directions, format_func=lambda value: (
            {">": "Over", "<": "Under", ">=": "At least", "<=": "At most"}[value]),
            index=directions.index(preset.operator) if preset and stat == preset.stat else 0,
            key=f"cp_combo_direction_{identity}_{i}_{stat}")
        levels = data.props.thresholds.get(stat, (1.5,))
        value = preset.line if preset and stat == preset.stat else float(levels[len(levels) // 2])
        line = right.number_input(f"Threshold for leg {i + 1}", min_value=0., value=value, step=.5,
                                  key=f"cp_combo_line_{identity}_{i}_{stat}")
        choices.append(PropLeg(stat, op, line))
    return choices


def _comparison_chart(result):
    events = [{"Event": "All conditions", "Probability": result["probability"], "Kind": "Joint"},
              *({"Event": leg_label(row), "Probability": row["probability"], "Kind": "Individual"}
                for row in result["leg_details"])]
    chart = alt.Chart(pd.DataFrame(events)).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Simulation probability"),
        y=alt.Y("Event:N", sort=[item["Event"] for item in events], title=None),
        color=alt.Color("Kind:N", scale=alt.Scale(domain=["Joint", "Individual"], range=["#a8a4ff", "#6d9eff"]), legend=None),
        tooltip=[alt.Tooltip("Event:N"), alt.Tooltip("Probability:Q", format=".1%")],
    ).properties(height=140)
    st.altair_chart(chart, width="stretch")


def _history_chart(analysis, legs):
    sample = analysis.phase3.draws.iloc[:analysis.phase3.own_games].tail(20)
    dates = sample["day"].astype(str).str.slice(0, 10).tolist()
    data = {"Date": dates}
    masks = []
    cells = []
    for leg in legs:
        name = leg_label(leg.to_dict(), short=True)
        values = sample[leg.stat].to_numpy(dtype=float)
        wins, pushes = leg.masks(values)
        masks.append(wins)
        data[name] = [f"{value:g} · {state}" for value, state in zip(
            values, np.select([wins, pushes], ["Hit", "Push"], default="Miss"), strict=True)]
        cells.extend({"Appearance": day, "Condition": name, "Result": state, "Value": value} for day, state, value in zip(
            dates, np.select([wins, pushes], ["Hit", "Push"], default="Miss"), values, strict=True))
    joint = np.logical_and.reduce(masks)
    data["Joint event"] = np.where(joint, "All hit", "At least one condition missed or pushed")
    section("Observed combination history", f"All conditions were reached in {int(joint.sum())} of the last {len(sample)} verified appearances.")
    chart = alt.Chart(pd.DataFrame(cells)).mark_rect(cornerRadius=2, stroke="#182234", strokeWidth=2).encode(
        x=alt.X("Appearance:O", title=None, axis=alt.Axis(labelAngle=-35, labelLimit=78, tickMinStep=1)),
        y=alt.Y("Condition:N", title=None),
        color=alt.Color("Result:N", scale=alt.Scale(domain=["Hit", "Miss", "Push"], range=["#55be97", "#b85e72", "#d3aa61"])),
        tooltip=["Appearance:O", "Condition:N", "Result:N", "Value:Q"],
    ).properties(height=115 + len(legs) * 28)
    st.altair_chart(chart, width="stretch")
    with st.expander("See observed game values"):
        st.dataframe(pd.DataFrame(data).iloc[::-1], hide_index=True, width="stretch")


def _correlations(analysis, legs):
    names = tuple(dict.fromkeys(leg.stat for leg in legs))
    if len(names) < 2:
        return
    coefficients = analysis.correlations(names).rename(index=STATS, columns=STATS)
    display = coefficients.rename_axis(index="Statistic", columns="Paired statistic").stack().dropna().rename("Correlation").reset_index()
    with st.expander("Context-weighted correlations", expanded=True):
        if display.empty:
            st.caption("The selected statistics have insufficient variation for a correlation estimate.")
            return
        chart = alt.Chart(display).mark_rect(stroke="#172238", strokeWidth=2).encode(
            x=alt.X("Statistic:N", title=None, axis=alt.Axis(labelAngle=-23)), y=alt.Y("Paired statistic:N", title=None),
            color=alt.Color("Correlation:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#be6484", "#263b5b", "#63dbad"])),
            tooltip=["Statistic:N", "Paired statistic:N", alt.Tooltip("Correlation:Q", format=".2f")],
        ).properties(height=max(165, len(names) * 36))
        st.altair_chart(chart, width="stretch")
        st.caption("These are historical associations in the saved weighted outcomes. A player's role and opposition can change the relationships.")


def _prices(result, record, player, data):
    settlement = result["settlement"]
    fair = fair_decimal_odds(result["probability"], settlement["all_void"])
    quote = next((entry for entry in player.get("markets", ()) if entry.get("legs") == result["legs"]
                  and entry.get("verified_actual") and entry.get("decimal_odds") is not None), None)
    with st.expander("Fair price and manual price comparison"):
        st.metric("Model-implied fair decimal odds", number(fair, decimals=2, default="Unavailable"))
        st.caption("The fair price is conditional on playing and refunds a wholly pushed combination. Actual settlement can differ.")
        if quote:
            freshness = quote_freshness(quote, record["cutoff_at"], data.props.max_quote_age)
            st.write(f"Recorded exact offer {number(quote['decimal_odds'], decimals=2)} decimal · {quote['sportsbook']} · {label(freshness)} at the saved cutoff")
        else:
            st.caption("No verified exact combined price was saved.")
        left, right = st.columns((1, 2))
        odds_format = left.selectbox("Manual odds format", ("Decimal", "American"), key="cp_manual_odds_format")
        raw = right.text_input("Optional manual price", placeholder="2.25" if odds_format == "Decimal" else "+125",
                               key="cp_manual_odds_price").strip()
        if raw:
            try:
                price = american_to_decimal(raw) if odds_format == "American" else validate_decimal(float(raw))
            except ValueError as error:
                st.warning(str(error))
            else:
                st.metric("Manual price implied probability", pct(implied_probability(price)))
                st.caption("This is a hypothetical price comparison. It has no verified exact sportsbook offer or applicable payout terms.")


def _build_combination(data, *, player_id, game_id, legs):
    records = _saved_records(data)
    supported = {game: record for game, record in records.items() if any(row.get("donors") for row in record["players"])}
    if not supported:
        empty("No saved distributions", "The builder needs a pregame player snapshot with verified historical support.")
        return
    keys = list(supported)
    game = st.selectbox("Saved game", keys, index=keys.index(game_id) if game_id in keys else 0,
                        format_func=lambda key: _matchup(supported[key]["game"], data.zone), key="cp_builder_game")
    record = supported[game]
    players = {row["player_id"]: row for row in record["players"] if row.get("donors")}
    order = sorted(players, key=lambda key: players[key].get("player_name") or "")
    left, right = st.columns(2)
    player = left.selectbox("Player", order, index=order.index(player_id) if player_id in order else 0,
                            format_func=lambda key: f"{players[key]['player_name']} · {players[key]['team']}", key=f"cp_builder_player_{game}")
    initial = record["simulations"]
    count = right.selectbox("Simulation draws", SIMULATION_COUNTS, index=SIMULATION_COUNTS.index(initial), key="cp_builder_draws")
    defaults = _prefilled(legs) if game == game_id and player == player_id else ()
    identity = f"{game}_{player}_{sha256(str(defaults).encode()).hexdigest()[:12]}"
    conditions = _leg_controls(data, defaults, identity)
    analysis = data.simulation(record, player, count)
    try:
        result = analysis.evaluate(conditions)
    except ValueError as error:
        st.warning(str(error))
        return
    validated = record.get("champion") == result["model_version"]
    section("Shared-sample estimate", f"{'Validated for this snapshot' if validated else 'Experimental joint model'} · "
            f"{result['simulations']:,} draws · {result['own_games']} prior appearances · Saved {time_label(record['cutoff_at'], data.zone, full=True)}")
    metric_tiles([("Joint estimate", pct(result["probability"])), ("Observed joint rate", pct(result["historical_joint"])),
                  ("Independence comparison", pct(result["independence"])), ("Phase 3 reference", pct(result["phase3_joint"]))])
    _comparison_chart(result)
    low, high = result["mc_interval"]
    dlow, dhigh = result["donor_interval"]
    st.caption(f"Monte Carlo noise interval {pct(low)} to {pct(high)} · Donor support {pct(dlow)} to {pct(dhigh)} · "
               f"{result['effective_n']:.1f} effective outcomes. These estimates are conditional on participation.")
    if result["overlapping_statistics"]:
        st.caption("Some conditions share box-score components. Each draw preserves those shared values.")
    _history_chart(analysis, conditions)
    _correlations(analysis, conditions)
    _prices(result, record, players[player], data)


def render_combinations(data, *, player_id=None, game_id=None, legs=None):
    section("Single-Player Combinations", "Explore saved same-player research and estimate custom conditions from one shared simulation.")
    modes = ("Discover", "Build a combination")
    mode = st.radio("Combination view", modes, index=1 if player_id is not None else 0,
                    horizontal=True, key="cp_combination_view")
    if mode == "Discover":
        _browse_combinations(data, game_id=game_id)
    else:
        _build_combination(data, player_id=player_id, game_id=game_id, legs=legs)
