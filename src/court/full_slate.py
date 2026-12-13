"""Read saved team distributions, slate research, and a cached multi-game builder."""
from collections import Counter
from html import escape
import json

import pandas as pd
import streamlit as st

from src.court.components import (DIRECTION_LABELS, chip, empty, initials, label, leg_label, link_to, metric_tiles, number, pct,
                                  section, team_logo, time_label)
from src.court.data import STATS, TEAMS
from src.court.media import media_html
from src.phase1.storage import ParquetView, timestamp
from src.phase1.validation import TEAM_IDS
from src.phase42.config import IntelligenceSettings
from src.phase42.service import IntelligenceStore, _seed
from src.phase43.odds import assess_price, in_target_range

TEAM_CODES = {identity: abbreviation for abbreviation, identity in TEAM_IDS.items()}
MARKETS = {"player_prop": "Player prop", "moneyline": "Moneyline", "spread": "Point spread",
           "game_total": "Game total", "team_total": "Team total"}


def _store(data):
    return IntelligenceStore(data.root, data.service.environment)


def _code(leg):
    return leg.get("team") or TEAM_CODES.get(leg.get("team_id"))


def describe_leg(leg):
    if leg["market_type"] == "player_prop":
        stat = {"ftm": "Free throws made", "fta": "Free-throw attempts", "oreb": "Offensive rebounds",
                "dreb": "Defensive rebounds", "fg2m": "Two-pointers made", "fg2a": "Two-point attempts"}.get(leg["stat"])
        if stat is None:
            return leg_label(leg)
        return f'{DIRECTION_LABELS[leg["operator"]]} {leg["threshold"]:g} {stat.lower()}'
    team = _code(leg)
    if leg["market_type"] == "moneyline":
        return f"{team} to win"
    if leg["market_type"] == "spread":
        action = "to cover" if leg["operator"] in {">", ">="} else "to fail to cover"
        return f'{team} {action} {leg["threshold"]:+g}'
    name = f"{team} team points" if team else "Game total points"
    return f'{DIRECTION_LABELS[leg["operator"]]} {leg["threshold"]:g} {name}'


def team_summary(data, game):
    record = _store(data).current(game) if game.get("tipoff_at") else None
    return record["team_summary"] if record else None


def render_team_forecast(data, game):
    summary = team_summary(data, game)
    if not summary:
        return
    section("Team forecast", f'Experimental score model · Saved {time_label(summary["cutoff_at"], data.zone, full=True)}')
    home, away = game["home_team"], game["away_team"]
    metric_tiles([(f"{away} win", pct(summary["away_win"])), (f"{home} win", pct(summary["home_win"])),
                  (f"{away} points", number(summary["away_score"])), (f"{home} points", number(summary["home_score"])),
                  ("Home margin", number(summary["margin"])), ("Game total", number(summary["total"]))])
    intervals = [{"Outcome": label(key), "Mean": value["mean"], "Lower": value["lower"], "Upper": value["upper"]}
                 for key, value in summary["projections"].items()]
    st.dataframe(pd.DataFrame(intervals).round(1), hide_index=True, width="stretch")
    st.caption(f'{summary["support_games"]} prior team games of support. Intervals come from paired NBA score draws.')


def _leg_identity(leg):
    return {key: leg[key] for key in ("game_id", "market_type", "stat", "threshold", "operator", "team_id", "player_id")
            if key in leg}


def slate_cards(candidates, settings, zone, *, archived=False):
    if not candidates:
        return
    cards = []
    for candidate in candidates:
        legs = candidate["legs"]
        parts = []
        for leg in legs:
            player = leg.get("player_name")
            team = _code(leg)
            media = media_html(settings, "player", leg["player_id"], f"{player or 'Player'} portrait", initials(player)) if leg.get(
                "player_id") else team_logo(settings, team)
            stamp = time_label(leg.get("tipoff_at"), zone)
            named = f"{player} · " if player else ""
            outcome = label(leg.get("status"), "Pending") if archived else ""
            if archived and leg.get("actual_value") is not None:
                outcome += f' · Result {number(leg["actual_value"])}'
            details = f"{stamp} · {outcome}" if outcome else stamp
            parts.append(f'<li><div class="cp-person">{media}<div>{escape(named + describe_leg(leg))}'
                         f'<div class="cp-note">{escape(details)}</div></div></div>'
                         f'<strong>{pct(leg.get("probability"))}</strong></li>')
        token = json.dumps({"legs": [_leg_identity(leg) for leg in legs], "inputs": candidate.get("input_snapshots", {}),
                            "samples": candidate.get("simulation_samples"), "seed": candidate.get("simulation_seed")},
                           separators=(",", ":"))
        state = label(candidate.get("status"), "Pending") if archived else "Research preview"
        review = candidate.get("selection_review") or {}
        if review.get("status") == "abstained":
            state += " · Automatic endorsement withheld"
        elif review.get("status") == "endorsed":
            state += " · Eligible for research endorsement"
        scope = label(candidate.get("scope"))
        validation = label(candidate.get("validation_status"), "Shadow")
        anchor = link_to("View full analysis", "combinations", action=True, slate=token)
        market = candidate.get("market_assessment") or {}
        odds = market.get("american_odds")
        fair = market.get("model_fair_american")
        title = "Captured actual combined quote" if archived else "Actual combined quote"
        price = f"{title} {odds:+g}" if odds is not None and market.get("price_kind") == "verified_quote" else "No verified combined quote"
        if fair is not None:
            price += f" · Model-implied fair {fair:+g}"
        if estimate := (candidate.get("mathematical_price_estimate") or {}).get("american_odds"):
            price += f" · Mathematical cross-game estimate {estimate:+g}"
        cards.append(f'<article class="cp-card cp-shadow"><div class="cp-pair">{chip(validation, "experiment")}{chip(scope)}'
                     f'{chip(f"{len(legs)} legs")}</div><ul>{"".join(parts)}</ul><div class="cp-score-line">'
                     f'<span class="cp-event">Joint probability</span><strong class="cp-prob">{pct(candidate["probability"])}</strong></div>'
                     f'<p class="cp-note">{escape(state)} · {escape(time_label(candidate.get("cutoff_at"), zone, full=True))}</p>'
                     f'<p class="cp-note">{escape(price)}</p>'
                     f'<div class="cp-card-footer">{anchor}{link_to("Daily breakdown", "daily-research")}</div></article>')
    st.html('<div class="cp-card-grid">' + "".join(cards) + "</div>")


def slate_feed(data, *, future=True, priced=False):
    payload = _store(data).slate()
    games = {game["game_id"]: game for game in data.slate()}
    upcoming = {gid for gid, game in games.items() if game["status"] == "scheduled" and game.get("tipoff_at")
                and timestamp(game["tipoff_at"]) > data.now}
    candidates = payload.get("market_candidates", payload.get("priced_candidates", ())) if priced else payload.get("candidates", ())
    if not future:
        return candidates
    settings = IntelligenceSettings.load(data.service.intelligence_config)
    return [candidate | {"market_assessment": assess_price(candidate, candidate.get("market_quote"), at=data.now,
                                                            max_age_minutes=settings.quote_max_age_minutes)}
            for candidate in candidates if set(candidate["game_ids"]) <= upcoming]


def _discover(data):
    review = _store(data).slate().get("selection_reliability") or {}
    if review:
        st.caption(f'{review["reviewed"]} paper candidates reviewed · {review["endorsed"]} endorsed · '
                   f'{review["abstained"]} abstentions')
        if review.get("reasons"):
            with st.expander("Why automatic endorsement was withheld"):
                st.dataframe(pd.DataFrame([{"Reason": label(reason), "Candidates": total}
                                            for reason, total in sorted(review["reasons"].items())]), hide_index=True)
    priced = []
    for candidate in slate_feed(data, priced=True):
        if candidate["market_assessment"]["price_kind"] == "verified_quote":
            priced.append(candidate)
    mode = st.segmented_control("Research prices", ("Statistical combinations", "Actual quoted odds"),
                                default="Actual quoted odds" if priced else "Statistical combinations")
    if mode == "Actual quoted odds":
        settings = IntelligenceSettings.load(data.service.intelligence_config)
        default_bounds = (settings.target_american_min, settings.target_american_max)
        default_band = f"{default_bounds[0]:+d} to {default_bounds[1]:+d}"
        options = {default_band: default_bounds, "+100 to +150": (100, 150), "+150 to +200": (150, 200),
                   "+200 to +300": (200, 300), "Custom": None}
        band = st.selectbox("Target combined odds", tuple(options))
        bounds = options[band]
        if bounds is None:
            lower, upper = st.columns(2)
            bounds = (lower.number_input("Minimum American odds", value=default_bounds[0], step=5),
                      upper.number_input("Maximum American odds", value=default_bounds[1], step=5))
        if any(abs(value) < 100 for value in bounds) or bounds[0] > bounds[1]:
            st.warning("Use valid American odds ordered from minimum to maximum, such as −150 to +200.")
            return
        candidates = [row for row in priced if in_target_range(row["market_assessment"], *bounds)]
        if not candidates:
            empty("No qualifying exact combined quotes", "The current verified prices do not meet this target range.")
            return
    else:
        candidates = slate_feed(data)
        if not priced:
            st.caption("No current verified combined quotes are available. The model-implied prices are statistical estimates.")
    if not candidates:
        empty("No qualifying slate research candidates", "The worker saves candidates after compatible pregame inputs are available.")
        return
    tab = st.pills("Research category", ("All", "Player props", "Moneylines", "Spreads", "Totals", "Mixed",
                                        "Same game", "Cross-game", "Experimental"), default="All", key="p42_category") or "All"
    filters = {
        "Player props": lambda row: row["market_group"] == "player_only", "Mixed": lambda row: row["market_group"] == "mixed",
        "Same game": lambda row: len(row["game_ids"]) == 1, "Cross-game": lambda row: len(row["game_ids"]) > 1,
        "Experimental": lambda row: row.get("validation_status") == "shadow",
        "Moneylines": lambda row: all(leg["market_type"] == "moneyline" for leg in row["legs"]),
        "Spreads": lambda row: all(leg["market_type"] == "spread" for leg in row["legs"]),
        "Totals": lambda row: all(leg["market_type"] in {"game_total", "team_total"} for leg in row["legs"]),
        "All": lambda row: True,
    }
    left, center, right, end = st.columns(4)
    length = left.selectbox("Number of conditions", [None, 2, 3, 4, 5], format_func=lambda value: str(value or "Any"))
    teams = sorted({code for candidate in candidates for leg in candidate["legs"] if (code := _code(leg))})
    team = center.selectbox("Team", [None, *teams], format_func=lambda value: value or "Any")
    names = {game["game_id"]: f'{game["away_team"]} at {game["home_team"]}' for game in data.slate()}
    games = sorted({gid for candidate in candidates for gid in candidate["game_ids"]})
    game = right.selectbox("Game", [None, *games], format_func=lambda value: names.get(value, value) if value else "Any")
    roles = sorted({candidate.get("validation_status", "shadow") for candidate in candidates})
    validation = end.selectbox("Model status", [None, "Validated models only", *roles], format_func=lambda value: label(value, "Any"))
    selected = [row for row in candidates if filters[tab](row) and (not length or len(row["legs"]) == length)
                and (not team or any(_code(leg) == team for leg in row["legs"])) and (not game or game in row["game_ids"])
                and (not validation or row.get("validation_status") == validation
                     or validation == "Validated models only" and row.get("validation_status") == "champion")]
    if selected:
        slate_cards(selected[:data.settings.recommendations_per_page], data.settings, data.zone)
    else:
        empty("No combinations match", "Try another category, game, or leg count.")


@st.cache_resource(show_spinner=False, max_entries=48)
def _replay_bank(path, team_snapshot, player_snapshot, sample_count, seed, marks, _record, _player):
    from src.phase42.models import TeamForecast
    from src.phase42.slate import game_scenarios, observed_totals

    view = ParquetView(marks)
    history = observed_totals(view, _player["cutoff_at"])
    return game_scenarios(_player, TeamForecast.from_snapshot(_record["team_forecast"]), samples=sample_count,
                          seed=seed, history=history)


def _saved(data):
    index = _store(data)
    schedule = data.games()
    if schedule.empty:
        return {}
    ids = {meta["game_id"] for meta in index.listing(limit=100)}
    available = schedule.loc[schedule.game_id.isin(ids)].to_dict("records")
    return {game["game_id"]: record for game in available if (record := index.current(game)) is not None}


def _builder(data, token):
    from src.phase42.slate import SlateAnalysis, SlateLeg

    replay = {}
    try:
        parsed = json.loads(token or "[]") if len(token or "") < 3000 else []
        replay = parsed if isinstance(parsed, dict) else {}
        defaults = [SlateLeg.parse(leg).to_dict() for leg in replay.get("legs", parsed)]
    except (TypeError, ValueError, KeyError):
        defaults, replay = [], {}
    records = _saved(data)
    originals = {}
    index = _store(data)
    inputs = replay.get("inputs")
    if isinstance(inputs, dict):
        for gid, identifiers in inputs.items():
            if not isinstance(identifiers, dict) or type(identifiers.get("team_snapshot")) is not int:
                continue
            record = index.get(identifiers["team_snapshot"])
            if not record or record["game"]["game_id"] != gid:
                continue
            sid = identifiers.get("player_snapshot")
            prop = data.analyses.get(sid) if type(sid) is int else None
            if prop and (prop["game"]["game_id"] != gid or prop["game"]["tipoff_at"] != record["game"]["tipoff_at"]):
                continue
            records[gid], originals[gid] = record, prop
    if not records:
        empty("No team forecasts in the local cache", "Run the worker to save forecast snapshots for the slate.")
        return
    lengths = (2, 3, 4, 5)
    requested = st.selectbox("Number of legs", lengths, index=lengths.index(len(defaults)) if len(defaults) in lengths else 0)
    game_ids = list(reversed(records))
    params = IntelligenceSettings.load(data.service.intelligence_config)
    draw_counts = (5000, 10000, 25000, 50000)
    preferred_draws = replay.get("samples")
    draws = st.selectbox("Shared draws per game", draw_counts,
                         index=draw_counts.index(preferred_draws if preferred_draws in draw_counts else params.samples))
    if originals:
        st.caption("Saved scenario inputs are loaded for the linked games.")
    legs, banks, player_inputs = [], {}, {}
    for i in range(requested):
        initial = defaults[i] if i < len(defaults) else {}
        section(f"Leg {i + 1}")
        left, right = st.columns(2)
        gid = left.selectbox("Game", game_ids, index=game_ids.index(initial["game_id"]) if initial.get("game_id") in game_ids else i % len(game_ids),
                             format_func=lambda key: f'{records[key]["game"]["away_team"]} at {records[key]["game"]["home_team"]} · '
                                                     f'{time_label(records[key]["game"]["tipoff_at"], data.zone, full=True)}', key=f"p42_game_{i}")
        kinds = tuple(MARKETS)
        kind = right.selectbox("Market", kinds, index=kinds.index(initial.get("market_type", "moneyline")),
                               format_func=MARKETS.get, key=f"p42_kind_{i}")
        if initial.get("market_type") != kind or initial.get("game_id") != gid:
            initial = {}
        record = records[gid]
        game = record["game"]
        prop = originals[gid] if gid in originals else data.analyses.game(gid)
        if (not prop or prop["game"]["tipoff_at"] != game["tipoff_at"]
                or timestamp(prop["cutoff_at"]) >= timestamp(game["tipoff_at"])):
            prop = record | {"players": []}
        teams = {game["home_team_id"]: game["home_team"], game["away_team_id"]: game["away_team"]}
        pid = team = stat = None
        line, op = 0, ">"
        if kind == "player_prop":
            players = {row["player_id"]: row for row in prop["players"] if row.get("donors")}
            if not players:
                st.info("Player distributions are unavailable for this game. Team outcomes are available.")
                return
            identities = list(players)
            pid = st.selectbox("Player", identities, index=identities.index(initial["player_id"]) if initial.get("player_id") in identities else 0,
                               format_func=lambda key: players[key]["player_name"], key=f"p42_player_{i}_{gid}")
            team = players[pid]["team_id"]
            fields = set(players[pid]["donors"]["columns"])
            supported = [stat for stat in params.player_lines if stat in fields]
            if not supported:
                st.info("This player has no supported statistics in the saved distribution.")
                return
            stat = st.selectbox("Statistic", supported, index=supported.index(initial["stat"]) if initial.get("stat") in supported else 0,
                                format_func=lambda key: STATS.get(key, label(key)), key=f"p42_stat_{i}_{gid}_{pid}")
        elif kind in {"moneyline", "spread", "team_total"}:
            ids = list(teams)
            team = st.selectbox("Team", ids, index=ids.index(initial["team_id"]) if initial.get("team_id") in ids else i % 2,
                                format_func=lambda key: TEAMS.get(teams[key], teams[key]), key=f"p42_team_{i}_{gid}_{kind}")
        if kind != "moneyline":
            left, right = st.columns(2)
            default_line = {"spread": 3.5, "game_total": int(record["team_summary"]["total"]) + .5, "team_total": 110.5}.get(kind, 4.5)
            minimum = -150.0 if kind == "spread" else 0.0
            line = left.number_input("Signed handicap" if kind == "spread" else "Line", min_value=minimum,
                                     value=float(initial.get("threshold", default_line)), step=.5, key=f"p42_line_{i}_{gid}_{kind}_{stat}")
            if kind == "spread":
                choices = (">", "<")
                op = right.selectbox("Spread outcome", choices, index=int(initial.get("operator") in {"<", "<="}),
                                     format_func={">": "Cover", "<": "Fail to cover"}.get, key=f"p42_operator_{i}_{kind}")
            else:
                choices = (">", "<", ">=", "<=")
                op = right.selectbox("Pick direction", choices, index=choices.index(initial.get("operator", ">")),
                                     format_func=DIRECTION_LABELS.get, key=f"p42_operator_{i}_{kind}")
        legs.append(SlateLeg(gid, kind, stat=stat, threshold=line, operator=op, player_id=pid, team_id=team))
        if gid not in banks:
            marks = tuple(path for path in data.view.commits if (path / "teams.parquet").is_file() or (path / "box_versions.parquet").is_file())
            replay_seed = replay.get("seed")
            seed = _seed(replay_seed if gid in originals and type(replay_seed) is int else params.seed, record["snapshot_id"])
            banks[gid] = _replay_bank(str(data.root), record["snapshot_id"], prop["snapshot_id"], draws, seed, marks, record, prop)
            player_inputs[gid] = prop
    try:
        analysis = SlateAnalysis(banks)
        result = analysis.evaluate(legs)
    except ValueError as error:
        st.warning(str(error))
        return
    section("Joint outcome", "Experimental research · One saved scenario bank per game")
    low, high = result["cross_game_dependence_bounds"]
    metric_tiles([("Joint estimate", pct(result["probability"])), ("Independent legs diagnostic", pct(result["independence"])),
                  ("Push exposure", pct(result["push_probability"])), ("Dependence sensitivity", f"{pct(low)}–{pct(high)}")])
    st.dataframe(pd.DataFrame([{"Leg": describe_leg(leg), "Player or team": leg.get("player_name") or _code(leg),
                                "Win": pct(leg["probability"]), "Push": pct(leg["push_probability"]),
                                "Loss": pct(leg.get("loss_probability")),
                                "Historical support": leg.get("historical_support")}
                               for leg in result["legs"]]), hide_index=True, width="stretch")
    for assumption in result["assumptions"]:
        st.caption(assumption)
    if st.toggle("Check simulation precision"):
        from src.phase45.precision import adaptive_precision

        precision = adaptive_precision(analysis, legs, absolute_target=.01)
        final = precision["rounds"][-1]
        lower, upper = final["sampling_interval"]
        st.caption(f'{final["draws_per_game"]:,} of {draws:,} cached draws per game · '
                   f'Sampling interval {pct(lower)}–{pct(upper)} · '
                   + ("Precision target reached" if final["target_met"] else "Precision target requires more draws"))
        st.caption("The interval reflects random sampling. Availability, playing time, model calibration and dependence carry separate uncertainty.")
    if st.toggle("Show condition research"):
        from src.court.research import render_condition_evidence
        from src.phase43.context import ContextResearch

        def condition_name(i):
            leg = result["legs"][i]
            return " · ".join(filter(None, (leg.get("player_name"), describe_leg(leg))))

        selected = st.selectbox("Condition evidence", range(len(result["legs"])), format_func=condition_name)
        leg = result["legs"][selected]
        gid = leg["game_id"]
        record = records[gid]
        prop = player_inputs[gid]
        player = next((row for row in prop["players"] if row["player_id"] == leg.get("player_id")), None)
        source = prop if player is not None else record
        evidence = ContextResearch(data.view, source["cutoff_at"]).leg(
            source["game"], leg, player=player, model=leg | {"validation_status": result["validation_status"]},
            team_forecast=record["team_summary"])
        render_condition_evidence(evidence, key=f"builder-{leg['leg_id']}")
    from src.phase42.markets import SlateOddsStore
    from src.phase4.market_pricing import american_to_decimal, implied_probability, validate_decimal

    tips = {key: records[key]["game"]["tipoff_at"] for key in result["game_ids"]}
    quote = SlateOddsStore(data.root, environment=data.service.environment).exact(result["legs"], result["cutoff_at"], tipoffs=tips)
    with st.expander("Fair and quoted prices"):
        result["legs"] = [leg | {"tipoff_at": tips[leg["game_id"]]} for leg in result["legs"]]
        assessment = assess_price(result, quote, at=result["cutoff_at"])
        st.metric("Model-implied fair decimal price", number(assessment["model_fair_decimal"], decimals=2))
        if assessment["american_odds"] is not None:
            st.caption(f'{"Actual" if assessment["price_kind"] == "verified_quote" else "Reported"} combined quote '
                       f'{assessment["american_odds"]:+g} · {assessment["bookmaker"]} · '
                       f'Break-even {pct(assessment["break_even_probability"])}')
        else:
            st.caption("An exact combined price is unavailable for these conditions.")
        left, right = st.columns(2)
        format_ = left.selectbox("Optional price format", ("Decimal", "American"))
        value = right.text_input("Enter a reported or hypothetical exact price").strip()
        if value:
            try:
                price = american_to_decimal(value) if format_ == "American" else validate_decimal(float(value))
            except ValueError as error:
                st.warning(str(error))
            else:
                st.metric("Entered price implied probability", pct(implied_probability(price)))
                st.caption("User-entered comparison. An exact offered price and its settlement terms have not been verified.")


def render_analyzer(data, *, token=None, player_id=None, game_id=None, legs=None):
    section("Full-Slate Parlay Research", "Team and player conditions for nonmonetary paper testing")
    if legs and not token:
        from src.court.discovery import render_combinations

        render_combinations(data, game_id=game_id, player_id=player_id, legs=legs)
        return
    labels = ("Discover", "Build", "Paper history", "Single-player research")
    tab = st.segmented_control("Slate analysis", labels, default="Build" if token else "Discover", key="p42_slate_view")
    if tab == "Build":
        _builder(data, token)
    elif tab == "Paper history":
        from src.phase42.ledger import SlateLedger

        ledger = SlateLedger(data.root, environment=data.service.environment)
        saved = ledger.records(mode="shadow") + ledger.records(mode="paper")
        if not saved:
            empty("No locked slate paper records", "The worker saves eligible research in shadow mode before the earliest tipoff.")
            return
        with st.expander("Evaluation and calibration"):
            st.json(ledger.summary(mode="shadow"))
        counts = Counter(str(row.get("status", "pending")) for row in saved)
        st.caption(" · ".join(f"{number} {label(key)}" for key, number in counts.items()))
        recent = sorted(saved, key=lambda row: row["created_at"], reverse=True)[:data.settings.history_rows_per_page]
        slate_cards(recent, data.settings, data.zone, archived=True)
    elif tab == "Single-player research":
        from src.court.discovery import render_combinations

        render_combinations(data, game_id=game_id, player_id=player_id)
    else:
        _discover(data)
