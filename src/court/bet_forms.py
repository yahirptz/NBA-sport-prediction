"""Entry, correction, and bankroll actions for the personal tracker."""
from datetime import date, datetime, timedelta
from decimal import Decimal
from html import escape
import json
from pathlib import Path
from sqlite3 import Error as SQLiteError

import streamlit as st

from src.court.bet_tracker import cards, link, market_name, money, sport_name, units, wager_card
from src.court.components import label, pct, time_label
from src.phase1.storage import timestamp
from src.phase53.analytics import calendar_day, event_day
from src.phase53.imports import recognize
from src.phase53.markets import DIRECTIONS, MARKET_DEFINITIONS, PERIODS, market_support
from src.phase53.parser import Resolver, SPORTS, local_hint, parse_text
from src.phase53.pricing import quote_potential, quote_stake
from src.phase53.prediction_market import quote_market_position, quote_market_proceeds
from src.phase53.research import research_matches
from src.phase53.store import cents, decimal_value, dollars, manual_return_cents
from src.phase5.store import AnalysisStore


@st.cache_resource(max_entries=3, show_spinner=False)
def _resolver(zone, marks):
    from src.phase1.storage import ParquetView

    return Resolver.from_view(ParquetView([Path(mark) for mark in marks]), zone=zone)


def _parse(data, snapshot, text, zone, sport, day):
    marks = tuple(str(path) for path in data.view.commits if any(
        (path / f"{name}.parquet").is_file() for name in ("games", "players", "rosters")))
    return parse_text(text, _resolver(str(zone), marks), now=data.now, platform_profiles=snapshot["platforms"],
                      sport=sport, event_date=day)


def _options(container, title, options, default, key, formatter=str):
    return container.selectbox(title, options, index=options.index(default) if default in options else 0,
                               format_func=formatter, key=key)


def _record_text(wager):
    lines = []
    for row in wager["legs"]:
        if row.get("label"):
            lines.append(row["label"])
        else:
            from src.phase53.markets import condition_text

            lines.append(condition_text(row))
    return "\n".join(lines)


def _price_text(wager):
    return (wager.get("odds") or (wager["multiplier"] + "x" if wager.get("multiplier") else "")) if wager else ""


def _wager_date(today, wager, placed, key):
    yesterday = today - timedelta(days=1)
    original = (wager or {}).get("wager_date")
    day = date.fromisoformat(original) if original else placed.date()
    if not wager and (selected := st.query_params.get("day")):
        try:
            preferred = date.fromisoformat(selected)
        except ValueError:
            pass
        else:
            if preferred <= today:
                day = preferred
    choices = ("Today", "Yesterday", "Custom Date")
    choice = st.radio("Wager date", choices, horizontal=True, index=0 if day == today else 1 if day == yesterday else 2,
                      key=key + "-date-choice")
    if choice == "Custom Date":
        return st.date_input("Custom wager date", day, max_value=today, key=key + "-date") or day
    return today if choice == "Today" else yesterday


def _conditions_resolved(row):
    if row.get("sport", "NBA") != "NBA":
        return market_support(row)["automatically_settleable"]
    subject = MARKET_DEFINITIONS[row["market"]].subject
    return bool(row.get("game_id") and {"player": row.get("player_id"), "team": row.get("team_id"),
                                       "game": True, "manual": False}[subject])


def _manual_selection(entry, token):
    from src.phase53.markets import condition_text

    original = entry["leg"]
    unresolved = bool(entry.get("issues")) or not _conditions_resolved(original)
    with st.expander(f'{sport_name(original.get("sport", "NBA"))} · {condition_text(original)}', expanded=unresolved):
        if entry.get("issues"):
            st.caption(" ".join(entry["issues"]))
        row = original.copy()
        sports = list(dict.fromkeys(item.upper() for item in SPORTS))
        current_sport = str(row.get("sport", "NBA")).upper()
        sport = _options(st, "Selection sport", sports, current_sport, token + "-sport", sport_name)
        if sport != current_sport:
            row = {key: value for key, value in row.items() if key not in {
                "game_id", "event_id", "provider_event_id", "tipoff_at", "team_id", "player_id", "opponent_team_id", "league"}}
        row["sport"] = sport
        choices = entry.get("subjects", ())
        game_ids = {item["game_id"]: item for item in entry.get("games", ())}
        if sport != "NBA" or sport != current_sport:
            choices, game_ids = (), {}
        subject = MARKET_DEFINITIONS[row["market"]].subject
        col, side = st.columns(2)
        selected_subject = None
        if subject in {"player", "team"} and len(choices) > 1:
            options = {key: choice for choice in choices if (key := choice.get("player_id") or choice.get("team_id"))}
            active = row.get("player_id") or row.get("team_id")
            candidate = _options(col, "Player or team", [None, *options], active, token + "-subject",
                                 lambda key: (options[key].get("player_name") or options[key].get("name")) if key else "Choose a match")
            if candidate:
                selected_subject = options[candidate]
                row.update({key: value for key, value in selected_subject.items()
                            if key in {"player_id", "player_name", "team", "team_id"}})
        if selected_subject:
            game_ids = {key: item for key, item in game_ids.items() if selected_subject in item.get("subjects", ())}
        if len(game_ids) > 1 or game_ids and row.get("game_id") not in game_ids:
            chosen = _options(side, "Game", [None, *game_ids], row.get("game_id"), token + "-game",
                              lambda gid: f'{game_ids[gid]["away"]} at {game_ids[gid]["home"]} · {game_ids[gid]["event_date"]}'
                              if gid else "Choose a game")
            if chosen:
                row.update({key: game_ids[chosen][key] for key in ("game_id", "tipoff_at", "event_date")})
            else:
                row.update(game_id=None, tipoff_at=None)
        if len(game_ids) > 1 and st.button("Suggest a match locally", key=token + "-hint"):
            hint = local_hint(entry)
            st.caption(hint or "No clear local match. Use the details on your ticket.")

        a, b, c, d = st.columns((1.4, 1, 1, .7))
        row["market"] = _options(a, "Market", list(MARKET_DEFINITIONS), row["market"], token + "-market", market_name)
        row["period"] = _options(b, "Period", list(PERIODS), row["period"], token + "-period", PERIODS.get)
        row["operator"] = _options(c, "Direction", list(DIRECTIONS), row["operator"], token + "-operator", DIRECTIONS.get)
        row["threshold"] = d.text_input("Line", row["threshold"], key=token + "-threshold")
        if sport in {"NFL", "NCAAF", "SOCCER", "TENNIS"}:
            x, y = st.columns(2)
            if MARKET_DEFINITIONS[row["market"]].subject == "player" or sport == "TENNIS":
                row["player_name"] = x.text_input("Player", row.get("player_name") or "", key=token + "-external-player").strip()
            else:
                row["team"] = x.text_input("Team", row.get("team") or "", key=token + "-external-team").strip()
            row["opponent_name"] = y.text_input("Opponent", row.get("opponent_name") or row.get("opponent") or "",
                                                key=token + "-external-opponent").strip()
            z, a, b = st.columns(3)
            day = row.get("event_date")
            entered = z.date_input("Game or match date", date.fromisoformat(str(day)) if day else None,
                                   key=token + "-external-date")
            row["event_date"] = entered.isoformat() if entered else None
            row["league"] = a.text_input("Competition (optional)", row.get("league") or "", key=token + "-external-league").strip()
            row["event_id"] = b.text_input("Provider event ID (optional)", row.get("event_id") or row.get("provider_event_id") or "",
                                          key=token + "-external-id").strip()
        if row["market"] == "moneyline" and row["period"] != "full_game":
            row["tie_rule"] = _options(st, "If the period ties", [None, "push", "loss"], row.get("tie_rule"),
                                      token + "-tie", lambda item: label(item, "Unspecified on ticket"))
        if row["market"] == "fantasy_score":
            weights = st.text_input("Fantasy scoring weights", json.dumps(row.get("scoring_profile") or {}), key=token + "-weights")
            try:
                row["scoring_profile"] = json.loads(weights)
            except json.JSONDecodeError:
                st.error("Enter the scoring weights as a valid JSON object.")
                return row, False
        needs_date = entry.get("issues") == ["Add an event date or ESPN event ID to track this selection automatically."]
        row["manual"] = st.checkbox("Verify this selection manually", bool(row.get("manual")) and not needs_date,
                                    key=token + "-manual")
        usable = _conditions_resolved(row) or row["manual"]
        if not usable:
            st.caption("Confirm the event details or mark this selection for manual verification.")
        return row, usable


def _slip_import():
    with st.popover("Import Bet Slip"):
        upload = st.file_uploader("Screenshot", type=("png", "jpg", "jpeg", "webp"), key="bt-ocr-file")
        if upload is not None and st.button("Read screenshot", key="bt-read-slip"):
            try:
                result = recognize(upload.getvalue())
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state["bt-redesign-ocr"] = result
        return st.session_state.get("bt-redesign-ocr")


def _quote_receipt(expression, stake, unit, price_input, potential_input):
    amount = quote_stake(stake, unit_size=unit, stake_format=expression)
    price = price_input.strip() if price_input else None
    receipts = quote_potential(amount["dollars"], price=price, price_format="auto", potential_total=potential_input or None)
    return amount, receipts


def _quote_display(amount, quote):
    stake = money(amount["dollars"] * 100)
    equivalents = ""
    if quote["decimal"] is not None:
        precision = "≈" if not quote.get("american_exact", True) else ""
        american = f'{quote["american"]:+d}' if quote["american"] is not None else "—"
        equivalents = f'{precision}{american} American · {quote["decimal"]:.3f} Decimal · {quote["multiplier"]:.3f}×'
    values = [("Stake", stake, f'{amount["units"]:.2f}u'),
              ("Potential total payout", money(quote["potential_total"] * 100) if quote["potential_total"] is not None else "—",
               "Manual amount" if quote["manual_payout"] else ""),
              ("Potential net profit", money(quote["potential_profit"] * 100, sign=True)
               if quote["potential_profit"] is not None else "—", "")]
    st.html(f'<div class="bt-quote">' + "".join(f'<div><span>{name}</span><strong>{escape(value)}</strong>'
            f'<small>{escape(note)}</small></div>' for name, value, note in values) +
            (f'<p>{escape(equivalents)}</p>' if equivalents else "") + "</div>")


def _resolved_review(data, snapshot, text, zone, sport, event, wager):
    if (wager and text.strip() == _record_text(wager).strip()
            and (event.isoformat() if event else None) == wager.get("event_date")):
        return {"entries": [{"leg": leg} for leg in wager["legs"]], "kind": wager["kind"],
                "sport": wager["sport"], "warnings": [], "event_date": wager.get("event_date")}
    return _parse(data, snapshot, text, zone, sport, event)


def entry(data, store, snapshot, zone, *, wager=None):
    position_mode = (wager.get("kind") == "prediction_market" if wager else st.query_params.get("record") == "market")
    if not wager:
        modes = (link("Sports bet", tab="quick", styling="bt-switch-active" if not position_mode else "", current=not position_mode)
                 + link("Prediction market", tab="quick", record="market", styling="bt-switch-active" if position_mode else "",
                        current=position_mode))
        st.html(f'<div class="bt-entry-modes bt-switch" aria-label="Record type">{modes}</div>')
    if position_mode:
        _position_entry(data, store, snapshot, zone, wager=wager)
        return
    st.subheader("Edit ticket" if wager else "Quick Add")
    if not wager:
        imported = _slip_import()
    else:
        imported = None
    if imported and store.import_exists(imported["fingerprint"]):
        st.warning("This screenshot already has a recorded ticket.")
        imported = None
    elif imported and imported.get("text"):
        st.caption("Screenshot text is ready to review.")
    elif imported:
        st.caption(imported["warning"])
    token = f'bt-edit-{wager["id"]}' if wager else "bt-add"
    if imported:
        token += "-" + imported["fingerprint"][:12]
    names = {row["id"]: row["name"] for row in snapshot["platforms"] if row["kind"] != "prediction_market"}
    old_unit = dollars(wager["unit_cents"] if wager else snapshot["settings"]["unit_cents"])
    now = data.now.tz_convert(zone)
    placed = datetime.fromisoformat(wager["placed_at"]).astimezone(zone) if wager else now
    initial_sport = wager["sport"] if wager else "NBA"
    initial_sport = next((sport for sport in SPORTS if sport.upper() == initial_sport), "NBA")
    with st.container(key="bt-entry-panel", border=True):
        text = st.text_area("Quick Add Bet", value=_record_text(wager) if wager else (imported or {}).get("text", ""),
                            placeholder="NBA: Wemby over 24.5 points\nNFL: Chiefs moneyline on 2026-12-20", height=112,
                            key=token + "-text")
        a, b, c = st.columns((1.2, 1, 1.30), vertical_alignment="top")
        preference = wager.get("platform") if wager else None
        platform = _options(a, "Platform", [None, *names], preference, token + "-platform",
                            lambda item: names.get(item, "Choose platform"))
        stake = b.text_input("Stake", str(dollars(wager["stake_cents"])) if wager else "",
                             placeholder="25.00", key=token + "-stake")
        denom = b.radio("Stake in", ("dollars", "units"), horizontal=True, format_func=str.capitalize, key=token + "-denom")
        price = c.text_input("Odds or multiplier", _price_text(wager), placeholder="+150, 2.50 or 2.5x", key=token + "-odds")
        initial_return = wager.get("potential_total_cents") if wager else None
        override = c.text_input("Potential payout override",
                                str(dollars(initial_return)) if initial_return is not None else "",
                                placeholder="Optional total return", key=token + "-override")
        if stake.strip():
            try:
                amount, quote = _quote_receipt(denom, stake, old_unit, price, override)
                _quote_display(amount, quote)
            except ValueError as error:
                st.caption(str(error))
        day = _wager_date(now.date(), wager, placed, token)
        with st.expander("Date and sport"):
            x, y = st.columns(2)
            hour = x.time_input("Placement time", placed.time().replace(second=0, microsecond=0), key=token + "-time")
            previous_event = (wager or {}).get("event_date")
            event = y.date_input("Default event date (optional)", value=date.fromisoformat(previous_event) if previous_event else None,
                                 key=token + "-event-date")
            sport = _options(st, "Default sport for unlabeled selections", list(SPORTS), initial_sport, token + "-sport")
        event = event or (day if not wager and day < now.date() else None)
        reviewed = st.button("Review bet", type="primary", key=token + "-review")
        if reviewed:
            try:
                if not text.strip():
                    raise ValueError("Enter at least one selection.")
                parsed = _resolved_review(data, snapshot, text, zone, sport, event, wager)
                st.session_state[token + "-draft"] = {"parsed": parsed, "text": text, "sport": sport, "event": event,
                                                       "review_id": st.session_state.get(token + "-revision", 0) + 1}
                st.session_state[token + "-revision"] = st.session_state[token + "-draft"]["review_id"]
            except ValueError as error:
                st.error(str(error))
    receipt = st.session_state.get(token + "-draft")
    if not receipt or text != receipt["text"] or sport != receipt["sport"] or event != receipt["event"]:
        return
    parsed = receipt["parsed"]
    if not parsed["entries"]:
        st.info("No selections were recognized. Edit the text to continue.")
        return
    now_platform = platform or parsed.get("platform") or (wager or {}).get("platform")
    actual_denom = denom if stake.strip() else ("units" if parsed.get("stake_units") is not None else "dollars")
    now_stake = stake.strip() or parsed.get("stake") or parsed.get("stake_units")
    now_price = price.strip() or parsed.get("odds") or (str(parsed["multiplier"]) + "x" if parsed.get("multiplier") else "")
    now_potential = override.strip() or parsed.get("potential_total")
    profile = next((row for row in snapshot["platforms"] if row["id"] == now_platform), {})
    default_kind = ("pickem" if profile.get("kind") == "pickem" else "single" if len(parsed["entries"]) == 1 else "parlay")
    identifier = token + f'-review-{receipt["review_id"]}'
    with st.container(key="bt-review-panel", border=True):
        st.markdown("#### Review ticket")
        for warning in parsed.get("warnings", ()):
            st.caption(warning)
        st.caption(f'{names[now_platform]} · {label(wager["kind"] if wager else default_kind)}'
                   if now_platform in names else "Choose a sportsbook or pick’em platform above.")
        try:
            amount, quote = _quote_receipt(actual_denom, now_stake, old_unit, now_price, now_potential)
        except ValueError as error:
            st.error(str(error))
            amount, quote = {}, {}
        extracted_pricing = (not stake.strip() or (bool(now_price) and not price.strip())
                             or (now_potential is not None and not override.strip()))
        if amount and amount["dollars"] is not None and extracted_pricing:
            _quote_display(amount, quote)
        if parsed.get("actual_return") is not None:
            st.caption(f'The slip states {parsed["actual_return"]} returned. Confirm this under the ticket after saving.')
        original_terms = (wager or {}).get("payout_terms") or {}
        legs, ready = [], True
        for i, item in enumerate(parsed["entries"]):
            leg, usable = _manual_selection(item, f"{identifier}-{i}")
            legs.append(leg)
            ready &= usable
        with st.expander("Recorded ticket terms"):
            kind = _options(st, "Ticket type", ["single", "parlay", "pickem"],
                            (wager or {}).get("kind", default_kind), identifier + "-kind", label)
            confirmed = st.checkbox("I verified the platform payout terms", bool(original_terms.get("confirmed")),
                                    key=identifier + "-verified-price")
            terms = {"confirmed": True} if confirmed else None
            if confirmed and kind == "single":
                terms["push_returns_stake"] = st.checkbox("A push returns the stake", bool(original_terms.get("push_returns_stake")),
                                                          key=identifier + "-push")
                terms["void_returns_stake"] = st.checkbox("A void returns the stake", bool(original_terms.get("void_returns_stake")),
                                                          key=identifier + "-void")
            if confirmed and kind == "pickem":
                terms["all_or_nothing"] = st.checkbox("All selections must win", bool(original_terms.get("all_or_nothing")),
                                                      key=identifier + "-all")
                table = st.text_input("Return multipliers by number of wins", json.dumps(original_terms.get("returns_by_hits") or {}),
                                      key=identifier + "-tiers")
                try:
                    terms["returns_by_hits"] = json.loads(table)
                except json.JSONDecodeError:
                    ready = False
                    st.error("Use a JSON object containing the confirmed multipliers.")
            note = st.text_input("Private note", (wager or {}).get("note", ""), key=identifier + "-note")
        if st.button("Save changes" if wager else "Save bet", type="primary", key=identifier + "-save"):
            try:
                if not (now_platform in names and amount and amount["dollars"] and ready):
                    raise ValueError("Confirm the platform, stake, and each selection before saving.")
                placed_at = (wager["placed_at"] if wager and day == placed.date()
                             and hour == placed.time().replace(second=0, microsecond=0) else datetime.combine(day, hour, tzinfo=zone))
                # Persist the entered price format so cash settlement can use the original terms.
                mode = quote.get("price_format")
                odds = (f'{quote["american"]:+d}' if mode == "american" else
                        str(quote["decimal"]) if mode == "decimal" else None)
                multiplier = str(quote["multiplier"]) if mode == "multiplier" else None
                saved = store.save_wager({"platform": now_platform, "sport": parsed["sport"], "kind": kind,
                                         "stake": amount["dollars"], "legs": legs, "placed_at": placed_at,
                                         "wager_date": day,
                                         "event_date": parsed.get("event_date"), "odds": odds, "multiplier": multiplier,
                                         "payout_terms": terms, "potential_total": now_potential, "note": note,
                                         "import_hash": (imported or {}).get("fingerprint")},
                                        wager_id=wager["id"] if wager else None)
            except (ValueError, KeyError, TypeError) as error:
                st.error(str(error))
            else:
                st.session_state.pop(token + "-draft", None)
                st.session_state.pop("bt-redesign-ocr", None)
                st.session_state["bt-message"] = "Ticket saved."
                st.query_params.from_dict({"view": "bet-tracker", "tab": "history", "ticket": saved["id"]})
                st.rerun()


def ticket(data, store, snapshot, zone, wager):
    identity = wager["id"]
    action = st.query_params.get("action")
    if action == "edit":
        entry(data, store, snapshot, zone, wager=wager)
        return
    header = (link("‹ All bets", styling="bt-back", tab="history") + '<nav>' + link(
        "Edit ticket", styling="bt-secondary", tab="history", ticket=identity, action="edit") + '</nav>')
    st.html(f'<div class="bt-detail-actions">{header}</div>')
    if action == "settle":
        _settlement_form(data, store, zone, wager)
    st.html(wager_card(data, wager, zone, ticket_link=False))
    _calendar_date_form(store, wager, zone)
    if action != "settle":
        _settlement_form(data, store, zone, wager)
    with st.expander("AI research and record details"):
        if existing := wager.get("research_link"):
            st.caption(f'{existing["matched_legs"]} linked selections')
            if st.button("Remove research link", key=f"bt-unlink-{identity}"):
                store.set_research_link(identity, None)
                st.rerun()
        state = f"bt-research-{identity}"
        if st.button("Find matching paper forecasts", key=f"bt-find-{identity}"):
            st.session_state[state] = research_matches(AnalysisStore(data.root, data.service.environment), wager)
        if state in st.session_state:
            matches = st.session_state[state]
            if matches:
                choice = st.selectbox("Paper forecast", matches,
                                      format_func=lambda row: f'{row["title"]} · {row["matched_legs"]} matching · {pct(row["probability"])}')
                if st.button("Link forecast", key=f"bt-link-{identity}"):
                    store.set_research_link(identity, choice)
                    st.rerun()
            else:
                st.caption("No exact selection matches.")
        st.json(store.evaluation_history(identity), expanded=False)
        agree = st.checkbox("Remove this ticket and its financial effects", key=f"bt-remove-approve-{identity}")
        if st.button("Delete ticket", disabled=not agree, key=f"bt-remove-{identity}"):
            store.delete_wager(identity)
            st.query_params.from_dict({"view": "bet-tracker", "tab": "history"})
            st.rerun()


def _calendar_date_form(store, wager, zone):
    identity = wager["id"]
    override = wager.get("calendar_date")
    current = calendar_day(wager, zone)
    scheduled = event_day(wager, zone)
    with st.expander("Calendar date"):
        st.caption(f'Calendar date {current:%b %d, %Y} · Event date or wager-date fallback {scheduled:%b %d, %Y}')
        if wager.get("wager_date"):
            st.caption(f'Wager date {date.fromisoformat(wager["wager_date"]):%b %d, %Y}')
        if wager.get("entered_at"):
            st.caption(f'Entered {time_label(wager["entered_at"], zone, full=True)}')
        if (settlement := wager.get("payment") or wager.get("manual_settlement")):
            st.caption(f'Settled {time_label(settlement["settled_at"], zone, full=True)}')
        with st.form(f"bt-{identity}-calendar-date", border=False):
            selected = st.date_input("Calendar date override", value=date.fromisoformat(override) if override else None,
                                     key=f"bt-{identity}-calendar-{override}")
            a, b = st.columns(2)
            save = a.form_submit_button("Save calendar date")
            reset = b.form_submit_button("Use event date", disabled=not override)
        if save or reset:
            try:
                store.set_calendar_date(identity, None if reset else selected)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state["bt-message"] = "Calendar date updated."
                st.rerun()


def bankroll(data, store, snapshot, zone):
    st.subheader("Bankroll settings")
    seed, prefs = snapshot.get("bankroll") or {}, snapshot["settings"]
    x, y = st.columns(2)
    with x.form("bt-opening", border=True):
        total = st.text_input("Opening bankroll", str(dollars(seed.get("starting_cents", 0))))
        default_day = datetime.fromisoformat(seed["opened_at"]).astimezone(zone).date() if seed else data.now.tz_convert(zone).date()
        day = st.date_input("Opening date", default_day)
        if st.form_submit_button("Save opening balance"):
            try:
                # Keeping the same date also preserves the precise original opening timestamp.
                effective = seed["opened_at"] if seed and day == default_day else datetime.combine(day, datetime.min.time(), tzinfo=zone)
                store.set_opening_balance(total, opened_at=effective)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
    with y.form("bt-unit", border=True):
        amount = st.text_input("Unit size", str(dollars(prefs["unit_cents"])))
        st.caption("Your new unit applies to future tickets.")
        if st.form_submit_button("Save unit size"):
            try:
                store.configure(unit=amount)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
    st.markdown("#### Cash activity")
    codes = {"deposit": "Deposit", "withdrawal": "Withdrawal", "cash_bonus": "Cash bonus",
             "promo_credit": "Promo credit", "promo_debit": "Promo adjustment"}
    with st.form("bt-cash", border=False):
        x, y, z = st.columns(3)
        flow = x.selectbox("Type", list(codes), format_func=codes.get)
        value = y.text_input("Amount")
        date_value = z.date_input("Date", data.now.tz_convert(zone).date())
        if st.form_submit_button("Record cash activity"):
            try:
                store.cash_transaction(flow, amount=value, at=datetime.combine(date_value, datetime.min.time(), tzinfo=zone))
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
    movements = [row for row in snapshot["transactions"] if row["kind"] != "transfer"]
    if movements:
        st.dataframe([{"Type": codes.get(row["kind"], label(row["kind"])), "Amount": money(row["amount_cents"]),
                       "Date": time_label(row["at"], zone, full=True)}
                      for row in movements], hide_index=True, width="stretch")
        with st.popover("Correct a cash entry"):
            by_id = {row["id"]: row for row in movements}
            selected = st.selectbox("Recorded entry", list(by_id), format_func=lambda key: (
                f'{codes.get(by_id[key]["kind"], label(by_id[key]["kind"]))} · {money(by_id[key]["amount_cents"])} · '
                f'{time_label(by_id[key]["at"], zone, full=True)}'))
            confirm = st.checkbox("Remove the selected entry from the bankroll")
            if st.button("Remove cash entry", disabled=not confirm):
                store.delete_transaction(selected)
                st.rerun()
    with st.expander("Tracker preferences"):
        with st.form("bt-tracker-preferences", border=False):
            tz = st.text_input("Time zone", value=prefs["zone"])
            existing = prefs["spending_limit_cents"]
            limit = st.text_input("Exposure limit", str(dollars(existing)) if existing else "")
            if st.form_submit_button("Save tracker preferences"):
                try:
                    store.configure(zone=tz, spending_limit=limit or None, clear_limit=not limit)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.rerun()
        with st.form("bt-label", border=False):
            name = st.text_input("New platform label")
            record_type = st.selectbox("Default ticket type", ("sportsbook", "pickem", "prediction_market"),
                                       format_func=lambda item: {"pickem": "Pick’em", "sportsbook": "Sportsbook",
                                                                 "prediction_market": "Prediction market"}[item])
            if st.form_submit_button("Add platform label"):
                try:
                    store.save_platform(name, record_type)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.rerun()


def _position_entry(data, store, snapshot, zone, *, wager=None):
    position = (wager or {}).get("market_position") or {}
    platforms = {row["id"]: row["name"] for row in snapshot["platforms"] if row["kind"] == "prediction_market"}
    identity = (wager or {}).get("id", "new")
    key = f"bt-position-{identity}"
    current = data.now.tz_convert(zone)
    placed = datetime.fromisoformat(wager["placed_at"]).astimezone(zone) if wager else current
    st.subheader("Edit position" if wager else "Record a prediction-market position")
    with st.container(key="bt-entry-panel", border=True):
        a, b = st.columns((1, 2))
        platform = _options(a, "Platform", [None, *platforms], (wager or {}).get("platform"), key + "-platform",
                            lambda item: platforms.get(item, "Choose platform"))
        title = b.text_input("Market question", position.get("title", ""), placeholder="Enter the question as shown on the contract",
                             key=key + "-title")
        x, y, z = st.columns(3)
        side = x.radio("Position", ("yes", "no"), horizontal=True, index=int(position.get("side") == "no"),
                       format_func=str.capitalize, key=key + "-side")
        price = y.text_input("Entry price per share", position.get("entry_price", ""), placeholder="0.64 or 64¢", key=key + "-price")
        shares = z.text_input("Number of shares", position.get("quantity", ""), placeholder="25", key=key + "-shares")
        all_in = position.get("total_cost_cents")
        inherited_cost = str(dollars(all_in)) if all_in is not None and all_in != cents(
            Decimal(position["entry_price"]) * Decimal(position["quantity"])) else ""
        a, b = st.columns(2)
        costs = a.text_input("Actual total cost (optional)", inherited_cost, placeholder="Include any purchase fees", key=key + "-cost")
        reference = b.text_input("Market reference (optional)", position.get("market_reference") or "", key=key + "-ref")
        if price.strip() and shares.strip():
            try:
                quote = quote_market_position(price, shares, total_cost=costs or None)
                st.caption(f'Total cost {money(quote["total_cost"] * 100)}')
            except ValueError as error:
                st.caption(str(error))
        day = _wager_date(current.date(), wager, placed, key)
        with st.expander("Position details"):
            a, b = st.columns(2)
            clock = a.time_input("Purchase time", placed.time().replace(second=0, microsecond=0), key=key + "-time")
            prior_event = (wager or {}).get("event_date")
            event = b.date_input("Event date (optional)", value=date.fromisoformat(prior_event) if prior_event else None,
                                 key=key + "-event-date")
            note = st.text_input("Private note", (wager or {}).get("note", ""), key=key + "-note")
        if st.button("Save position", type="primary", key=key + "-save"):
            try:
                effective = (wager["placed_at"] if wager and day == placed.date()
                             and clock == placed.time().replace(second=0, microsecond=0) else
                             datetime.combine(day, clock, tzinfo=zone))
                saved = store.save_market_position({"platform": platform, "title": title, "side": side,
                                                   "entry_price": price, "quantity": shares, "total_cost": costs or None,
                                                   "market_reference": reference, "placed_at": effective, "wager_date": day,
                                                   "event_date": event, "note": note},
                                                  wager_id=wager["id"] if wager else None)
            except (ValueError, KeyError, TypeError) as error:
                st.error(str(error))
            else:
                st.session_state["bt-message"] = "Position saved."
                st.query_params.from_dict({"view": "bet-tracker", "tab": "history", "ticket": saved["id"]})
                st.rerun()


def _return_amount(total, status, payment, position, redeemed, split):
    if position:
        amount = quote_market_proceeds(position["side"], position["quantity"], resolved_side=redeemed,
                                       redemption_price=split or None, actual_proceeds=total.strip() or None)
    else:
        amount = dollars(cents(total)) if total.strip() else None
    default = manual_return_cents(status, payment) if amount is None else None
    return dollars(default) if default is not None else amount


def _settlement_saved(wager, status, amount, effective, method, results):
    if not wager:
        return False
    at = timestamp(effective).floor("us")
    if status:
        manual = wager.get("manual_settlement") or {}
        if (manual.get("status") != status or manual.get("method") != method
                or timestamp(manual["settled_at"]) != at):
            return False
    if amount is not None:
        payment = wager.get("payment") or {}
        if (payment.get("automatic") != 0 or payment.get("amount_cents") != cents(amount)
                or payment.get("status") != status or timestamp(payment["settled_at"]) != at):
            return False
    saved_legs = (wager.get("evaluation") or {}).get("legs", ())
    for index, result in enumerate(results):
        if not result:
            continue
        saved = saved_legs[index] if index < len(saved_legs) else {}
        actual = result["actual_value"]
        value = decimal_value(actual) if actual is not None and str(actual).strip() else None
        if saved.get("source") != "user_reported_manual_condition" or saved.get("status") != result["status"]:
            return False
        recorded = saved.get("actual_value")
        if (decimal_value(recorded) if recorded is not None else None) != value:
            return False
    return True


def _settlement_form(data, store, zone, wager):
    from src.phase53.markets import condition_text

    identity = wager["id"]
    payment = wager.get("payment") or {}
    manual = wager.get("manual_settlement") or {}
    position = wager.get("market_position")
    current = data.now.tz_convert(zone)
    paid_at = manual.get("settled_at") or payment.get("settled_at")
    when = datetime.fromisoformat(paid_at).astimezone(zone) if paid_at else current
    with st.container(key="bt-return-panel", border=True):
        st.markdown("#### Settle Bet")
        method, redeemed, split = None, None, ""
        if position:
            a, b = st.columns(2)
            method = a.radio("Close position by", ("resolution", "sale"), horizontal=True,
                             index=int(manual.get("method") == "sale"), format_func=str.capitalize, key=f"bt-{identity}-method")
            if method == "resolution":
                basis = b.selectbox("Payout basis", ("Enter actual proceeds", "Confirmed Yes", "Confirmed No", "Split redemption"),
                                    key=f"bt-{identity}-basis")
                if basis in {"Confirmed Yes", "Confirmed No"}:
                    redeemed = "yes" if basis.endswith("Yes") else "no"
                elif basis == "Split redemption":
                    split = st.text_input("Verified payout per held share", key=f"bt-{identity}-split", placeholder="0.40")
        a, b, c = st.columns((1.2, 1, 1))
        amount_title = "Actual proceeds" if position else "Total returned"
        day = b.date_input("Settlement date", value=when.date(), key=f"bt-{identity}-settled")
        outcomes = [None, "won", "lost", "void", "cashed_out", "push", "manually_settled", "corrected"]
        status = _options(c, "Overall result", outcomes, wager.get("manual_status"), f"bt-{identity}-state",
                          lambda item: label(item, "Infer from return or leave as is"))
        placeholder = str(dollars(manual_return_cents(status, payment))) if status == "lost" else ""
        total = a.text_input(amount_title, placeholder=placeholder, key=f"bt-{identity}-return")
        amount = None
        try:
            amount = _return_amount(total, status, payment, position, redeemed, split)
        except ValueError as error:
            st.caption(str(error))
        if amount is not None:
            net = cents(amount) - wager["stake_cents"]
            st.caption(f'{money(net, sign=True)} net · {units(Decimal(net) / wager["unit_cents"])}')
            if position:
                st.caption(f'Proceeds {money(cents(amount))}')
        if payment and payment.get("automatic"):
            st.caption(f'Current automated estimate {money(payment["amount_cents"])}. Enter the return shown by the platform to confirm it.')
        elif payment:
            st.caption(f'Current recorded return {money(payment["amount_cents"])}.')
        recorded = (wager.get("evaluation") or {}).get("legs", ())
        results = []
        if wager["legs"]:
            with st.expander("Grade individual selections", expanded=st.query_params.get("action") == "settle"):
                definitions = [None, "won", "lost", "push", "void"]
                for index, leg in enumerate(wager["legs"]):
                    a, b = st.columns((2, 1))
                    outcome = _options(a, condition_text(leg), definitions, None, f"bt-{identity}-leg-{index}",
                                       lambda item: label(item, "Keep current grade"))
                    observed = recorded[index] if index < len(recorded) else {}
                    original = observed.get("actual_value")
                    actual = b.text_input("Actual value", key=f"bt-{identity}-actual-{index}",
                                          placeholder=str(original) if original is not None else "Optional")
                    result = {"status": outcome, "actual_value": actual or original} if outcome else None
                    results.append(result)
        if st.button("Settle Bet", type="primary", key=f"bt-{identity}-return-save"):
            try:
                amount = _return_amount(total, status, payment, position, redeemed, split)
                if amount is not None and status is None:
                    returned = cents(amount)
                    stake = wager["stake_cents"]
                    if position and method == "sale":
                        status = "cashed_out"
                    elif position and redeemed:
                        status = "won" if position["side"] == redeemed else "lost"
                    elif position and split:
                        status = "manually_settled"
                    else:
                        status = ("lost" if returned == 0 else "won" if returned > stake else
                                  "push" if returned == stake else "manually_settled")
                if position and status is None and method == "sale":
                    status = "cashed_out"
                if not (status or amount is not None or any(results)):
                    raise ValueError("Enter an overall result, an actual return, or an individual leg result.")
                effective = when if day == when.date() else datetime.combine(day, when.time(), tzinfo=zone)
                store.settle_manually(identity, status=status, amount=amount, settled_at=effective,
                                      leg_results=results if any(results) else None, method=method,
                                      expected_record_revision=wager["record_revision"])
                saved = _settlement_saved(store.wager(identity), status, amount, effective, method, results)
            except ValueError as error:
                st.error(str(error))
            except SQLiteError:
                st.error("Could not verify the settlement in the tracker database. Reload the slip before retrying.")
            else:
                if saved:
                    if status:
                        st.session_state["bt-message"] = ("Bet settled." if amount is not None else
                                                          "Outcome saved. Enter the actual return when it is available.")
                        st.query_params.from_dict({"view": "bet-tracker", "tab": "history"})
                    else:
                        st.session_state["bt-message"] = "Selection grades saved."
                    st.rerun()
                st.error("Could not verify the settlement in the tracker database. Reload the slip before retrying.")
