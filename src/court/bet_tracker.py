"""Local personal recordkeeping UI for previously placed wagers."""
import calendar
from contextlib import nullcontext
from datetime import date, datetime
from decimal import Decimal
from html import escape
import json
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.court.components import initials, label, pct, team_logo, time_label
from src.court.media import media_html
from src.phase53.analytics import calendar_summary, performance
from src.phase53.imports import csv_records, recognize
from src.phase53.markets import DIRECTIONS, MARKET_DEFINITIONS, PERIODS, condition_text, market_support
from src.phase53.parser import Resolver, SPORTS, local_hint, parse_text
from src.phase53.research import research_matches
from src.phase53.settlement import refresh_settlements
from src.phase53.store import BetStore, PAYMENT_STATES, dollars
from src.phase5.comparison import audit_predictions
from src.phase5.store import AnalysisStore


def money(value, *, sign=False):
    if value is None:
        return "—"
    amount = dollars(value) if isinstance(value, int) else Decimal(value) / 100
    prefix = "-" if amount < 0 else "+" if sign and amount > 0 else ""
    return f"{prefix}${abs(amount):,.2f}"


def units(value):
    return f"{value:+.2f}u" if value else "0.00u"


def tone(number):
    return "bt-positive" if number > 0 else "bt-negative" if number < 0 else "bt-zero"


def _tiles(*values):
    inner = "".join(f'<div class="bt-tile"><span>{escape(title)}</span>'
                    f'<strong class="{style}">{escape(str(value))}</strong></div>' for title, value, style in values)
    st.html(f'<div class="bt-dash">{inner}</div>')


def _link(text, **options):
    path = "?" + urlencode({"view": "bet-tracker", **options}, doseq=True)
    return f'<a href="{escape(path)}" target="_self">{escape(text)}</a>'


def _market_name(value):
    return MARKET_DEFINITIONS[value].label if value in MARKET_DEFINITIONS else label(value)


def _filters(snapshot, *, key, expandable=True):
    with st.expander("Filters") if expandable else nullcontext():
        a, b, c = st.columns(3)
        names = {platform["id"]: platform["name"] for platform in snapshot["platforms"]}
        platforms = a.multiselect("Platform", list(names), format_func=names.get, key=f"{key}-platform")
        sports = b.multiselect("Sport", sorted({row["sport"] for row in snapshot["wagers"]}), key=f"{key}-sport")
        markets = c.multiselect("Market", sorted({leg["market"] for row in snapshot["wagers"] for leg in row["legs"]}),
                                format_func=_market_name, key=f"{key}-market")
    return {"platform": platforms, "sport": sports, "market": markets}


def _cards(data, rows, zone):
    if not rows:
        st.caption("No records.")
    for row in rows:
        paid, evaluation = row.get("payment") or {}, row.get("evaluation") or {}
        result = paid.get("status") or evaluation.get("status") or "open"
        returned = paid.get("amount_cents")
        net = returned - row["stake_cents"] if returned is not None else None
        net_style = tone(net) if net is not None else "bt-pending"
        legs = []
        for i, leg in enumerate(row["legs"]):
            verdicts = evaluation.get("legs", [])
            observed = verdicts[i] if i < len(verdicts) else {}
            actual = observed.get("actual_value")
            subject = leg.get("player_name") or leg.get("team") or "Game selection"
            image = (media_html(data.settings, "player", leg["player_id"], subject, initials(subject))
                     if leg.get("player_id") else team_logo(data.settings, leg.get("team")))
            detail = " · ".join(filter(None, (
                time_label(leg.get("tipoff_at"), zone, full=True) if leg.get("tipoff_at") else leg.get("event_date"),
                f"Actual {actual}" if actual is not None else None,
                label(observed.get("status"), "Open" if market_support(leg)["automatically_settleable"]
                      else "Manual verification required"),
                label(observed.get("source"), "") if observed.get("source") else None,
            )))
            legs.append(f'<div class="bt-leg">{image}<div class="bt-leg-body">'
                        f'<strong>{escape(condition_text(leg))}</strong><span>{escape(detail)}</span></div></div>')
        pricing = row.get("odds") or (row["multiplier"] + "×" if row.get("multiplier") else "—")
        cash = (("Stake", money(row["stake_cents"]), ""), ("Odds / multiplier", pricing, ""),
                ("Total returned", money(returned), ""), ("Net result", money(net, sign=True), net_style))
        footer = "".join(f'<div>{escape(name)}<span class="{style}">{escape(value)}</span></div>'
                         for name, value, style in cash)
        when = time_label(row["placed_at"], zone, full=True)
        header = (f'<header><strong>{escape(row["platform_name"])}</strong>'
                  f'<small>{escape(when)} · {escape(label(row["kind"]))}</small>'
                  f'<span class="bt-record-status {net_style}">{escape(label(result))}</span></header>')
        st.html(f'<article class="bt-record">{header}<div class="bt-record-body">{"".join(legs)}</div>'
                f'<footer>{footer}</footer></article>')


def _calendar(data, snapshot, zone):
    today = data.now.tz_convert(zone).date()
    try:
        selected = date.fromisoformat(st.query_params.get("day", today.isoformat()))
    except ValueError:
        selected = today
    months = list(range(1, 13))
    years = sorted({today.year + offset for offset in range(-5, 3)} | {selected.year} |
                   {int(row["placed_at"][:4]) for row in snapshot["wagers"]})
    with st.expander("Calendar settings and filters"):
        a, b, c, d = st.columns((1, 1.25, 1, 1.5))
        displayed = a.selectbox("Calendar view", ("Month", "Year"))
        month = b.selectbox("Month", months, index=selected.month - 1, format_func=lambda item: calendar.month_name[item])
        year = c.selectbox("Year", years, index=years.index(selected.year))
        basis = d.selectbox("Group by", ("Settlement date", "Event date"))
        denomination = st.radio("Display", ("Dollars", "Units", "Both"), index=2, horizontal=True)
        filters = _filters(snapshot, key="bt-cal", expandable=False)
    report = calendar_summary(snapshot, year, month if displayed == "Month" else None, zone=zone,
                              filters=filters, date_basis="settlement" if basis == "Settlement date" else "event")
    total = report["total"]
    _tiles((f"{displayed} P&L", money(total["pnl_cents"], sign=True), tone(total["pnl_cents"])),
           ("Net units", units(total["pnl_units"]), tone(total["pnl_units"])),
           ("Settled ROI", pct(total["roi"]), ""), ("Settled / Pending", f'{total["settled"]} / {total["pending"]}', ""))
    options = {"tab": "calendar"}
    if displayed == "Year":
        cells = []
        for number in months:
            key = f"{year}-{number:02d}-01"
            entries = [item for iso, item in report["days"].items() if iso[:7] == key[:7]]
            net = sum(row["pnl_cents"] for row in entries)
            count = sum(row["settled"] for row in entries)
            count_pending = sum(row["pending"] for row in entries)
            href = "?" + urlencode({"view": "bet-tracker", "day": key, **options})
            metric = units(sum(row["pnl_units"] for row in entries)) if denomination == "Units" else money(net, sign=True)
            cells.append(f'<a class="bt-month bt-tile" href="{escape(href)}" target="_self">'
                         f'<span>{calendar.month_name[number]}</span><strong class="{tone(net)}">{metric if entries else "—"}</strong>'
                         f'<span>{count} settled · {count_pending} pending</span></a>')
        st.html(f'<div class="bt-year">{"".join(cells)}</div>')
        return
    prev_year, prev_month = (year - 1, 12) if month == 1 else (year, month - 1)
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    navigation = "".join((_link("← Previous", day=date(prev_year, prev_month, 1), **options),
                          _link("Today", day=today, **options), _link("Next →", day=date(next_year, next_month, 1), **options)))
    st.html(f'<div class="bt-calendar-bar"><div class="bt-calendar-title">'
            f'<h2>{calendar.month_name[month]} {year}</h2></div><div class="bt-calendar-nav">{navigation}</div></div>')
    cells = [f'<div class="bt-weekday"><span class="bt-desktop-weekday">{day}</span><span class="bt-mobile-weekday">'
             f'{day[:2]}</span></div>' for day in calendar.day_abbr]
    for week in calendar.Calendar().monthdatescalendar(year, month):
        for day in week:
            daily = report["days"].get(day.isoformat()) or {}
            settled, pending = daily.get("settled", 0), daily.get("pending", 0)
            net = daily.get("pnl_cents", 0)
            styling = tone(net) if settled else "bt-pending" if pending else ""
            styling += " bt-selected" if day == selected else ""
            styling += " bt-outside" if day.month != month else ""
            note = []
            if settled:
                pushes = daily["outcomes"].get("push", 0)
                note.append(f"{pushes} push" if pushes == settled == 1 else f"{settled} settled")
            if pending:
                note.append(f"{pending} pending")
            detail = " · ".join(note) or "No records"
            href = "?" + urlencode({"view": "bet-tracker", "day": day, **options})
            marked = '<span class="bt-today">Today</span>' if day == today else ""
            amount = money(net, sign=True) if settled else ""
            earning = units(daily["pnl_units"]) if settled else ""
            first = earning if denomination == "Units" else amount
            second = f'<span class="bt-unit">{earning}</span>' if earning and denomination == "Both" else ""
            empty = "" if daily else " bt-empty-note"
            cells.append(f'<a class="bt-day {styling}" href="{escape(href)}" target="_self" '
                         f'aria-label="{day.isoformat()} {escape(first)} {escape(detail)}"><div class="bt-day-top">'
                         f'<span class="bt-day-index">{day.day}</span>{marked}</div><span class="bt-money">{first}</span>'
                         f'{second}<span class="bt-day-note{empty}">{detail}</span></a>')
    st.html(f'<div class="bt-calendar">{"".join(cells)}</div>')
    chosen = selected if (selected.year, selected.month) == (year, month) else date(year, month, 1)
    st.subheader(chosen.strftime("%A, %B %d, %Y"))
    _cards(data, report["days"].get(chosen.isoformat(), {}).get("wagers", []), zone)


@st.cache_resource(max_entries=3, show_spinner=False)
def _resolver(root, zone, marks):
    from src.phase1.storage import ParquetView

    return Resolver.from_view(ParquetView([Path(mark) for mark in marks]), zone=zone)


def _draft(data, snapshot, text, zone, sport, day, *, fingerprint=None):
    marks = tuple(str(path) for path in data.view.commits if any(
        (path / f"{name}.parquet").is_file() for name in ("games", "players", "rosters")))
    resolver = _resolver(str(data.root), str(zone), marks)
    return parse_text(text, resolver, now=data.now, platform_profiles=snapshot["platforms"], sport=sport,
                      event_date=day) | {"import_hash": fingerprint}


def _option(container, title, choices, value, *, key, formatter=None):
    return container.selectbox(title, choices, index=choices.index(value) if value in choices else 0,
                               format_func=formatter or str, key=key)


def _confirmation(data, store, snapshot, draft, zone, *, wager=None):
    if not draft or not draft["entries"]:
        return
    names = {account["platform"]: account["name"] for account in snapshot["accounts"]}
    if not names:
        st.info("Open a platform account in Bankroll before saving a record.")
        return
    revision = str(st.session_state.get("bt-form-revision", 0))
    key = f"bt-confirm-{wager['id'] if wager else revision}"
    st.subheader("Confirm wager")
    for caution in draft.get("warnings", []):
        st.warning(caution)
    choices = [None, *names]
    one, two, three = st.columns(3)
    platform = _option(one, "Platform", choices, draft.get("platform"), key=key + "-platform",
                       formatter=lambda item: names.get(item, "Choose an account"))
    kind = _option(two, "Record type", ["single", "parlay", "pickem"], draft["kind"], key=key + "-kind", formatter=label)
    stake_kind = three.radio("Stake entered in", ("Dollars", "Units"), horizontal=True,
                             index=int(draft.get("stake_units") is not None), key=key + "-stake-kind")
    shown_stake = draft.get("stake_units") if stake_kind == "Units" else draft.get("stake")
    local = data.now.tz_convert(zone)
    placed = datetime.fromisoformat(wager["placed_at"]).astimezone(zone) if wager else local
    when, clock, amt = st.columns(3)
    day = when.date_input("Placed on", value=placed.date(), key=key + "-date")
    time = clock.time_input("Placement time", value=placed.time().replace(second=0, microsecond=0),
                            key=key + "-time")
    stake = amt.text_input("Recorded stake", value=str(shown_stake or ""), key=key + "-stake")
    if stake:
        try:
            unit_value = dollars(wager["unit_cents"] if wager else snapshot["settings"]["unit_cents"])
            cash_stake = Decimal(stake) * unit_value if stake_kind == "Units" else Decimal(stake)
            st.caption(f"${cash_stake:,.2f} · {cash_stake / unit_value:.2f}u")
        except ArithmeticError:
            pass
    left, right = st.columns(2)
    odds = left.text_input("Recorded odds", value=draft.get("odds") or "", key=key + "-odds")
    multiplier = right.text_input("Recorded payout multiplier", value=draft.get("multiplier") or "", key=key + "-multi")
    if recognized := draft.get("recognized_payout"):
        st.caption(f'Slip text · {recognized["label"]} ${recognized["amount"]}. Confirm the actual return after saving.')
    if recognized := draft.get("recognized_status"):
        st.caption(f'Slip text · {recognized}. Confirm the platform result after saving.')
    payload = []
    ready = True
    for i, item in enumerate(draft["entries"], 1):
        old = item["leg"]
        item_key = f"{key}-{i}"
        with st.expander(f'Selection {i} · {old.get("label") or condition_text(old)}', expanded=True):
            left, middle, right = st.columns(3)
            market = _option(left, "Market", list(MARKET_DEFINITIONS), old["market"],
                             key=item_key + "-market", formatter=_market_name)
            period = _option(middle, "Period", list(PERIODS), old["period"], key=item_key + "-period",
                             formatter=PERIODS.get)
            operator = _option(right, "Direction", list(DIRECTIONS), old["operator"],
                               key=item_key + "-operator", formatter=DIRECTIONS.get)
            a, b = st.columns((1, 2))
            threshold = a.text_input("Recorded line", old["threshold"], key=item_key + "-line")
            subjects = item.get("subjects", [])
            matched = (subjects[0] if len(subjects) == 1 else
                       b.selectbox("Matching person or team", [None, *subjects], key=item_key + "-subject",
                                   format_func=lambda row: (row.get("player_name") or row.get("name") or row.get("team")) if row else "Choose a match")
                       if subjects else {})
            raw = b.text_input("Name or selection text", old.get("player_name") or old.get("team") or old.get("label") or "",
                               key=item_key + "-name")
            games = item.get("games", [])
            if len(games) > 1 or len(subjects) > 1 and games:
                if st.button("Ask local Ollama for a match suggestion", key=item_key + "-local-hint"):
                    hint = local_hint(item)
                    if hint:
                        st.info(f"Local suggestion · {hint}. Confirm it against the placed ticket.")
                    else:
                        st.caption("No local suggestion resolved this selection. Choose the recorded match manually.")
            gids = {game["game_id"]: game for game in games if not matched or matched in game.get("subjects", []) or not game.get("subjects")}
            chosen = _option(st, "Scheduled game", [None, *gids], old.get("game_id"), key=item_key + "-game",
                             formatter=lambda gid: (f'{gids[gid]["away"]} at {gids[gid]["home"]} · '
                                                    f'{time_label(gids[gid]["tipoff_at"], zone, full=True)}')
                             if gid else "Choose a game or record for manual verification") if gids else old.get("game_id")
            manual = st.checkbox("Manual verification required", value=bool(old.get("manual")),
                                 key=item_key + "-manual")
            new = old | {"market": market, "period": period, "operator": operator, "threshold": threshold,
                         "manual": manual, "label": raw or old.get("label", "")}
            if matched:
                new.update({k: matched[k] for k in ("player_id", "player_name", "team_id", "team") if k in matched})
            if chosen and chosen in gids:
                new.update({k: gids[chosen][k] for k in ("game_id", "tipoff_at", "event_date")})
            elif gids:
                new.update(game_id=None, tipoff_at=None)
            kind_of = MARKET_DEFINITIONS[market].subject
            if kind_of == "player":
                new["player_name"] = new.get("player_name") if matched else raw or new.get("player_name")
            if kind_of == "team":
                new["team"] = new.get("team") if matched else raw or new.get("team")
            if market == "fantasy_score":
                weights = st.text_input("Confirmed fantasy weights as JSON", value=json.dumps(old["scoring_profile"]) if
                                        old.get("scoring_profile") else "", key=item_key + "-weights",
                                        placeholder='{"pts": 1, "reb": 1.2}')
                try:
                    new["scoring_profile"] = json.loads(weights) if weights else None
                except json.JSONDecodeError:
                    st.error("Enter valid JSON for the scoring weights.")
                    ready = False
            if market == "moneyline" and period != "full_game":
                new["tie_rule"] = _option(st, "Ticket result if the period ties", [None, "push", "loss"],
                                          old.get("tie_rule"), key=item_key + "-tie",
                                          formatter=lambda item: label(item, "Confirm only if known"))
            support = market_support(new)
            unresolved = not support["automatically_settleable"]
            if unresolved:
                st.caption("Manual verification required unless sufficient cached evidence becomes available.")
            else:
                st.caption("Automatic result check available when the required verified data arrives.")
            if support["statistical_prediction_available"]:
                st.caption("CourtPredict has model coverage for this market. The exact selection needs its own validation evidence.")
            if not manual and not supported_selection(new) and draft["sport"] == "NBA":
                st.warning("Confirm the identity and game or select manual verification to save.")
                ready = False
            if market == "custom" and not manual:
                ready = False
            try:
                st.markdown(f"**{escape(condition_text(new))}**")
            except ValueError:
                st.caption("Enter a valid numerical line.")
                ready = False
            payload.append(new)
    original_terms = (wager or {}).get("payout_terms") or {}
    with st.expander("Confirmed platform payout terms"):
        confirmed = st.checkbox("Use the original ticket terms for automatic cash settlement",
                                help="Otherwise enter the actual platform return after settlement.",
                                value=bool(original_terms.get("confirmed")), key=key + "-terms")
        all_or_nothing = st.checkbox("Pick’em ticket pays only when every selection wins",
                                      value=bool(original_terms.get("all_or_nothing")), key=key + "-aon") if kind == "pickem" else False
        table_text = st.text_input("Pick’em total-return multipliers by number of hits", key=key + "-table",
                                   value=json.dumps(original_terms.get("returns_by_hits", {})),
                                   placeholder='{"2": 1.25, "3": 2.5}') if kind == "pickem" else "{}"
        push_back = st.checkbox("Single-ticket push returns the full stake",
                                value=bool(original_terms.get("push_returns_stake")), key=key + "-push") if kind == "single" else False
        void_back = st.checkbox("Single-ticket void returns the full stake",
                                value=bool(original_terms.get("void_returns_stake")), key=key + "-void") if kind == "single" else False
    note = st.text_input("Private note", value=(wager or {}).get("note", ""), key=key + "-note")
    if st.button("Save changes" if wager else "Confirm and save wager", type="primary",
                 disabled=not (ready and platform and stake), key=key + "-save"):
        try:
            terms = {"confirmed": True, "all_or_nothing": all_or_nothing, "returns_by_hits": json.loads(table_text),
                     "push_returns_stake": push_back, "void_returns_stake": void_back} if confirmed else None
            placed_at = datetime.combine(day, time, tzinfo=zone)
            if wager and day == placed.date() and time == placed.time().replace(second=0, microsecond=0):
                placed_at = wager["placed_at"]
            store.save_wager({"platform": platform, "sport": draft["sport"], "kind": kind, "placed_at": placed_at,
                             "stake" if stake_kind == "Dollars" else "stake_units": stake, "legs": payload,
                             "event_date": draft.get("event_date"), "odds": odds, "multiplier": multiplier or None,
                             "payout_terms": terms, "note": note, "import_hash": draft.get("import_hash")},
                             wager_id=wager["id"] if wager else None)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(str(exc))
        else:
            st.session_state.pop("bt-draft", None)
            st.session_state["bt-message"] = "Wager saved locally."
            st.rerun()


def supported_selection(leg):
    subject = MARKET_DEFINITIONS[leg["market"]].subject
    return bool(leg.get("game_id") and {"player": leg.get("player_id"), "team": leg.get("team_id"),
                                       "game": True, "manual": False}[subject])


def _quick_add(data, store, snapshot, zone):
    with st.form("bt-quick-entry", border=False):
        text = st.text_area("Quick Add Bet", placeholder="Wemby 2+ Q1 points", key="bet_quick_home")
        a, b, c = st.columns((.85, 1.1, 1.2), vertical_alignment="bottom")
        sport = a.selectbox("Sport", SPORTS, key="bt-quick-sport")
        date_hint = b.date_input("Event date", value=None, key="bt-quick-date")
        preview = c.form_submit_button("Preview selections", type="primary")
    if preview and not text.strip():
        st.info("Enter at least one previously placed selection.")
    elif preview:
        try:
            st.session_state["bt-draft"] = _draft(data, snapshot, text, zone, sport, date_hint)
            st.session_state["bt-form-revision"] = st.session_state.get("bt-form-revision", 0) + 1
        except ValueError as error:
            st.error(str(error))
    with st.expander("Import Bet Slip"):
        uploaded = st.file_uploader("Upload a screenshot of a previously placed wager", type=["png", "jpg", "jpeg", "webp"])
        if st.button("Read screenshot locally", disabled=uploaded is None, key="bt-ocr"):
            try:
                result = recognize(uploaded.getvalue())
                st.session_state["bt-ocr-result"] = result
            except ValueError as exc:
                st.error(str(exc))
        if result := st.session_state.get("bt-ocr-result"):
            st.caption(result["warning"])
            extracted = st.text_area("Review extracted text", value=result["text"], key=f'bt-ocr-{result["fingerprint"]}')
            duplicate = store.import_exists(result["fingerprint"])
            if duplicate:
                st.warning("This screenshot already has a saved wager.")
            if st.button("Preview imported selections", disabled=duplicate) and extracted.strip():
                st.session_state["bt-draft"] = _draft(data, snapshot, extracted, zone, sport, date_hint,
                                                     fingerprint=result["fingerprint"])
                st.session_state["bt-form-revision"] = st.session_state.get("bt-form-revision", 0) + 1
    _confirmation(data, store, snapshot, st.session_state.get("bt-draft"), zone)


def _history(data, store, snapshot, zone):
    st.subheader("Bet history")
    filters = _filters(snapshot, key="bt-history")
    rows = [row for row in snapshot["wagers"]
            if all(not filters[key] or row[key] in filters[key] for key in ("platform", "sport"))
            and (not filters["market"] or any(leg["market"] in filters["market"] for leg in row["legs"]))]
    if not rows:
        st.caption("No wagers match these filters.")
        return
    names = {row["id"]: f'{row["platform_name"]} · {condition_text(row["legs"][0])} · {time_label(row["placed_at"], zone, full=True)}'
             for row in rows}
    selected = st.selectbox("Open wager details", list(names), format_func=names.get)
    wager = next(row for row in rows if row["id"] == selected)
    _cards(data, [wager], zone)
    with st.expander("Record actual return or cash-out"):
        with st.form(f"bt-return-{selected}"):
            result = st.selectbox("Platform settlement status", sorted(PAYMENT_STATES), format_func=label,
                                  index=sorted(PAYMENT_STATES).index("manually_settled"))
            payment = wager.get("payment") or {}
            total = st.text_input("Total returned by platform, including any returned stake",
                                  value=str(dollars(payment["amount_cents"])) if payment else "")
            effective = datetime.fromisoformat(payment["settled_at"]).astimezone(zone) if payment else data.now.tz_convert(zone)
            day = st.date_input("Settled on", value=effective.date())
            clock = st.time_input("Settlement time", value=effective.time().replace(second=0, microsecond=0))
            confirmed = st.form_submit_button("Save actual return")
        if confirmed:
            try:
                store.record_return(selected, total, status=result, settled_at=datetime.combine(day, clock, tzinfo=zone))
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state["bt-message"] = "Actual return saved."
                st.rerun()
    with st.expander("Recorded result revisions"):
        st.json(store.evaluation_history(selected))
    with st.expander("Record a manually verified selection result"):
        with st.form(f"bt-manual-leg-{selected}"):
            index = st.selectbox("Selection to verify", list(range(len(wager["legs"]))),
                                 format_func=lambda idx: condition_text(wager["legs"][idx]))
            status = st.selectbox("Observed condition result", ("won", "lost", "push", "void"), format_func=label)
            actual = st.text_input("Observed statistic", placeholder="Optional when the result is known")
            entered = st.form_submit_button("Save selection result")
        if entered:
            try:
                store.record_manual_leg(selected, index, status=status, actual=actual)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state["bt-message"] = "Selection result saved. Record the platform return separately."
                st.rerun()
    with st.expander("Associate AI paper research"):
        research_store = AnalysisStore(data.root, data.service.environment)
        choices = research_matches(research_store, wager)
        if link := wager.get("research_link"):
            st.caption(f'Linked paper record {link["forecast_id"]} · {link["matched_legs"]} matching legs')
            if st.button("Remove research link", key=f"bt-unlink-{selected}"):
                store.set_research_link(selected, None)
                st.rerun()
        if choices:
            choice = st.selectbox("Matching pregame paper forecasts", choices,
                                  format_func=lambda row: f'{row["title"]} · {row["matched_legs"]} of {len(wager["legs"])} '
                                  f'legs match · {pct(row["probability"])} · {time_label(row["published_at"], zone, full=True)}')
            st.caption("Paper research and the recorded financial result are tracked separately.")
            if st.button("Save research link", key=f"bt-link-{selected}"):
                store.set_research_link(selected, choice)
                st.rerun()
        else:
            st.caption("No exact selection matches were found in the paper archive.")
    with st.expander("Edit wager"):
        draft = {key: wager.get(key) for key in ("platform", "kind", "sport", "odds", "multiplier", "event_date",
                                                 "import_hash")}
        draft["stake"] = str(dollars(wager["stake_cents"]))
        draft["entries"] = [{"leg": leg} for leg in wager["legs"]]
        _confirmation(data, store, snapshot, draft, zone, wager=wager)
    with st.expander("Delete wager"):
        agree = st.checkbox("Remove this personal record and its financial effects", key=f"bt-delete-check-{selected}")
        if st.button("Delete selected wager", disabled=not agree, key=f"bt-delete-{selected}"):
            store.delete_wager(selected)
            st.rerun()
    other = [row for row in rows if row["id"] != selected]
    if other:
        st.subheader("Other records")
        _cards(data, other[:30], zone)


def _bankroll(data, store, snapshot, zone):
    st.subheader("Bankroll")
    balance = snapshot["balances"]["combined"]
    _tiles(("Starting bankroll", money(balance["starting_cents"]), ""),
           ("Recorded bankroll", money(balance["recorded_cents"]), ""),
           ("Available cash", money(balance["available_cents"]), ""),
           ("Pending stakes", money(balance["pending_stake_cents"]), ""),
           ("Lifetime P&L", money(balance["net_profit_cents"], sign=True), tone(balance["net_profit_cents"])),
           ("Net units", units(balance["profit_units"]), tone(balance["profit_units"])))
    _tiles(("Total recorded stakes", money(balance["total_staked_cents"]), ""),
           ("Total returns", money(balance["total_returns_cents"]), ""), ("ROI", pct(balance["roi"]), ""),
           ("Cash bonuses", money(balance["bonus_cents"]), ""),
           ("Promotional balance", money(balance["promotion_cents"]), ""),
           ("Deposits / withdrawals", f'{money(balance["deposits_cents"])} / {money(balance["withdrawals_cents"])}', ""))
    if balance["spending_limit_cents"]:
        st.caption(f'Configured pending exposure limit · {money(balance["spending_limit_cents"])}')
        if balance["over_exposure_limit"]:
            st.warning("Recorded pending exposure exceeds the configured limit.")
    if snapshot["accounts"]:
        accounts = [{"Platform": row["name"], "Available": money(snapshot["balances"]["platforms"][row["platform"]]["available_cents"]),
                     "Pending exposure": money(snapshot["balances"]["platforms"][row["platform"]]["pending_stake_cents"]),
                     "Recorded value": money(snapshot["balances"]["platforms"][row["platform"]]["recorded_cents"])}
                    for row in snapshot["accounts"]]
        st.dataframe(accounts, hide_index=True, width="stretch")
    names = {row["id"]: row["name"] for row in snapshot["platforms"]}
    known = {row["platform"]: row["name"] for row in snapshot["accounts"]}
    candidate = [platform for platform in names if platform not in known]
    settings = snapshot["settings"]
    with st.expander("Open a platform bankroll", expanded=not known):
        with st.form("bt-open-account"):
            platform = st.selectbox("Platform account", candidate, format_func=names.get)
            amount = st.text_input("Starting bankroll dollars", value="0.00")
            opened = st.date_input("Opening date", value=data.now.tz_convert(zone).date())
            submit = st.form_submit_button("Create bankroll account", disabled=not candidate)
        if submit:
            try:
                store.open_account(platform, amount, opened_at=datetime.combine(opened, datetime.min.time(), tzinfo=zone))
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
    with st.expander("Platform profiles"):
        with st.form("bt-platform"):
            names_for_edit = [None, *names]
            editing = st.selectbox("Existing profile or new", names_for_edit, format_func=lambda row: names.get(row, "New"))
            name = st.text_input("Platform display name")
            kind = st.selectbox("Default wager type", ["sportsbook", "pickem"], format_func=label)
            created = st.form_submit_button("Save platform profile")
        if created:
            try:
                store.save_platform(name, kind, platform_id=editing)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
    with st.expander("Unit size and exposure settings"):
        with st.form("bt-settings"):
            unit = st.text_input("Unit size in dollars", value=str(dollars(settings["unit_cents"])))
            limit = st.text_input("Pending exposure limit in dollars", value=str(dollars(settings["spending_limit_cents"]))
                                  if settings["spending_limit_cents"] else "")
            timezone = st.text_input("Accounting time zone", value=settings["zone"])
            configured = st.form_submit_button("Save bankroll settings")
        if configured:
            try:
                store.configure(unit=unit, zone=timezone, spending_limit=limit or None, clear_limit=not limit)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
        if snapshot["unit_history"]:
            st.dataframe([{"Effective": time_label(item["at"], zone, full=True), "Unit size": money(item["unit_cents"])}
                          for item in snapshot["unit_history"]], hide_index=True, width="stretch")
    if known:
        with st.expander("Record a deposit, withdrawal, transfer or credit"):
            kind = st.selectbox("Transaction", ["deposit", "withdrawal", "transfer", "cash_bonus", "promo_credit", "promo_debit"],
                                format_func=label)
            with st.form("bt-transaction"):
                first = st.selectbox("From or affected account", list(known), format_func=known.get)
                other = [key for key in known if first != key]
                to = st.selectbox("Transfer destination", other, format_func=known.get) if kind == "transfer" else None
                amount = st.text_input("Transaction dollars")
                day = st.date_input("Transaction date", value=data.now.tz_convert(zone).date())
                reference = st.text_input("Reference", placeholder="Optional platform receipt number")
                confirmed = st.form_submit_button("Record transaction")
            if confirmed:
                try:
                    store.cash_transaction(kind, first, amount, to_platform=to, reference=reference,
                                           at=datetime.combine(day, datetime.min.time(), tzinfo=zone))
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.rerun()
        if snapshot["transactions"]:
            with st.expander("Cash ledger"):
                st.dataframe([{"Platform": names[row["platform"]], "Transaction": label(row["kind"]),
                               "Destination": names.get(row["to_platform"], "—"), "Amount": money(row["amount_cents"]),
                               "Date": time_label(row["at"], zone, full=True)} for row in snapshot["transactions"]],
                             height=240, hide_index=True, width="stretch")
                selected = st.selectbox("Select a cash entry to remove", [None, *snapshot["transactions"]],
                                        format_func=lambda row: (f'{label(row["kind"])} · {money(row["amount_cents"])} · '
                                                                 f'{time_label(row["at"], zone, full=True)}') if row else "Choose an entry")
                confirmed = st.checkbox("Reverse this entry from the recorded ledger")
                if st.button("Delete selected cash entry", disabled=not (selected and confirmed)):
                    store.delete_transaction(selected["id"])
                    st.rerun()


def _performance(data, snapshot, zone):
    st.subheader("Personal Performance")
    filters = _filters(snapshot, key="bt-perf")
    report = performance(snapshot, filters=filters, zone=zone, now=data.now)
    a = report["lifetime"]
    _tiles(*((title, f'{money(report[key]["pnl_cents"], sign=True)} · {report[key]["settled"]} settled',
              tone(report[key]["pnl_cents"])) for key, title in (("lifetime", "Lifetime P&L"), ("month", "Monthly P&L"), ("week", "Weekly P&L"))),
           ("Cumulative units", units(a["pnl_units"]), tone(a["pnl_units"])))
    _tiles(("Maximum drawdown", money(report["max_drawdown_cents"]), ""),
           ("Pending exposure", money(report["pending_exposure_cents"]), ""),
           ("Average stake", money(report["average_stake_cents"]), ""),
           ("Longest win / loss streak", f'{report["streaks"]["won"]} / {report["streaks"]["lost"]}', ""),
           ("Settled ROI", pct(a["roi"]), ""))
    if report["timeline"]:
        timeline = pd.DataFrame(report["timeline"])
        timeline["Recorded bankroll ($)"] = timeline["recorded_cents"] / 100
        timeline["Cumulative units"] = timeline["net_units"].astype(float)
        view = st.radio("Track history by", ("Recorded bankroll ($)", "Cumulative units"), horizontal=True)
        st.line_chart(timeline, x="date", y=view, color="#7de9c6")
    names = {"platform": "Platform", "sport": "Sport", "market": "Market", "player": "Player",
             "team": "Team", "period": "Period", "direction": "Higher versus lower",
             "record_type": "Singles and multi-selection", "legs": "Number of selections", "research": "AI association"}
    if report["groups"]:
        selected = st.selectbox("Break down results by", list(report["groups"]), format_func=names.get)
        values = report["groups"].get(selected, {})
        render_label = _market_name if selected == "market" else lambda val: PERIODS.get(val, val)
        st.dataframe([{"Group": render_label(value), "Records": row["count"], "Settled": row["settled"],
                       "Profit / loss": money(row["pnl_cents"], sign=True), "Units": units(row["pnl_units"]),
                       "ROI": pct(row["roi"])} for value, row in values.items()], hide_index=True, width="stretch")
        st.caption("A multi-selection record may appear in more than one category. Overall totals count it once.")
    with st.expander("AI paper results and personal records"):
        audit = audit_predictions(AnalysisStore(data.root, data.service.environment))
        paper = audit.get("joint") or {}
        st.write(f'{paper.get("n", 0)} exactly scored AI paper combinations · {pct(paper.get("rate"))} won')
        associated = report["groups"].get("research", {})
        for kind in ("Associated recorded wagers", "Independent recorded wagers"):
            stats = associated.get(kind, {"settled": 0, "pnl_cents": 0, "outcomes": {}})
            st.write(f'{kind} · {stats["settled"]} settled · {stats["outcomes"].get("won", 0)} won · '
                     f'{money(stats["pnl_cents"], sign=True)}')
        st.caption("Paper results measure forecast outcomes. Personal results use the recorded cash returns. Small samples carry substantial uncertainty.")
    if report["largest_losses"]:
        st.subheader("Largest recorded losses")
        _cards(data, report["largest_losses"], zone)


def _data_controls(data, store):
    st.subheader("Local imports and backups")
    st.caption("Exports contain personal records. Choose a private destination.")
    if store.path.is_file():
        a, b, c = st.columns(3)
        a.download_button("Export wagers CSV", store.export_csv(), "courtpredict-wagers.csv", mime="text/csv")
        b.download_button("Export tracker JSON", store.export_json(), "courtpredict-tracker.json", mime="application/json")
        c.download_button("Download SQLite backup", store.backup_bytes(), "courtpredict-tracker.sqlite3",
                          mime="application/vnd.sqlite3")
    with st.expander("Import wager records from CSV"):
        uploaded = st.file_uploader("Choose a CourtPredict wager CSV export", type=["csv"], key="bt-import-csv")
        if uploaded:
            try:
                records = csv_records(uploaded.getvalue())
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.dataframe([{"Platform": row["platform"], "Placed at": row["placed_at"], "Stake": str(row["stake"]),
                               "Selections": " / ".join(condition_text(leg) for leg in row["legs"])}
                              for row in records], hide_index=True, width="stretch")
                st.caption("This imports selections and original stakes. SQLite backup restores the full financial ledger and revisions.")
                if st.button("Confirm CSV wager import", disabled=not records):
                    try:
                        result = store.import_wagers(records)
                        st.success(f'{result["imported"]} records imported · {result["duplicates"]} already recorded')
                    except ValueError as exc:
                        st.error(str(exc))
    with st.expander("Restore a private database backup"):
        backup = st.file_uploader("Choose a tracker SQLite backup", type=["sqlite", "sqlite3", "db"])
        confirmed = st.checkbox("I have a backup of the current tracker and want to replace its records")
        if st.button("Restore backup", disabled=not (backup and confirmed)):
            try:
                store.restore_bytes(backup.getvalue())
            except (ValueError, OSError) as error:
                st.error(str(error))
            else:
                st.session_state["bt-message"] = "Tracker backup restored."
                st.rerun()
    st.subheader("Result evaluation")
    if st.button("Check cached game results"):
        counts = refresh_settlements(data.service, data.view, data.now, store=store)
        st.success(f'{counts["checked"]} eligible records checked · {counts["updated"]} new result revisions')
    if st.button("Reconcile cash ledger"):
        result = store.reconcile()
        if result["balanced"]:
            st.success(f'Combined and platform balances reconcile · {result["wagers"]} wagers · {result["cash_events"]} cash events')
        else:
            st.error("The platform and combined ledger require review.")
    with st.expander("Market support"):
        st.caption("Full-game NBA box markets and verified period totals can settle automatically. Platform payouts use the recorded ticket terms.")
        st.dataframe([{"Market": definition.label,
                       "Settlement evidence": "Manual" if key == "custom" else
                       "Confirmed fantasy weights and full box" if key == "fantasy_score" else
                       "Verified NBA box or supported complete period evidence"}
                      for key, definition in MARKET_DEFINITIONS.items()], hide_index=True, width="stretch")


def render_bet_tracker(data):
    css = Path(__file__).with_name("bet_tracker.css").read_text(encoding="utf-8")
    st.html(f'<style>{css}</style><div class="bt-header"><div><h1>Bet Tracker</h1>'
            '<p>Record placed wagers, track your bankroll, and review results.</p></div>'
            '<div class="bt-calendar-nav">' + _link("Quick Add Bet", tab="quick") + '</div></div>')
    store = BetStore(data.root, environment=data.service.environment, now=lambda: data.now)
    snapshot = store.snapshot()
    zone = ZoneInfo(snapshot["settings"]["zone"])
    if message := st.session_state.pop("bt-message", None):
        st.success(message)
    if not snapshot["accounts"]:
        st.info("Open a platform account under Bankroll to start recording wagers.")
    tabs = {"calendar": "P&L Calendar", "quick": "Quick Add", "history": "Bet History",
            "bankroll": "Bankroll", "performance": "Personal Performance", "data": "Data & Backup"}
    initial = st.query_params.get("tab", "calendar")
    view = st.segmented_control("Tracker section", options=list(tabs), format_func=tabs.get,
                                default=initial if initial in tabs else "calendar", label_visibility="collapsed")
    if view == "quick":
        _quick_add(data, store, snapshot, zone)
    elif view == "history":
        _history(data, store, snapshot, zone)
    elif view == "bankroll":
        _bankroll(data, store, snapshot, zone)
    elif view == "performance":
        _performance(data, snapshot, zone)
    elif view == "data":
        _data_controls(data, store)
    else:
        _calendar(data, snapshot, zone)
