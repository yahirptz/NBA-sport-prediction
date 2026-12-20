"""The personal bankroll, calendar, and placed tickets."""
import calendar
from base64 import b64encode
from datetime import date
from decimal import Decimal
from html import escape
from pathlib import Path
from sqlite3 import Error as SQLiteError
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.court.components import initials, label, pct, team_logo, time_label
from src.court.media import media_html
from src.phase53.analytics import calendar_summary, performance, wager_matches, wager_sports
from src.phase53.imports import csv_records
from src.phase53.markets import EXTERNAL_MARKETS, MARKET_DEFINITIONS, PERIODS, condition_text
from src.phase53.pricing import quote_potential
from src.phase53.settlement import refresh_settlements
from src.phase53.sports_media import cached_media_path
from src.phase53.store import BetStore, dollars
from src.phase5.comparison import audit_predictions
from src.phase5.store import AnalysisStore


MAIN_TABS = {"calendar": "P&L Calendar", "history": "Bet History", "performance": "Performance"}
PLATFORM_MARKS = {
    "fanduel": ("FD", "#113a68", "#7ed3ff"), "draftkings": ("DK", "#243e2a", "#a5e870"),
    "bet365": ("365", "#0b483f", "#f8e683"), "chalkboard": ("CH", "#3a2a5f", "#c7a4ff"),
    "underdog": ("UD", "#403019", "#ffe095"), "prizepicks": ("PP", "#392265", "#dfa4ff"),
    "betmgm": ("MGM", "#45361d", "#ffd692"), "caesars": ("CZ", "#3b3023", "#f0ce87"),
    "fanatics": ("F", "#4f2836", "#ffc0ca"),
    "polymarket": ("PM", "#173d76", "#9ed0ff"), "kalshi": ("K", "#123e34", "#8dedbd"),
}
STATUSES = {"open": "Pending", "pending_verification": "Awaiting result", "partially_settled": "Partially graded",
            "pending": "Pending", "manually_settled": "Settled", "cashed_out": "Cashed out"}
SPORT_NAMES = {"NBA": ("🏀", "NBA"), "NFL": ("🏈", "NFL"), "NCAAF": ("🏈", "College football"),
               "SOCCER": ("⚽", "Soccer"), "TENNIS": ("🎾", "Tennis"), "PREDICTION_MARKET": ("◇", "Prediction market")}


def money(value, *, sign=False):
    if value is None:
        return "—"
    amount = Decimal(value) / 100
    prefix = "-" if amount < 0 else "+" if sign and amount > 0 else ""
    return f"{prefix}${abs(amount):,.2f}"


def units(value):
    return f"{value:+.2f}u" if value else "0.00u"


def tone(number):
    return "bt-positive" if number > 0 else "bt-negative" if number < 0 else "bt-zero"


def href(**options):
    return escape("?" + urlencode({"view": "bet-tracker", **options}, doseq=True))


def link(text, *, styling="", description=None, current=False, **options):
    aria = f' aria-label="{escape(description)}"' if description else ""
    aria += ' aria-current="page"' if current else ""
    return f'<a class="{styling}" href="{href(**options)}" target="_self"{aria}>{escape(text)}</a>'


def market_name(value):
    return MARKET_DEFINITIONS[value].label if value in MARKET_DEFINITIONS else label(value)


def icons(platform, name):
    mark, bg, fg = PLATFORM_MARKS.get(platform, (initials(name) or "·", "#253450", "#bfcef6"))
    return f'<span class="bt-platform-icon" style="--badge-bg:{bg};--badge-fg:{fg}" aria-hidden="true">{escape(mark)}</span>'


def sport_name(sport):
    return SPORT_NAMES.get(sport, ("·", label(sport)))[1]


def tiles(*values):
    inner = "".join(f'<div class="bt-tile"><span>{escape(title)}</span>'
                    f'<strong class="{style}">{escape(str(value))}</strong></div>' for title, value, style in values)
    st.html(f'<div class="bt-dash">{inner}</div>')


def _wallet(snapshot):
    balance = snapshot["balances"]["combined"]
    metrics = (
        ("Current bankroll", money(balance["recorded_cents"]), "bt-balance"),
        ("Available balance", money(balance["available_cents"]), ""),
        ("Pending stakes", money(balance["pending_stake_cents"]), ""),
        ("Total profit / loss", money(balance["net_profit_cents"], sign=True), tone(balance["net_profit_cents"])),
        ("Net units", units(balance["profit_units"]), tone(balance["profit_units"])),
    )
    items = []
    for title, value, styling in metrics:
        detail = ""
        if styling == "bt-balance":
            amount = money(snapshot["settings"]["unit_cents"])
            detail = link(f"{amount} per unit", tab="bankroll", styling="bt-unit-link", description="Edit bankroll and unit size")
        items.append(f'<div class="bt-kpi {styling}"><span>{escape(title)}</span>'
                     f'<div><strong>{escape(value)}</strong>{detail}</div></div>')
    st.html(f'<div class="bt-wallet">{"".join(items)}</div>')
    if balance["over_exposure_limit"]:
        st.caption(f'Pending stakes exceed the {money(balance["spending_limit_cents"])} exposure limit.')


def _leg_html(data, leg, zone, result):
    sport = leg.get("sport") or "NBA"
    pictogram, sport_title = SPORT_NAMES.get(sport, ("·", sport_name(sport)))
    subject = leg.get("player_name") or leg.get("team_name") or leg.get("team") or ""
    observation = result.get("verified_check") or result
    if sport == "NBA" and leg.get("player_id"):
        photo = media_html(data.settings, "player", leg["player_id"], subject, initials(subject))
    elif sport == "NBA" and leg.get("team"):
        photo = team_logo(data.settings, leg["team"])
    else:
        media_root = BetStore(data.root, environment=data.service.environment).path.parent / "sports-media"
        cached = cached_media_path(media_root, observation.get("media_url"))
        photo = f'<span class="bt-sport-icon" title="{escape(sport_title)}" aria-hidden="true">{pictogram}</span>'
        if cached:
            try:
                image = b64encode(cached.read_bytes()).decode("ascii")
                media_kind = observation.get("media_kind")
                image_class = "cp-logo" if media_kind == "team" else "cp-headshot"
                alt = "Team logo" if media_kind == "team" and leg.get("player_name") else subject
                photo = (f'<img class="{image_class} bt-external-image" loading="lazy" alt="{escape(alt)}" '
                         f'src="data:image/webp;base64,{image}">')
            except OSError:
                pass
    market = condition_text(leg)
    if subject and market.startswith(subject + " · "):
        market = market[len(subject) + 3:]
    actual = result.get("actual_value")
    state = result.get("status") or "open"
    score = observation.get("scoreline")
    if score and MARKET_DEFINITIONS[leg["market"]].subject != "player":
        detail = str(score)
    elif actual is not None:
        detail = f'Actual {actual}'
    elif start := leg.get("tipoff_at") or observation.get("event_tipoff_at"):
        detail = time_label(start, zone, full=True)
    else:
        detail = ""
    result_tone = {"won": "bt-positive", "lost": "bt-negative", "push": "bt-zero", "void": "bt-zero"}.get(state, "bt-pending")
    return (f'<div class="bt-leg">{photo}<div class="bt-leg-body"><strong>{escape(subject or market)}</strong>'
            f'<span><i aria-hidden="true">{pictogram}</i> {escape(sport_title)}{escape(" · " + market) if subject else ""}</span></div>'
            f'<div class="bt-leg-result"><strong class="{result_tone}">{escape(STATUSES.get(state, label(state)))}</strong>'
            f'<span>{escape(detail)}</span></div></div>')


def _position_html(position, state, styling):
    side = escape(str(position["side"]).upper())
    quote = escape(str(position["entry_price"]))
    shares = escape(str(position["quantity"]))
    return ('<div class="bt-leg"><span class="bt-sport-icon" aria-hidden="true">◇</span>'
            f'<div class="bt-leg-body"><strong>{escape(position["title"])}</strong>'
            f'<span>{side} · {shares} shares at ${quote}</span></div>'
            f'<span class="bt-leg-result {styling}">{escape(state)}</span></div>')


def wager_card(data, wager, zone, *, compact=False, day=None, ticket_link=True):
    payment, evaluation = wager.get("payment") or {}, wager.get("evaluation") or {}
    status = wager.get("manual_status") or payment.get("status") or evaluation.get("status") or "open"
    returned = payment.get("amount_cents")
    net = returned - wager["stake_cents"] if returned is not None else None
    state_style = "bt-pending" if net is None else tone(net)
    state = STATUSES.get(status, label(status))
    stake = money(wager["stake_cents"])
    price = wager.get("odds") or (wager["multiplier"] + "×" if wager.get("multiplier") else "")
    if returned is None:
        total = wager.get("potential_total_cents")
        if total is None:
            try:
                quote = quote_potential(dollars(wager["stake_cents"]), price=price or None, price_format="auto")
                total = quote["potential_total"] * 100 if quote["potential_total"] is not None else None
            except ValueError:
                pass
        figure = money(total) if total is not None else ""
        foot_value = f'Return {figure}' if figure else ""
    else:
        foot_value = money(net, sign=True)
    results = evaluation.get("legs", [])
    position = wager.get("market_position")
    body = (_position_html(position, state, state_style) if position else "".join(
        _leg_html(data, leg, zone, results[i] if i < len(results) else {}) for i, leg in enumerate(wager["legs"])))
    title = escape(wager["platform_name"])
    detail = "" if compact else f'<small>{escape(time_label(wager["placed_at"], zone, full=True))}</small>'
    prefix = ("Cost " if position else "Stake ") + stake + (f" · {price}" if price else "")
    if position and returned is not None:
        prefix += f' · Proceeds {money(returned)}'
    options = {"tab": "history", "ticket": wager["id"]}
    if day:
        options["day"] = day
    ticket = link("View ticket", styling="bt-ticket-link", **options) if ticket_link else ""
    settlement = link("Settle Bet", styling="bt-settle-button", action="settle", **options) if ticket_link else ""
    return (f'<article class="bt-record{" bt-compact" if compact else ""}"><header>'
            f'{icons(wager["platform"], wager["platform_name"])}<span class="bt-record-name"><strong>{title}</strong>{detail}</span>'
            f'<span class="bt-record-status {state_style}">{escape(state)}</span></header>'
            f'<div class="bt-record-body">{body}</div>'
            f'<footer><span>{escape(prefix)}</span><strong class="{state_style}">{escape(foot_value)}</strong>'
            f'<nav aria-label="Ticket actions">{ticket}{settlement}</nav></footer></article>')


def cards(data, rows, zone):
    if rows:
        st.html('<div class="bt-record-list">' + "".join(wager_card(data, row, zone) for row in rows) + "</div>")
    else:
        st.html('<div class="bt-empty-card">No bets to show.</div>')


def _filters(snapshot, key):
    names = {row["id"]: row["name"] for row in snapshot["platforms"] if any(
        wager["platform"] == row["id"] for wager in snapshot["wagers"])}
    with st.popover("Filters"):
        platforms = st.multiselect("Platform", list(names), format_func=names.get, key=key + "-platform")
        sports = st.multiselect("Sport", sorted({sport for row in snapshot["wagers"] for sport in wager_sports(row)}),
                                format_func=sport_name, key=key + "-sport")
        markets = st.multiselect("Market", sorted({leg["market"] for row in snapshot["wagers"] for leg in row["legs"]}),
                                format_func=market_name, key=key + "-market")
    return {"platform": platforms, "sport": sports, "market": markets}


def _date(value, default):
    try:
        selected = date.fromisoformat(value)
    except (TypeError, ValueError):
        return default
    return selected if 1901 <= selected.year <= 9998 else default


def _shift_month(day, delta):
    year, month = divmod(day.year * 12 + day.month - 1 + delta, 12)
    return date(year, month + 1, 1)


def _days(report, selected, today, display, options):
    cells = [f'<div class="bt-weekday"><abbr title="{weekday}">{weekday[:3]}</abbr></div>' for weekday in calendar.day_name]
    for week in calendar.Calendar().monthdatescalendar(selected.year, selected.month):
        for day in week:
            if day.month != selected.month:
                cells.append(f'<span class="bt-day bt-outside" aria-hidden="true">{day.day}</span>')
                continue
            daily = report["days"].get(str(day), {})
            settled, pending = daily.get("settled", 0), daily.get("pending", 0)
            net = daily.get("pnl_cents", 0)
            amount = (units(daily["pnl_units"]) if display == "units" else money(net, sign=True)) if settled else ""
            state = tone(net) if settled else "bt-pending" if pending else ""
            state += " bt-selected" if day == selected else ""
            note = f"{settled} settled" if settled else f"{pending} pending" if pending else ""
            if settled == daily.get("outcomes", {}).get("push") == 1:
                note = "Push"
            if pending and settled:
                note += f" · {pending} pending"
            current = ' aria-current="date"' if day == today else ""
            description = " ".join(filter(None, (str(day), amount, note or "No bets")))
            cells.append(f'<a class="bt-day {state}" href="{href(day=day, **options)}" target="_self"'
                         f' aria-label="{escape(description)}"{current}><time datetime="{day}">{day.day}</time>'
                         f'<strong>{escape(amount)}</strong><small>{escape(note)}</small></a>')
    return '<div class="bt-calendar" aria-label="Monthly profit and loss"> ' + "".join(cells) + "</div>"


def _year(report, selected, display, options):
    tiles = []
    for month in range(1, 13):
        first = date(selected.year, month, 1)
        key = str(first)[:7]
        entries = [row for day, row in report["days"].items() if day.startswith(key)]
        net = sum(row["pnl_cents"] for row in entries)
        amount = units(sum(row["pnl_units"] for row in entries)) if display == "units" else money(net, sign=True)
        count = sum(row["settled"] for row in entries)
        pending = sum(row["pending"] for row in entries)
        state = tone(net) if count else "bt-pending" if pending else ""
        tiles.append(f'<a class="bt-month {state}" href="{href(day=first, **options)}" target="_self">'
                     f'<span>{calendar.month_name[month]}</span><strong>{amount if count else "—"}</strong>'
                     f'<small>{count} settled · {pending} pending</small></a>')
    return '<div class="bt-year">' + "".join(tiles) + "</div>"


def _calendar(data, snapshot, zone):
    today = data.now.tz_convert(zone).date()
    selected = _date(st.query_params.get("day"), today)
    annual = st.query_params.get("period") == "year"
    display = "units" if st.query_params.get("display") == "units" else "dollars"
    basis = "settlement" if st.query_params.get("basis") == "settlement" else "event"
    valid_platforms = {row["id"] for row in snapshot["platforms"]}
    platforms = [key for key in st.query_params.get_all("platform") if key in valid_platforms]
    valid_sports = {sport for row in snapshot["wagers"] for sport in wager_sports(row)}
    sports = [key for key in st.query_params.get_all("sport") if key in valid_sports]
    markets = [key for key in st.query_params.get_all("market") if key in MARKET_DEFINITIONS]
    options = {"tab": "calendar", "display": display, "basis": basis, "platform": platforms,
               "sport": sports, "market": markets}
    report = calendar_summary(snapshot, selected.year, None if annual else selected.month, zone=zone,
                              date_basis=basis, filters={"platform": platforms, "sport": sports, "market": markets})
    title = str(selected.year) if annual else f"{calendar.month_name[selected.month]} {selected.year}"
    step = 12 if annual else 1
    navigation = "".join((link("‹", styling="bt-nav-arrow", description="Previous year" if annual else "Previous month",
                               day=_shift_month(selected, -step), period="year" if annual else "month", **options),
                          link("Today", styling="bt-nav-today", day=today, **options),
                          link("›", styling="bt-nav-arrow", description="Next year" if annual else "Next month",
                               day=_shift_month(selected, step), period="year" if annual else "month", **options)))
    switch = "".join(link(text, styling="bt-switch-active" if current else "", current=current, day=selected, period=period,
                           **options) for text, period, current in (("Month", "month", not annual), ("Year", "year", annual)))
    detail = report["days"].get(str(selected), {})
    heading = f'<div class="bt-calendar-stamp"><span>{"Annual" if annual else "Monthly"} P&amp;L</span><h2>{title}</h2></div>'
    metric = report["total"]["pnl_cents"]
    total = units(report["total"]["pnl_units"]) if display == "units" else money(metric, sign=True)
    figure = f'<div class="bt-month-net"><strong class="{tone(metric)}">{total}</strong><span>{report["total"]["settled"]} settled</span></div>'
    tools = (f'<div class="bt-calendar-tools"><div class="bt-switch" aria-label="Calendar range">{switch}</div>'
             f'<div class="bt-nav" aria-label="Calendar navigation">{navigation}</div></div>')
    grid = _year(report, selected, display, options) if annual else _days(report, selected, today, display, options)
    legend = ('<div class="bt-legend"><span class="bt-positive">Profit</span><span class="bt-negative">Loss</span>'
              '<span class="bt-pending">Pending</span></div>')
    denomination = "Dollars" if display == "units" else "Units"
    denomination_link = link(denomination, styling="bt-text-toggle", day=selected, period="year" if annual else "month",
                             **(options | {"display": "dollars" if display == "units" else "units"}))
    panel = (f'<section class="bt-calendar-panel"><div class="bt-calendar-head">{heading}{figure}</div>'
             f'{tools}{grid}<div class="bt-calendar-foot">{legend}{denomination_link}</div></section>')
    day_name = f"{selected.strftime('%A, %b')} {selected.day}"
    count = detail.get("count", 0)
    date_metric = ""
    if detail.get("settled"):
        pnl = detail["pnl_cents"]
        date_metric = f'<strong class="{tone(pnl)}">{money(pnl, sign=True)}</strong>'
    day_items = "".join(wager_card(data, row, zone, compact=True, day=selected) for row in detail.get("wagers", ())[:6])
    if not count:
        day_items = '<div class="bt-no-bets">No bets on this date.</div>'
    elif count > 6:
        day_items += link("View bet history", styling="bt-ticket-link", tab="history")
    sidebar = (f'<aside class="bt-day-panel"><div class="bt-day-head"><div><h2>{day_name}</h2>'
               f'<span>{count} {"bet" if count == 1 else "bets"}</span></div>{date_metric}</div>{day_items}</aside>')
    st.html(f'<div class="bt-calendar-layout">{panel}{sidebar}</div>')
    with st.popover("Calendar filters"):
        with st.form("bt-calendar-filters", border=False):
            platforms = st.multiselect("Platform", sorted(valid_platforms),
                                       default=platforms, format_func={x["id"]: x["name"] for x in snapshot["platforms"]}.get)
            sports = st.multiselect("Sport", sorted(valid_sports), default=sports, format_func=sport_name)
            markets = st.multiselect("Market", list(MARKET_DEFINITIONS), default=markets, format_func=market_name)
            date_basis = st.radio("Date basis", ("event", "settlement"), horizontal=True, index=int(basis == "settlement"),
                                  format_func={"event": "Event date", "settlement": "Settlement date"}.get)
            if st.form_submit_button("Apply filters"):
                st.query_params.from_dict({"view": "bet-tracker", "day": str(selected), "tab": "calendar",
                                           "period": "year" if annual else "month", "display": display, "basis": date_basis,
                                           "platform": platforms, "sport": sports, "market": markets})
                st.rerun()


def check_results(data, store, *, wager_ids=None, pending_only=False):
    try:
        with st.spinner("Checking verified results…"):
            result = refresh_settlements(data.service, data.view, data.now, store=store, wager_ids=wager_ids,
                                         pending_only=pending_only, refresh_external=data.service.environment == "production")
    except (OSError, SQLiteError, ValueError):
        st.error("The result check could not finish. Saved settlements are still available.")
    else:
        checked, updated = result["checked"], result["updated"]
        st.session_state["bt-result-message"] = (f'{checked} {"slip" if checked == 1 else "slips"} checked · '
                                                 f'{updated} {"result update" if updated == 1 else "result updates"}')
        st.rerun()


def _history(data, store, snapshot, zone):
    from src.court.bet_forms import ticket

    identity = st.query_params.get("ticket")
    if identity:
        selected = next((row for row in snapshot["wagers"] if row["id"] == identity), None)
        if selected:
            ticket(data, store, snapshot, zone, selected)
            return
    st.subheader("Bet History")
    if st.button("Check All Pending", key="bt-check-pending"):
        check_results(data, store, pending_only=True)
    filters = _filters(snapshot, "bt-history")
    rows = [row for row in snapshot["wagers"] if wager_matches(row, filters)]
    size = 12
    last = max(1, (len(rows) + size - 1) // size)
    page = 1
    if last > 1:
        page = st.number_input("Page", min_value=1, max_value=last, step=1, key="bt-history-page")
    cards(data, rows[(page - 1) * size:page * size], zone)


def _performance(data, snapshot, zone):
    st.subheader("Personal Performance")
    filters = _filters(snapshot, "bt-perf")
    report = performance(snapshot, filters=filters, zone=zone, now=data.now)
    a = report["lifetime"]
    tiles(*((title, f'{money(report[key]["pnl_cents"], sign=True)} · {report[key]["settled"]} settled',
              tone(report[key]["pnl_cents"])) for key, title in (("lifetime", "Lifetime P&L"), ("month", "Monthly P&L"), ("week", "Weekly P&L"))),
           ("Cumulative units", units(a["pnl_units"]), tone(a["pnl_units"])))
    tiles(("Maximum drawdown", money(report["max_drawdown_cents"]), ""),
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
        render_label = market_name if selected == "market" else lambda val: PERIODS.get(val, val)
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
        cards(data, report["largest_losses"], zone)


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
                st.dataframe([{"Platform": row["platform"], "Placed at": row["placed_at"], "Stake or cost": str(row["stake"]),
                               "Selections or position": ((row.get("market_position") or {}).get("title")
                                                          or " / ".join(condition_text(leg) for leg in row.get("legs", ())))}
                              for row in records], hide_index=True, width="stretch")
                st.caption("CSV imports the original ticket or position. Restore a SQLite backup for its financial and settlement history.")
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
            st.success(f'Bankroll reconciled · {result["wagers"]} wagers · {result["cash_events"]} cash events')
        else:
            st.error("The bankroll ledger requires review.")
    with st.expander("Market support"):
        st.caption("Automatic grading requires a uniquely matched final and the relevant score or player statistic. Enter actual proceeds for prediction markets.")
        rows = []
        for key, definition in MARKET_DEFINITIONS.items():
            sports = [sport_name(sport) for sport, markets in EXTERNAL_MARKETS.items() if key in markets]
            if definition.fields or key in {"moneyline", "spread", "game_total", "team_total", "both_teams_threshold", "overtime",
                                            "fantasy_score"}:
                sports.insert(0, "NBA")
            rows.append({"Market": definition.label, "Automatic grading when verified": ", ".join(sports) or "Manual"})
        st.dataframe(rows, hide_index=True, width="stretch")


def render_bet_tracker(data):
    from src.court.bet_forms import bankroll, entry

    store = BetStore(data.root, environment=data.service.environment, now=lambda: data.now)
    snapshot = store.snapshot()
    zone = ZoneInfo(snapshot["settings"]["zone"])
    tab = st.query_params.get("tab", "calendar")
    if tab not in {*MAIN_TABS, "quick", "bankroll", "data"}:
        tab = "calendar"
    css = Path(__file__).with_name("bet_tracker.css").read_text(encoding="utf-8")
    tabs = "".join(link(text, styling="bt-tab" + (" bt-tab-active" if key == tab else ""), current=key == tab, tab=key)
                   for key, text in MAIN_TABS.items())
    parameters = {"tab": "quick"}
    if day := st.query_params.get("day"):
        parameters["day"] = day
    quick = link("+ Quick Add Bet", styling="bt-quick-add", description="Quick Add Bet", **parameters)
    tools = (link("Bankroll", styling="bt-utility", current=tab == "bankroll", tab="bankroll")
             + link("Data", styling="bt-utility", description="Data and backups", current=tab == "data", tab="data"))
    st.html(f'<style>{css}</style><div class="bt-page"><div class="bt-header"><div><h1>Bet Tracker</h1>'
            f'<p>Track your bets and bankroll.</p></div>{quick}</div><div class="bt-navigation">'
            f'<nav aria-label="Bet Tracker pages">{tabs}</nav><nav aria-label="Tracker settings">{tools}</nav></div></div>')
    if message := st.session_state.pop("bt-message", None):
        st.success(message)
    if results := st.session_state.pop("bt-result-message", None):
        st.info(results)
    if tab == "calendar":
        _wallet(snapshot)
        _calendar(data, snapshot, zone)
    elif tab == "quick":
        entry(data, store, snapshot, zone)
    elif tab == "bankroll":
        _wallet(snapshot)
        bankroll(data, store, snapshot, zone)
    elif tab == "history":
        _history(data, store, snapshot, zone)
    elif tab == "performance":
        _performance(data, snapshot, zone)
    else:
        _data_controls(data, store)
