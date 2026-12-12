"""Accessible cards and shared formatting for the Streamlit dashboard."""
from html import escape
from math import ceil, floor, isfinite
from pathlib import Path
from urllib.parse import urlencode

import streamlit as st

from src.court.data import SHORT_STATS, STATS, TEAMS
from src.court.media import media_html
from src.phase1.storage import timestamp

ROLE = {"champion": "Validated champion", "frozen_reference": "Frozen · historical validation", "shadow": "Experimental · shadow",
        "empirical_research": "Experimental · empirical", "reference": "Model reference", "unverified": "Validation unavailable"}
AVAIL = {"confirmed_available": "Available", "confirmed_unavailable": "Out", "missing": "Availability unknown",
         "uncertain": "Uncertain", "not_listed_on_current_team_report": "Current report · unlisted"}
GAME_PHASES = {"preseason": "Preseason", "cup_final": "NBA Cup Championship", "play_in": "Play-In", "playoffs": "Playoffs"}
DIRECTION_LABELS = {">": "Over", "<": "Under", ">=": "At least", "<=": "At most", "=": "Exactly", "==": "Exactly"}


def style():
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def label(value, default="Unavailable"):
    return default if value is None else str(value).replace("_", " ").capitalize()


def pct(value, default="—"):
    return f"{value:.1%}" if value is not None and isfinite(value) else default


def number(value, *, decimals=1, default="—"):
    return f"{value:.{decimals}f}" if value is not None and isfinite(value) else default


def time_label(value, zone, *, full=False):
    if not value:
        return "Time unavailable"
    try:
        local = timestamp(value).tz_convert(zone)
    except (TypeError, ValueError):
        return "Time unavailable"
    base = "%b %d · %I:%M %p %Z" if full else "%I:%M %p %Z"
    return local.strftime(base).replace("· 0", "· ").lstrip("0")


def link_to(text, view, *, action=False, **params):
    href = "?" + urlencode({"view": view, **{key: value for key, value in params.items() if value is not None}})
    style_name = "cp-action" if action else "cp-link"
    return f'<a class="{style_name}" href="{escape(href)}" target="_self">{escape(text)}</a>'


def section(title, description=None):
    st.subheader(title)
    if description:
        st.caption(description)


def empty(title, body):
    st.html(f'<div class="cp-empty"><strong>{escape(title)}</strong><p>{escape(body)}</p></div>')


def chip(text, tone=""):
    return f'<span class="cp-chip {tone}">{escape(text)}</span>'


def initials(name):
    return "".join(part[0].upper() for part in str(name).split()[:2] if part)


def metric_tiles(items):
    tiles = "".join(f'<div class="cp-tile"><span>{escape(str(name))}</span>'
                    f'<strong class="{"cp-small-value" if len(str(value)) > 16 else ""}">{escape(str(value))}</strong></div>'
                    for name, value in items)
    st.html(f'<div class="cp-metrics">{tiles}</div>')


def leg_label(row, *, short=False):
    stat = row.get("stat", row.get("target"))
    name = SHORT_STATS.get(stat, STATS.get(stat, str(stat))) if short else STATS.get(stat, str(stat))
    op = DIRECTION_LABELS.get(row.get("operator") or ">=", "Comparison")
    line = row.get("threshold")
    return f"{op} {line:g} {name}" if line is not None else name


def required_outcome(stat, operator, line):
    name = STATS.get(stat, str(stat)).lower()
    if stat == "minutes":
        relation = {">": "more than", "<": "less than", ">=": "at least", "<=": "at most"}.get(operator, "exactly")
        outcome = f"Needs {relation} {line:g} {name}."
    elif operator in {">", ">="}:
        outcome = f"Needs {floor(line) + 1 if operator == '>' else ceil(line)} or more {name}."
    elif operator in {"<", "<="}:
        outcome = f"Needs {ceil(line) - 1 if operator == '<' else floor(line)} or fewer {name}."
    else:
        outcome = f"Needs exactly {line:g} {name}."
    if operator in {">", "<"} and (float(line).is_integer() or stat == "minutes"):
        outcome += f" Exactly {line:g} can push under standard settlement. The actual quote supplies the rules."
    return outcome


def team_logo(settings, team):
    if not team:
        return ""
    key = "SAN" if team == "SAS" else team
    return media_html(settings, "team", key, f"{TEAMS.get(team, team)} wordmark", key)


def _team(settings, game, side):
    code = game[f"{side}_team"]
    score = game.get(f"{side}_score")
    score_text = f'<strong class="cp-score-team">{int(score)}</strong>' if score is not None and game.get("status") in {
        "in_progress", "final"} else ""
    return (f'<div class="cp-score-line"><div class="cp-team">{team_logo(settings, code)}'
            f'<div class="cp-score-team">{escape(code)} <span class="cp-meta">{escape(TEAMS.get(code, code))}</span></div></div>'
            f'{score_text}</div>')


def game_cards(games, records, settings, zone, injury_counts=None, forecasts=None):
    items = []
    for game in games:
        gid, status = game["game_id"], game["status"]
        record = records.get(gid, {})
        analyzed = sum(row.get("state") == "analyzed" for row in record.get("players", []))
        parts = [f"{analyzed} analyzed" if record else "Awaiting analysis"]
        if phase := GAME_PHASES.get(game.get("game_type")):
            parts.insert(0, phase)
        injuries = (injury_counts or {}).get(gid)
        if injuries is not None:
            parts.append(f"{injuries} listed injuries" if injuries else "No listed injuries")
        else:
            parts.append("Injury report unavailable")
        score = (forecasts or {}).get(gid)
        if score:
            line = f'{game["away_team"]} {pct(score["away_win"])} · {game["home_team"]} {pct(score["home_win"])}'
            forecast = f'<p class="cp-note">Experimental win estimates · {escape(line)}</p>'
        else:
            forecast = ""
        tag = chip(label(status), "warn" if status in {"postponed", "canceled"} else "good" if status == "in_progress" else "")
        items.append(f'<article class="cp-card"><div class="cp-card-top">{tag}'
                     f'<span class="cp-meta">{escape(time_label(game.get("tipoff_at"), zone))}</span></div>'
                     f'{_team(settings, game, "away")}{_team(settings, game, "home")}{forecast}<hr>'
                     f'<p class="cp-note">{escape(" · ".join(parts))}</p><div class="cp-card-footer">'
                     f'{link_to("View matchup", "games", action=True, game=gid)}</div></article>')
    if items:
        st.html('<div class="cp-scoreboard">' + "".join(items) + "</div>")


def _portrait(row, settings):
    person = row.get("player_name") or "Player"
    thumb = media_html(settings, "player", row["player_id"], f"{person} portrait", initials(person))
    team, opponent = row.get("team"), row.get("opponent")
    return (f'<div class="cp-card-top"><div class="cp-person">{thumb}<div>'
            f'<div class="cp-card-name">{escape(person)}</div><div class="cp-note">'
            f'{escape(str(team or "—"))} vs {escape(str(opponent or "—"))}</div></div></div>{team_logo(settings, team)}</div>')


def _spark(values):
    if not values:
        return ""
    ceiling = max(1.0, *(float(item["value"]) for item in values))
    bars = []
    for item in values:
        height = max(6, float(item["value"]) / ceiling * 100)
        tip = f'{item.get("date", "Appearance")} · {item["value"]:g} · {"Hit" if item.get("hit") else "Miss"}'
        bars.append(f'<i class="{"hit" if item.get("hit") else ""}" style="height:{height:.0f}%" title="{escape(tip)}"></i>')
    return f'<div class="cp-spark" role="img" aria-label="Verified recent results against this threshold">{"".join(bars)}</div>'


def _tone(row):
    role = row.get("validation_status", "unverified")
    classes = ["cp-card"]
    if role == "champion":
        classes.append("cp-champion")
    if role in {"shadow", "empirical_research"}:
        classes.append("cp-shadow")
    if row.get("availability") in {"uncertain", "confirmed_unavailable"}:
        classes.append("cp-uncertain")
    if any("stale" in str(reason).lower() for reason in row.get("cautions", ())):
        classes.append("cp-stale")
    return " ".join(classes)


def _availability(row):
    key = row.get("availability_evidence") or row.get("availability")
    return AVAIL.get(key, label(key, "Availability unknown"))


def _role(row):
    role = row.get("validation_status", "unverified")
    return chip(ROLE.get(role, label(role)), "good" if role == "champion" else
                "experiment" if role in {"shadow", "empirical_research"} else "")


def prediction_cards(rows, settings, zone):
    cards = []
    for row in rows:
        recent = row.get("recent_sample_size", 0)
        rates = f'{row.get("recent_hits", 0)}/{recent} recent hits' if recent else "Recent sample unavailable"
        projection = row.get("projection") or {}
        estimate = projection.get("expected", projection.get("mean"))
        probability = pct(row.get("probability"))
        caution = next(iter(row.get("cautions", [])), "")
        reason = next(iter(row.get("reasons", [])), "")
        quality = row.get("quality_score")
        quality_tag = "Strong input support" if quality is not None and quality >= .8 else "Review input support"
        footer = link_to("View research", "daily-research", action=True, player=row["player_id"], game=row.get("game_id"),
                         stat=row.get("stat"), threshold=row.get("threshold"), operator=row.get("operator"),
                         snapshot=row.get("snapshot_id"))
        meta = f'{time_label(row.get("tipoff_at"), zone)} · {_availability(row)}'
        market = row.get("market_assessment") or {}
        odds = market.get("american_odds")
        price = ""
        if odds is not None:
            source = "Actual quote" if market.get("price_kind") == "verified_quote" else "Reported quote"
            price = f'{source} {odds:+g} · Break-even {pct(market.get("break_even_probability"))}'
            if (edge := market.get("expected_unit_return")) is not None:
                price += f" · Expected return {edge:+.1%}"
        evidence = f'{rates} · {int(row.get("sample_size") or 0)} prior games'
        if estimate is not None:
            evidence += f' · {number(estimate)} projected'
        cards.append(f'<article class="{_tone(row)}">{_portrait(row, settings)}'
                     f'<div class="cp-pair">{_role(row)}{chip(quality_tag, "good" if quality_tag.startswith("Strong") else "warn")}</div>'
                     f'<div class="cp-score-line"><span class="cp-event">{escape(leg_label(row))}</span>'
                     f'<strong class="cp-prob" aria-label="Model probability {probability}">{probability}</strong></div>'
                     + (f'<p class="cp-note">{escape(required_outcome(row["stat"], row.get("operator") or ">=", row["threshold"]))}</p>'
                        if row.get("threshold") is not None else "")
                     + f'<p class="cp-note">{escape(evidence)}</p>{_spark(row.get("recent_values"))}'
                     + (f'<p class="cp-note">{escape(price)}</p>' if price else "")
                     + f'<p class="cp-note">{escape(meta)}</p>'
                     + (f'<p class="cp-meta">{escape(str(reason))}</p>' if reason else "")
                     + (f'<p class="cp-note cp-caution">{escape(str(caution))}</p>' if caution else "")
                     + f'<div class="cp-card-footer">{footer}<span class="cp-note">'
                     f'{escape(time_label(row.get("cutoff_at"), zone, full=True))}</span></div></article>')
    if cards:
        st.html('<div class="cp-card-grid">' + "".join(cards) + "</div>")


def combination_cards(rows, settings, zone):
    cards = []
    for row in rows:
        legs = row.get("leg_details") or row["legs"]
        lines = "".join(f'<li><span>{escape(leg_label(leg, short=True))}</span><strong>{pct(leg.get("probability"))}</strong></li>'
                        for leg in legs)
        probability = pct(row.get("probability"))
        history = f'{pct(row.get("historical_joint"))} historical · {row.get("own_games", 0)} prior games'
        issue = next(iter(row.get("paper_reasons", [])), None)
        interval = row.get("donor_interval")
        interval_text = f' · Support {pct(interval[0])}–{pct(interval[1])}' if interval else ""
        flags = f'{row.get("selection_label", "Research preview")} · {time_label(row.get("tipoff_at"), zone)}'
        if issue:
            flags += f" · {label(issue)}"
        token = "|".join(f'{leg["stat"]}:{leg["operator"]}:{leg["threshold"]:g}' for leg in row["legs"])
        cards.append(f'<article class="{_tone(row)}">{_portrait(row, settings)}<div class="cp-pair">{_role(row)}'
                     f'{chip(f"{len(legs)} legs")}</div><ul>{lines}</ul><div class="cp-score-line">'
                     f'<span class="cp-event">Joint probability</span><strong class="cp-prob">{probability}</strong></div>'
                     f'<p class="cp-note">{escape(history + interval_text)}</p><p class="cp-note">{escape(flags)}</p>'
                     f'<div class="cp-card-footer">{link_to("View full analysis", "combinations", action=True, player=row["player_id"], game=row.get("game_id"), legs=token)}'
                     f'<span class="cp-note">{escape(time_label(row.get("data_cutoff"), zone, full=True))}</span></div></article>')
    if cards:
        st.html('<div class="cp-card-grid">' + "".join(cards) + "</div>")
