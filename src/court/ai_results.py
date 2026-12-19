"""Present the archived Phase 5.1 decision and its verified evidence."""

from collections import defaultdict
from html import escape
from math import isfinite
from numbers import Real

import pandas as pd
import streamlit as st

from src.court.components import AVAIL, chip, empty, initials, label, number, pct, section, team_logo, time_label
from src.court.data import STATS, TEAMS
from src.court.full_slate import MARKETS, describe_leg
from src.court.media import media_html
from src.court.research import _copy
from src.phase1.storage import timestamp
from src.phase5.report import STATUS_TEXT, export_json
from src.phase5.settings import MODES

SETTLEMENT_LABELS = {"pending": "Awaiting verified results", "partial": "Partially settled", "won": "Successful",
                     "lost": "Unsuccessful", "push": "Pushed", "void": "Voided", "unavailable": "Unavailable"}
SETTLEMENT_TONES = {"won": "good", "lost": "warn", "push": "", "void": ""}
ROUNDS = {1: "Independent findings", 2: "Shared findings", 3: "Challenges and responses", 4: "Head Analyst decision"}


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("finding") or value.get("text") or value.get("summary") or value.get("reason") or ""
    return ""


def _safe(value):
    return escape(str(value))


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _interval(values, formatter):
    if isinstance(values, dict):
        values = (values.get("lower"), values.get("upper"))
    if isinstance(values, (list, tuple)) and len(values) == 2 and all(map(_finite, values)):
        return "–".join(formatter(value) for value in values)
    return None


def _price(value, *, offered=False):
    if isinstance(value, dict):
        if offered and value.get("price_kind") != "verified_quote" and value.get("verified") is not True:
            return "Unavailable"
        american = value.get("american", value.get("american_odds", value.get("model_fair_american")))
        decimal = value.get("decimal", value.get("decimal_odds", value.get("model_fair_decimal")))
        price = f"{american:+g}" if _finite(american) else f"{decimal:.2f} decimal" if _finite(decimal) else "Unavailable"
        provider = value.get("sportsbook") or value.get("bookmaker")
        return f"{price} · {provider}" if offered and provider and price != "Unavailable" else price
    if _finite(value) and not offered:
        return f"{value:.2f} decimal"
    return "Unavailable"


def _market(leg):
    stat = leg.get("stat")
    return (STATS.get(stat, label(stat)) if (leg.get("market_type") == "player_prop" and stat)
            else MARKETS.get(leg.get("market_type"), label(leg.get("market_type"))))


def _condition(leg):
    try:
        return describe_leg(leg)
    except (KeyError, ValueError, TypeError):
        return leg.get("condition") or leg.get("title") or leg.get("label") or _market(leg)


def _leg_id(leg):
    return tuple(leg.get(key) for key in ("game_id", "market_type", "stat", "threshold", "operator", "team_id", "player_id"))


def _leg_html(leg, grade, settings, zone):
    team, opponent = leg.get("team"), leg.get("opponent")
    name = leg.get("player_name") or leg.get("name") or TEAMS.get(team, team) or leg.get("matchup") or "Game total"
    media = (media_html(settings, "player", leg["player_id"], f"{name} portrait", initials(name), eager=True)
             if leg.get("player_id") else "")
    if not media.startswith("<img"):
        media = team_logo(settings, team or leg.get("home_team")) or media
    venue = f"{team} vs {opponent}" if team and opponent else leg.get("matchup") or team or opponent
    clock = time_label(leg.get("tipoff_at"), zone, full=True)
    context = " · ".join(part for part in (venue, clock) if part)
    state = leg.get("validation_status")
    model = STATUS_TEXT.get(state, label(state))
    availability = leg.get("availability")
    status = AVAIL.get(availability, label(availability, "Availability unavailable")) if leg.get("player_id") else ""
    model_context = " · ".join(part for part in (model, status) if part)
    projected = leg.get("expected", leg.get("expected_value"))
    span = _interval(leg.get("interval") or leg.get("expected_interval"), lambda value: number(value))
    market = leg.get("market_type")
    measure = " scoring margin" if market in {"moneyline", "spread"} else " points" if market in {"team_total", "game_total"} else ""
    expected = f"Expected{measure} {number(projected)}" if _finite(projected) else "Expected outcome unavailable"
    if span:
        expected += f" · Range {span}"
    if _finite(grade.get("actual_value")):
        expected += f' · Actual {grade["actual_value"]:g}'
    outcome = grade.get("status")
    outcome_html = chip(SETTLEMENT_LABELS.get(outcome, label(outcome)), SETTLEMENT_TONES.get(outcome, "")) if outcome else ""
    return (f'<li class="cp-ai-leg"><div class="cp-ai-leg-person">{media}<div><strong>{_safe(name)}</strong>'
            f'<span class="cp-ai-leg-small">{_safe(context)}</span></div></div>'
            f'<div class="cp-ai-condition"><strong>{_safe(_condition(leg))}</strong><span class="cp-ai-leg-small">'
            f'{_safe(_market(leg))} · {_safe(expected)}</span><span class="cp-ai-leg-status">{_safe(model_context)}</span></div>'
            f'<div class="cp-ai-leg-p"><strong>{pct(leg.get("probability"))}</strong>{outcome_html}</div></li>')


def combination_html(combination, settings, zone, *, grade=None, published_at=None, validated=False,
                     registration_state=None, archived=False, mode=None):
    """Render original marginals and simulation values, with optional postgame receipts."""
    grade = grade or {}
    legs = combination.get("legs") or ()
    by_leg = {_leg_id(leg): leg for leg in grade.get("legs", ())}
    rows = "".join(_leg_html(leg, by_leg.get(_leg_id(leg), {}), settings, zone) for leg in legs)
    designation = ("Validated combination" if validated else "Unendorsed paper research"
                   if combination.get("validated_combination") else "Experimental paper research")
    title = combination.get("title") or ("Final combination" if validated else "Research combination")
    if grade:
        result = SETTLEMENT_LABELS.get(grade.get("status"), label(grade.get("status")))
    elif published_at:
        result = SETTLEMENT_LABELS["pending"]
    else:
        result = registration_state or "Archive-only research"
    reviewed_at = combination.get("prediction_timestamp")
    stamp = published_at or reviewed_at or combination.get("cutoff_at")
    when = time_label(stamp, zone, full=True)
    fields = (
        ("Model-implied fair odds", _price(combination.get("fair_odds"))),
        ("Verified market odds", _price(combination.get("market_odds"), offered=True)),
        ("Simulations", f'{combination["simulations"]:,}' if type(combination.get("simulations")) is int else "Unavailable"),
        ("Sampling interval", _interval(combination.get("sampling_interval"), pct) or "Unavailable"),
    )
    metrics = "".join(f'<div class="cp-ai-metric"><span>{_safe(key)}</span><strong>{_safe(value)}</strong></div>' for key, value in fields)
    style = " cp-ai-validated" if validated else ""
    tag = chip(designation, "good" if validated else "experiment")
    when_text = f'{"Published" if published_at else "Reviewed" if reviewed_at else "Evidence cutoff"} {when}' if stamp else ""
    summary = " · ".join(part for part in (result, when_text, MODES.get(mode)) if part)
    return (f'<article class="cp-ai-result{style}"><div class="cp-ai-result-header"><div>'
            f'<div class="cp-pair">{tag}{chip(f"{len(legs)} conditions")}</div><h3>{_safe(title)}</h3>'
            f'<p>{_safe(summary)}</p></div><div class="cp-ai-joint"><strong>{pct(combination.get("probability"))}</strong>'
            f'<span>Joint probability</span></div></div><div class="cp-ai-metrics">{metrics}</div>'
            f'<ul class="cp-ai-legs">{rows}</ul>'
            + (f'<div class="cp-ai-post">{_safe(combination["model_version"])}</div>'
               if archived and combination.get("model_version") else "") + "</article>")


def _forecast_parts(saved, case):
    publication = saved.get("publication") or {}
    settlement = saved.get("settlement") or {}
    identity = case.get("id")
    grade = next((row for row in settlement.get("forecasts", ()) if row.get("id") == identity), None)
    current = next((row for row in publication.get("forecasts", ()) if row.get("id") == identity), None)
    excluded = next((row for row in publication.get("excluded", ()) if row.get("section") == "forecasts"
                     and (row.get("original") or {}).get("id") == identity), None)
    reason = (excluded or {}).get("reason") or ""
    registration = ("Tipoff passed before publication" if reason.startswith("published_at_or_after")
                    else "Pregame registration unavailable" if excluded else None)
    return {"grade": grade, "published_at": publication.get("published_at") if current else None,
            "registration_state": registration}


def render_final(saved, data):
    section("AI's Best Research Prediction")
    if not saved:
        empty("Ready for your next analysis", "Run AI Analysis to review the upcoming slate.")
        return None
    report = saved.get("report") or {}
    final = report.get("final_prediction")
    if not final:
        note = ("Open the saved research below." if saved["status"] == "completed"
                else "The archive contains the available analysis checkpoints.")
        empty("Combination awaiting a completed review", note)
        return None
    primary = final.get("primary")
    alternatives = final.get("alternatives") or ()
    best = primary or next(iter(alternatives), None)
    if not primary:
        reasons = tuple(filter(None, (_text(value) for value in (final.get("reasons") or ()))))
        detail = " ".join(reasons[:2])
        st.html('<article class="cp-ai-abstention"><h3>No Validated Combination Available</h3>'
                f'{f"<p>{_safe(detail)}</p>" if detail else ""}</article>')
    if best:
        mode = saved.get("request", {}).get("mode")
        st.html(combination_html(best, data.settings, data.zone, validated=bool(primary), mode=mode, **_forecast_parts(saved, best)))
        a, b, c = st.columns(3)
        with a:
            title = best.get("title") or "CourtPredict research combination"
            text = "\n".join([title, *(f'{_condition(leg)} · {pct(leg.get("probability"))}' for leg in best["legs"]),
                              f'Joint model estimate {pct(best.get("probability"))}',
                              "Paper research" if not primary else "Validated research"])
            _copy(text, key="ai-combination", button_label="Copy Combination")
        b.button("View Full Research", on_click=lambda: st.session_state.update(cp_ai_open="report"))
        c.button("View Analyst Discussion", on_click=lambda: st.session_state.update(cp_ai_open="discussion"))
    more = alternatives if primary else alternatives[1:]
    if more:
        with st.expander("Alternative research combinations"):
            for case in more:
                st.html(combination_html(case, data.settings, data.zone, **_forecast_parts(saved, case)))
    _summary(final)
    return best


def _summary(final):
    summary = _text(final.get("summary"))
    contradictions = list(filter(None, (_text(value) for value in (final.get("contradictions") or ()))))
    if summary:
        for reason in final.get("reasons") or ():
            summary = summary.removeprefix(reason).strip()
        if summary in contradictions:
            summary = ""
    agreement = final.get("agreement")
    if not (summary or contradictions or agreement):
        return
    section("Head Analyst’s summary")
    finding = f'<p>{_safe(summary)}</p>' if summary else ""
    if isinstance(agreement, dict):
        agreement = agreement.get("summary") or " · ".join(
            f"{label(key)} {value}" for key, value in agreement.items() if type(value) in {int, str})
    if agreement:
        finding += f'<p><strong>Analyst agreement</strong> · {_safe(agreement)}</p>'
    if contradictions:
        finding += f'<p><strong>Key risks</strong> · {_safe(" ".join(contradictions[:3]))}</p>'
    st.html(f'<div class="cp-ai-summary">{finding}</div>')


def _supporting(report, best):
    if not best:
        return
    snapshot = report.get("snapshot") or {}
    evidence = snapshot.get("evidence") or {}
    candidate = next((row for row in snapshot.get("candidates", ()) if row.get("id") == best.get("id")), {})
    priority = {"recent_hit_rates", "season_hit_rate", "projected_minutes", "model_forecasts", "opponent_defense",
                "availability", "joint_simulation"}
    refs = list(best.get("evidence_ids") or candidate.get("evidence_ids") or ())
    refs = [key for key in refs if key in evidence]
    refs.sort(key=lambda key: evidence[key].get("tool") not in priority)
    if refs:
        with st.expander("Supporting statistical evidence"):
            entries = []
            for key in refs[:12]:
                item = evidence[key]
                entries.append(f'<article><strong>{_safe(item.get("label", "Verified evidence"))}</strong>'
                               f'<p>{_safe(item.get("text", ""))}</p></article>')
            st.html(f'<div class="cp-ai-timeline">{"".join(entries)}</div>')


def _discussion(analysis, evidence, key):
    messages = analysis.get("discussion") or ()
    if not messages:
        return
    disagreements = analysis.get("disagreements") or ()
    challenge_states = {item.get("challenge_id", item.get("id")): item.get("status") for item in disagreements}
    with st.expander("Analyst discussion and disagreements",
                     expanded=key == "latest" and st.session_state.get("cp_ai_open") == "discussion"):
        available = tuple(stage for stage in ROUNDS if any(message.get("round") == stage for message in messages))
        chosen = st.selectbox("Discussion stage", available, format_func=ROUNDS.get,
                              index=available.index(3) if 3 in available else 0, key=f"cp-ai-round-{key}") if available else None
        entries = []
        for message in (row for row in messages if chosen is None or row.get("round") == chosen):
            title = message.get("role") or label(message.get("agent_id"), "Analyst")
            finding = _text(message) or _text(message.get("conclusion"))
            if not finding:
                continue
            challenge = message.get("challenge_id") or message.get("id")
            status = challenge_states.get(challenge) or message.get("status")
            role_type = label(message.get("kind", message.get("type")), "Finding")
            verification = "Verified evidence" if message.get("verified") else "Research observation"
            refs = message.get("evidence_ids") or ()
            verify = "; ".join(f'{ref} · {evidence.get(ref, {}).get("label", "Archived reference")}' for ref in refs)
            entries.append(f'<article><strong>{_safe(title)}</strong> {chip(role_type)}'
                           + (f' {chip(label(status), "warn" if status in {"unresolved", "open"} else "")}' if status else "")
                           + f'<p>{_safe(finding)}</p><aside>{_safe(verification)}'
                           + (f" · {_safe(verify)}" if verify else "") + '</aside></article>')
        if entries:
            st.html(f'<div class="cp-ai-timeline">{"".join(entries)}</div>')
        else:
            st.caption("No evidence-backed discussion was recorded for this stage.")


def _simulation(case):
    if not case:
        return
    with st.expander("Simulations and model diagnostics"):
        independence = case.get("independence_probability", case.get("independence"))
        st.markdown(f'**Joint probability** {pct(case.get("probability"))} · '
                    f'**Assuming independence** {pct(independence)}')
        st.caption("The sampling interval describes Monte Carlo variation. It does not measure forecast error.")
        if case.get("model_version"):
            st.caption(f'Joint model {case["model_version"]}')
        if bounds := _interval(case.get("cross_game_dependence_bounds"), pct):
            st.caption(f'Cross-game dependence bounds {bounds}')
        if settlement := case.get("settlement_rules"):
            st.caption(settlement)
        for assumption in case.get("assumptions") or ():
            st.markdown(f"- {_text(assumption)}")
        for leg in case.get("legs", ()):
            projected_minutes = leg.get("minutes") or {}
            expected_minutes = projected_minutes.get("expected")
            minutes = f' · Expected minutes {number(expected_minutes)}' if _finite(expected_minutes) else ""
            if minutes_range := _interval(projected_minutes.get("interval"), number):
                minutes += f' · Minutes range {minutes_range}'
            st.caption(f'{_condition(leg)} · {pct(leg.get("probability"))}{minutes}')


def _memory(analysis):
    rows_by_role = analysis.get("memory") or {}
    if not rows_by_role:
        return
    with st.expander("Historical memory retrieved"):
        rendered = False
        for role, packet in rows_by_role.items():
            if isinstance(packet, dict):
                packet = [item for items in packet.values() if isinstance(items, list) for item in items
                          if isinstance(item, dict)]
            if not packet:
                continue
            st.markdown(f"**{label(role)}**")
            rendered = _memory_entries(packet, role=role) or rendered
        if not rendered:
            st.caption("The saved run recorded no applicable memory disclosures.")


def _memory_entries(packet, *, role=None, limit=6):
    seen, rendered = set(), False
    for item in packet:
        if not isinstance(item, dict):
            continue
        claim = _text(item.get("claim")) or _text(item) or item.get("title")
        identity = item.get("memory_id") or claim
        if not claim or identity in seen:
            continue
        seen.add(identity)
        details = [label(item[field]) for field in ("evaluation_status", "reliability")
                   if isinstance(item.get(field), (str, int, float))]
        if owner := item.get("agent_id"):
            details.insert(0, "Individual memory" if owner == role else f"Shared by {label(owner)}" if role else label(owner))
        observed = item.get("observed") or {}
        if isinstance(observed, dict) and _finite(observed.get("actual")):
            details.append(f'Observed {observed["actual"]:g}')
        if item.get("counterexamples"):
            details.append(f'{len(item["counterexamples"])} counterexample receipts')
        st.markdown(f"- {claim}" + (f' · {" · ".join(details)}' if details else ""))
        rendered = True
        if len(seen) >= limit:
            break
    return rendered


def _downloads(saved, report, suffix):
    if not report.get("markdown"):
        return
    identity = saved["id"]
    controls = st.columns(3)
    controls[0].download_button("Download Markdown", report["markdown"], f"courtpredict-{identity}.md",
                                "text/markdown", on_click="ignore", key=f"cp-ai-md-{suffix}")
    controls[1].download_button("Download text", report.get("text", report["markdown"]), f"courtpredict-{identity}.txt",
                                "text/plain", on_click="ignore", key=f"cp-ai-txt-{suffix}")
    controls[2].download_button("Download JSON", export_json(saved | {"report": report}), f"courtpredict-{identity}.json",
                                "application/json", on_click="ignore", key=f"cp-ai-json-{suffix}")
    _copy(report["markdown"], key=suffix)


def render_details(saved, best, *, suffix="latest", archive=False):
    if not saved:
        return
    report = saved.get("report") or {}
    analysis = report.get("analysis") or {}
    if not archive:
        _supporting(report, best)
    if best and best.get("leg_research"):
        with st.expander("Basketball evidence by condition"):
            for leg in best["leg_research"]:
                st.markdown(f'**{_safe(leg.get("condition") or "Condition")}**')
                for group in ("supporting", "context", "contradicting"):
                    for row in leg[group]:
                        st.write(row["text"])
                        st.caption(f'{label(group)} · {row["id"]}')
    if report.get("markdown"):
        with st.expander("Original research report" if archive else "Individual condition research",
                         expanded=not archive and st.session_state.get("cp_ai_open") == "report"):
            _downloads(saved, report, suffix)
            st.markdown(report["markdown"])
    _discussion(analysis, (report.get("snapshot") or {}).get("evidence") or {}, suffix)
    _simulation(best)
    _memory(analysis)
    with st.expander("Postgame evidence" if archive else "Technical execution details"):
        settlement = saved.get("settlement") or {}
        if settlement:
            st.json(settlement)
        if not archive:
            metrics = report.get("metrics") or {}
            charge = metrics.get("shared_collection_transports", 0)
            st.caption(f'External basketball requests · Direct {metrics.get("direct_external_requests", 0)} · '
                       f'Shared collection {charge if charge is not None else "Awaiting receipt"}')
            if metrics:
                st.json(metrics)
            diagnostics = [event.get("payload", {}).get("message") for event in saved.get("events", ())
                           if event.get("event") == "diagnostic"]
            if diagnostics:
                st.caption(diagnostics[-1])


def _history_state(row):
    grade = row.get("grade") or {}
    return grade.get("status") or ("pending" if row.get("published_at") else "archive")


def _day(row, zone):
    return timestamp(row["created_at"]).tz_convert(zone).date()


def _model_label(row):
    model = row["request"].get("model", "Unavailable")
    version = (row.get("model_digest") or "")[:8]
    fragments = [model, version, row["combination"].get("model_version")]
    return " · ".join(str(part) for part in fragments if part)


def _sample_calibration(rows, zone):
    """Count one verified combination per non-overlapping set of games."""
    used_games, days = set(), defaultdict(list)
    for row in sorted(rows, key=lambda item: (item.get("published_at") or "", item["kind"] != "primary")):
        probability = row["combination"].get("probability")
        grade = row.get("grade") or {}
        games = {leg.get("game_id") for leg in row["combination"].get("legs", ()) if leg.get("game_id")}
        if _history_state(row) not in {"won", "lost"} or not _finite(probability) or not games or games & used_games:
            continue
        used_games.update(games)
        days[_day(row, zone)].append((probability, int(grade["status"] == "won")))
    pairs = [pair for day in days.values() for pair in day]
    return pairs, days


def render_history(store, data):
    section("AI Prediction History")
    rows = store.prediction_history()
    if not rows:
        empty("No AI combinations archived", "Completed combination research will appear here with its original odds and settlement.")
        return
    st.caption(f'{len(rows)} saved combinations in the latest research sessions')
    date_label = lambda row: _day(row, data.zone)
    with st.expander("Filter AI predictions"):
        a, b = st.columns(2)
        since = a.date_input("From date", value=None)
        until = b.date_input("Through date", value=None)
        a, b, c, d = st.columns(4)
        categories = tuple(sorted({_market(leg) for row in rows for leg in row["combination"].get("legs", ())}))
        market = a.selectbox("Statistical category", (None, *categories), format_func=lambda value: value or "All categories")
        mode = b.selectbox("Analysis mode", (None, *MODES), format_func=lambda value: MODES.get(value, "All modes"))
        model = c.selectbox("Model version", (None, *sorted({_model_label(row) for row in rows})),
                            format_func=lambda value: value or "All models")
        status = d.selectbox("Evaluation status", (None, *SETTLEMENT_LABELS, "archive"),
                             format_func=lambda value: SETTLEMENT_LABELS.get(value, "Archive only" if value else "All results"))
    visible = [row for row in rows if (since is None or date_label(row) >= since)
               and (until is None or date_label(row) <= until)
               and (not market or any(_market(leg) == market for leg in row["combination"].get("legs", ())))
               and (not mode or row["request"].get("mode") == mode)
               and (not model or _model_label(row) == model)
               and (not status or _history_state(row) == status)]
    if not visible:
        st.caption("No combinations match these filters.")
        return
    pairs, days = _sample_calibration(visible, data.zone)
    with st.expander("Observed results and calibration"):
        if pairs:
            count = len(pairs)
            actual, expected = sum(y for _, y in pairs) / count, sum(p for p, _ in pairs) / count
            brier = sum((p - y) ** 2 for p, y in pairs) / count
            st.markdown(f"**{count} combinations** · Observed {actual:.1%} · Expected {expected:.1%} · Brier {brier:.3f}")
            if len(days) > 1:
                data_points = [{"Date": day, "Observed": sum(y for _, y in group) / len(group),
                                "Model estimate": sum(p for p, _ in group) / len(group)} for day, group in sorted(days.items())]
                st.line_chart(pd.DataFrame(data_points), x="Date", y=["Observed", "Model estimate"], y_label="Rate")
            st.caption("The sample uses the first published combination for overlapping game sets and verified wins and losses.")
        else:
            st.caption("Calibration will appear after verified results arrive.")
    def describe(index):
        row = visible[index]
        stamp = time_label(row["created_at"], data.zone, full=True)
        identity = row["combination"].get("title") or f'{len(row["combination"].get("legs", ()))} conditions'
        state = SETTLEMENT_LABELS.get(_history_state(row), "Archive only")
        return f'{stamp} · {identity} · {state}'

    selected = visible[st.selectbox("Saved combination", range(len(visible)), format_func=describe)]
    case = selected["combination"]
    st.html(combination_html(case, data.settings, data.zone, grade=selected["grade"],
                             published_at=selected["published_at"], validated=selected["kind"] == "primary", archived=True,
                             mode=selected["request"].get("mode")))
    saved = store.get(selected["run_id"], events=False)
    if saved:
        render_details(saved, case, suffix="history", archive=True)
        from src.court.ai_learning import render_postgame
        from src.phase5.memory import run_memory

        render_postgame(store, selected["run_id"], data.zone, case_id=case["id"])
        lessons = [item for item in run_memory(store, selected["run_id"], at=data.now)
                   if item.get("candidate_id") == case["id"]]
        if lessons:
            with st.expander("Lessons recorded in memory"):
                _memory_entries(lessons, limit=12)
