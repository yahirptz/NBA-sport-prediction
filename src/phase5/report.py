"""Assemble verified evidence and analyst interpretations for display and export."""

from collections import defaultdict
from html import escape, unescape
import json
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.phase1.storage import timestamp
from src.phase5.settings import MODES


STATUS_TEXT = {
    "validated_production": "Validated production", "frozen_reference": "Validated production",
    "champion": "Validated production", "shadow": "Experimental shadow",
    "experimental": "Experimental research", "experimental_research": "Experimental research",
    "abstained": "Endorsement withheld", "unavailable": "Unavailable",
}
TOOL_SECTIONS = {
    "model_forecasts": "Statistical model and readiness", "player_statistics": "Statistical profile",
    "recent_hit_rates": "Recent performance", "season_hit_rate": "Season performance",
    "opponent_defense": "Opponent defense", "matchup_history": "Matchup, venue and rest",
    "availability": "Availability and lineup", "teammate_absence": "Teammate availability",
    "projected_minutes": "Projected minutes", "opportunities": "Offensive and on-court opportunities",
    "court_zones": "Shooting locations", "joint_simulation": "Joint simulation",
    "research_memory": "Prior evaluations and failures",
}
QUICK_LIMITS = {
    "model_forecasts": 3, "player_statistics": 2, "season_hit_rate": 1,
    "matchup_history": 1, "opponent_defense": 1, "availability": 2,
    "teammate_absence": 1, "projected_minutes": 1, "opportunities": 1,
    "court_zones": 1, "research_memory": 1,
}


def _report_time(value, zone):
    if not value:
        return "Time unavailable"
    try:
        local = timestamp(value).tz_convert(ZoneInfo(zone))
        return local.strftime("%b %d · %I:%M %p %Z").replace("· 0", "· ")
    except (TypeError, ValueError, ZoneInfoNotFoundError):
        return str(value)


def _format_value(value):
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.4g}"
    if value is None:
        return "Unavailable"
    if isinstance(value, dict):
        return ", ".join(f'{key.replace("_", " ")} {_format_value(part)}' for key, part in value.items())
    if isinstance(value, list):
        return ", ".join(map(_format_value, value))
    return str(value)


def _inline(value):
    cleaned = re.sub(r"[\r\n]+", " ", str(value)).strip()
    return escape(cleaned, quote=False).replace("[", r"\[").replace("]", r"\]")


def _evidence_line(row):
    provenance = row.get("provenance", {})
    label = row.get("label") or row.get("metric") or "Evidence"
    detail = row.get("text") or _format_value(row.get("value"))
    refs = row.get("source") or (provenance.get("source") if isinstance(provenance, dict) else provenance)
    return f'- **{_inline(label)}** · {_inline(detail)}' + (f' · {_inline(refs)}' if refs else "")


def _findings(analysis, condition):
    for analyst, result in analysis.get("analysts", {}).items():
        if analyst == "head" or not isinstance(result, dict):
            continue
        for row in result.get("conditions", []):
            if row.get("candidate_id") == condition:
                yield analyst, row


def _spoken(entry):
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        return entry.get("text") or entry.get("finding") or entry.get("statement")
    return None


def _conclusion(entry):
    wording = _spoken(entry)
    if wording and wording.strip().casefold().rstrip(".") != "use short basketball prose":
        return wording
    return None


def _combination_lines(card, zone, *, experimental=False):
    title = ("Experimental paper combination" if experimental else
             "Paper alternative with validated model estimates" if card.get("research_only") else
             "Validated statistical combination")
    lines = [f"### {title}", "",
             f'**{len(card["legs"])} conditions · Estimated joint probability {card["probability"]:.1%}**', ""]
    for leg in card["legs"]:
        line = leg.get("condition") or leg.get("name") or "Saved statistical condition"
        probability = leg.get("probability")
        odds = f"{probability:.1%}" if isinstance(probability, (int, float)) else "Probability unavailable"
        expected = leg.get("expected")
        detail = [odds, _report_time(leg.get("tipoff_at"), zone)]
        if isinstance(expected, (int, float)):
            detail.insert(1, f"Projected {expected:.2f}")
        if leg.get("availability"):
            detail.append(str(leg["availability"]).replace("_", " "))
        lines.append(f'- **{_inline(line)}** · {_inline(" · ".join(detail))}')
    if card.get("simulations"):
        lines.append(f'- **Scenario draws** · {card["simulations"]:,} per game')
    independence = card.get("independence_probability")
    if isinstance(independence, (int, float)):
        lines.append(f"- **Independence comparison** · {independence:.1%}")
    if card.get("sampling_interval"):
        low, high = card["sampling_interval"]
        lines.append(f"- **Monte Carlo sampling interval** · {low:.1%}–{high:.1%}")
    fair, market = card.get("fair_odds") or {}, card.get("market_odds") or {}
    if fair.get("decimal"):
        lines.append(f'- **Model-implied fair odds** · {fair["decimal"]:.2f} decimal')
    if market.get("price_kind") == "verified_quote":
        lines.append(f'- **Verified market odds at the evidence cutoff** · '
                     f'{_inline(market["bookmaker"])} · {market["decimal_odds"]:.2f} decimal')
    else:
        lines.append("- Verified exact market odds unavailable at the evidence cutoff.")
    for assumption in card.get("assumptions") or ():
        lines.append(f"- {_inline(assumption)}")
    return [*lines, ""]


def _final_lines(final, zone):
    lines = ["## AI's Final Prediction", ""]
    primary = final.get("primary")
    if primary:
        lines += _combination_lines(primary, zone)
    else:
        lines += ["**No Validated Combination Available**", ""]
        lines += [f'- {_inline(reason)}' for reason in final.get("reasons", ())]
        lines.append("")
    alternatives = final.get("alternatives") or ()
    if alternatives:
        lines += ["## Alternative research combinations", ""]
        for card in alternatives:
            lines += _combination_lines(card, zone, experimental=not card.get("validated_combination"))
    if final.get("summary"):
        lines += ["## Head Analyst assessment", "", _inline(final["summary"]), ""]
    if final.get("contradictions"):
        lines += ["### Important contradictory evidence", ""]
        lines += [f'- {_inline(item)}' for item in final["contradictions"]]
        lines.append("")
    featured = primary or next(iter(alternatives), {})
    if featured.get("leg_research"):
        lines += ["### Basketball evidence by condition", ""]
        for leg in featured["leg_research"]:
            lines += [f'**{_inline(leg.get("condition") or "Condition")}**', ""]
            for group in ("supporting", "context", "contradicting"):
                lines.extend(_evidence_line(row) for row in leg[group])
            lines.append("")
    return lines


def reconcile_publication(report, publication, request):
    """Keep the archived headline aligned with the forecasts that passed the commit-time gates."""
    final = report.get("final_prediction")
    if not final:
        return report
    ids = {row["id"] for row in publication["forecasts"] if row.get("consolidated_prediction")}
    primary = final.get("primary")
    alternatives = final.get("alternatives") or []
    retained = [card for card in alternatives if card["id"] in ids]
    lost_headline = primary is not None and primary["id"] not in ids
    if not lost_headline and len(alternatives) == len(retained):
        return report
    reason = "One or more draft combinations could not be registered at the pregame publication cutoff."
    corrected = final | {"alternatives": retained}
    if lost_headline or (not primary and alternatives and alternatives[0]["id"] not in ids):
        featured = retained[0] if retained else {}
        corrected |= {"primary": None, "status": "abstained", "reasons": [reason],
                      "summary": featured.get("summary") or reason,
                      "agreement": featured.get("agreement", {}), "contradictions": featured.get("contradictions", [])}
    analysis = (report.get("analysis") or {}) | {"final_prediction": corrected}
    if report.get("snapshot") and report.get("markdown"):
        generated = render_report(report["snapshot"], analysis, request, status=report.get("status", "completed"),
                                  model_info=report.get("model"), refresh=report.get("refresh"))
        return report | generated
    return report | {"final_prediction": corrected, "analysis": analysis}


def render_report(snapshot, results, request, *, status="completed", model_info=None, refresh=None):
    """Only frozen Python evidence renders numbers. Analyst prose is displayed separately."""
    games = snapshot.get("games", ())
    candidates = snapshot.get("candidates", ())
    evidence = snapshot.get("evidence", {})
    zone = snapshot.get("timezone", "America/Chicago")
    quick = request["mode"] == "quick"
    cutoff = _report_time(snapshot.get("cutoff_at"), zone)
    lines = [
        "# CourtPredict AI basketball research", "",
        f'`{MODES[request["mode"]]}` · `{_inline(request["model"])}` · {_inline(cutoff)}',
        "", "Research probabilities are conditional on the saved model inputs. Automatic selections are paper testing.", "",
    ]
    if status != "completed":
        lines += [f'**Incomplete report** · {_inline(status.replace("_", " "))}', ""]
    final = results.get("final_prediction")
    if final:
        lines += _final_lines(final, zone)
    if games:
        lines += ["## Slate", ""]
        for game in games:
            away = game.get("away_team", game.get("away", "Away"))
            home = game.get("home_team", game.get("home", "Home"))
            tipoff = _report_time(game.get("tipoff_at"), zone)
            lines.append(f'- **{_inline(away)} at {_inline(home)}** · {_inline(tipoff)}')
        lines.append("")
    if not candidates:
        lines += ["## Research assessment", "", "The screening pass found insufficient candidate evidence. The saved slate remains available.", ""]
    head = results.get("head") or {}
    heads = {row.get("candidate_id"): row for row in head.get("conditions", ())} if isinstance(head, dict) else {}
    for candidate in candidates:
        identity = candidate["id"]
        title = candidate.get("title") or candidate.get("label") or identity
        lines += [f'## {_inline(title)}', ""]
        state = candidate.get("readiness") or candidate.get("validation_status") or candidate.get("status")
        if state:
            lines.extend([f'**{_inline(STATUS_TEXT.get(state, str(state).replace("_", " ").capitalize()))}**', ""])
        references = list(dict.fromkeys(candidate.get("evidence_ids", ())))
        rows = [evidence[key] for key in references if key in evidence]
        grouped = defaultdict(list)
        for row in rows:
            section = TOOL_SECTIONS.get(row.get("tool")) or row.get("kind", "Verified evidence")
            grouped[section].append(row)
        for name, items in grouped.items():
            if quick:
                limit = QUICK_LIMITS.get(items[0].get("tool"), len(items))
                if items[0].get("tool") == "model_forecasts":
                    primary = {"Saved statistical probability", "Exact model calibration", "Exact-line comparison model"}
                    items = sorted(items, key=lambda row: row.get("label") not in primary)
                items = items[:limit]
            lines += [f'### {_inline(str(name).replace("_", " "))}', ""]
            lines.extend(_evidence_line(item) for item in items)
            lines.append("")
        sides = defaultdict(list)
        conclusions = []
        for analyst, row in _findings(results, identity):
            for kind in ("supporting", "contradicting", "uncertainties", "missing"):
                for entry in row.get(kind, ()) or ():
                    if kind in {"supporting", "contradicting"} and isinstance(entry, str):
                        wording = (evidence.get(entry) or {}).get("text")
                    else:
                        wording = _spoken(entry)
                    if wording:
                        sides[kind].append((analyst, wording))
            if wording := _spoken(row.get("conclusion")):
                conclusions.append((analyst, wording))
        for kind, title in (("supporting", "Supporting findings"), ("contradicting", "Contradicting findings"),
                            ("uncertainties", "Uncertainty"), ("missing", "Missing evidence")):
            entries = list(dict.fromkeys(sides.get(kind, ())))[:2 if quick else 8]
            if entries:
                lines += [f"### {title}", ""]
                lines.extend(f'- **{_inline(name.replace("_", " ").capitalize())}** · {_inline(text)}' for name, text in entries)
                lines.append("")
        if not sides["contradicting"]:
            counterpoint = next((row for row in rows if row.get("stance") == "contradicting"), None)
            if counterpoint:
                lines += ["### Contradicting evidence", "", _evidence_line(counterpoint), ""]
        skeptical = next((row for analyst, row in _findings(results, identity)
                          if analyst == "skeptic" and row.get("assessment") == "reject"), None)
        if skeptical:
            lines += ["**Skeptic assessment · Research support insufficient**", ""]
        if outcome := _conclusion(heads.get(identity, {}).get("conclusion")):
            lines += ["### Research assessment", "", _inline(outcome), ""]
        else:
            lines += ["### Research assessment", ""]
            if candidate.get("status") == "research_only" or skeptical:
                lines += ["The recorded evidence supports keeping this condition in research review.", ""]
            else:
                lines += ["Use the saved statistical probability with the availability and sample limitations above.", ""]
            if conclusions and not quick:
                lines.extend(f'- **{_inline(name.replace("_", " ").capitalize())}** · {_inline(text)}'
                             for name, text in conclusions[:4])
            anchor = next((row for row in rows if row.get("stance") == "supporting" and
                           row.get("tool") in {"season_hit_rate", "recent_hit_rates", "opponent_defense"}), None)
            if anchor and not quick:
                lines += [_evidence_line(anchor)]
            lines.append("")
    discussion = results.get("discussion") or ()
    if discussion:
        lines += ["## Analyst discussion", ""]
        for row in discussion:
            finding = row.get("finding")
            if not finding:
                continue
            role = row.get("role") or row.get("agent_id", "Analyst")
            reviewed = "Evidence verified" if row.get("verified") else "Evidence unavailable"
            detail = row.get("status")
            refs = ", ".join(row.get("evidence_ids", ()))
            lines.append(f'- **{_inline(role)}** · {_inline(finding)} · {reviewed}'
                         f'{f" · {_inline(detail)}" if detail else ""}{f" · Evidence {_inline(refs)}" if refs else ""}')
        lines.append("")
    metrics = results.get("metrics", {})
    if metrics:
        calls, elapsed = metrics.get("calls", 0), metrics.get("elapsed_seconds")
        timing = f" · {elapsed:.1f} seconds" if isinstance(elapsed, (int, float)) else ""
        lines += ["## Run diagnostics", "", f'- {calls} local model calls{timing}', ""]
    if refresh and refresh.get("status") not in {"fresh", "disabled"}:
        lines += [f'- Shared data refresh · {_inline(str(refresh.get("status", "Unavailable")).replace("_", " "))}', ""]
    lines += ["## Evidence scope", "", "Recent windows share appearances. Contextual associations and opportunity proxies carry their recorded sample and source limitations.", ""]
    markdown = "\n".join(lines)
    plain = unescape(re.sub(r"\*\*|`", "", re.sub(r"^#{1,4}\s*", "", markdown, flags=re.M)))
    report = {"schema": "courtpredict-ai-report-2" if final else "courtpredict-ai-report-1",
              "status": status, "markdown": markdown, "text": plain, "snapshot": snapshot,
              "analysis": results, "model": model_info or {}, "refresh": refresh or {}, "metrics": metrics}
    if final:
        report["final_prediction"] = final
    return report


def export_json(report):
    return json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2)
