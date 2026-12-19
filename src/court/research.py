"""Browse and export local research reports and their underlying observations."""
import base64
from html import escape
import json

import pandas as pd
import streamlit as st

from src.court.components import empty, link_to, metric_tiles, number, pct, required_outcome, section, time_label
from src.phase43.reports import condition_title, format_report, prediction_bounds, read_report, report_dates


def _market(assessment):
    if not assessment:
        return
    odds = assessment.get("american_odds")
    verified = assessment.get("price_kind") == "verified_quote"
    if odds is not None:
        title = "Actual quote" if verified else "Reported quote"
        st.caption(f'{title} {odds:+g} · {assessment.get("bookmaker") or "Sportsbook unavailable"} · '
                   f'Break-even {pct(assessment.get("break_even_probability"))}')
    if (fair := assessment.get("model_fair_american")) is not None:
        st.caption(f"Model-implied fair odds {fair:+g}")
    if (estimate := assessment.get("expected_unit_return")) is not None:
        st.caption(f"Expected return per unit {estimate:+.3f} under the quoted settlement terms")


def render_condition_evidence(research, *, key):
    condition = research.get("condition", {})
    if condition.get("market_type") == "player_prop":
        st.caption(required_outcome(condition["stat"], condition["operator"], condition["threshold"]))
    indexed = {claim["id"]: claim for claim in research.get("claims", ())}
    observations = research.get("observations", {})
    left, right = st.columns(2)
    for column, title, polarity in ((left, "Supporting evidence", "supporting"),
                                    (right, "Contradicting evidence", "contradicting")):
        with column:
            st.markdown(f"**{title}**")
            selected = [indexed[identifier]["statement"] for identifier in research.get(polarity, ()) if identifier in indexed]
            for statement in selected:
                st.write(statement)
            if not selected:
                st.caption("The available sample does not establish an association in this direction.")
    model = research.get("model") or {}
    if model:
        probability = model.get("probability")
        projection = model.get("projection") or {}
        estimate = projection.get("mean", projection.get("expected")) if isinstance(projection, dict) else projection
        values = [("Model probability", pct(probability)), ("Projected outcome", number(estimate))]
        if interval := prediction_bounds(model):
            values.append(("Prediction interval", f"{number(interval[0])} to {number(interval[1])}"))
        metric_tiles(values)
        st.caption(str(model.get("validation_status") or "Research estimate").replace("_", " ").capitalize())
        if (minutes := model.get("minutes")) and (expected := minutes.get("expected")) is not None:
            st.caption(f"Projected playing time {number(expected)} minutes")
    if indexed:
        with st.expander("Inspect the evidence"):
            claim_id = st.selectbox("Research statement", list(indexed), format_func=lambda identifier: indexed[identifier]["label"],
                                    key=f"claim-{key}")
            claim = indexed[claim_id]
            st.write(claim["statement"])
            st.caption(f'{claim_id} · {str(claim.get("validation_status") or "observed").replace("_", " ")}')
            proof = [observations[i] for i in claim.get("observations", ()) if i in observations]
            if proof:
                st.dataframe(pd.DataFrame(proof), hide_index=True, width="stretch")
    gaps = research.get("gaps", ())
    if gaps:
        with st.expander("Data limitations"):
            for gap in gaps:
                st.write(gap)


def _copy(text, *, key="daily", button_label="Copy Research Report"):
    encoded = base64.b64encode(text.encode()).decode()
    suffix = base64.urlsafe_b64encode(key.encode()).decode().rstrip("=")
    st.html(f'''<button type="button" class="cp-action" id="cp-copy-report-{suffix}">{escape(button_label)}</button>
<span class="cp-note" id="cp-copy-status-{suffix}" role="status"></span>
<script>
(() => {{
  const button = document.getElementById('cp-copy-report-{suffix}');
  const status = document.getElementById('cp-copy-status-{suffix}');
  const report = new TextDecoder().decode(Uint8Array.from(atob('{encoded}'), char => char.charCodeAt(0)));
  button.addEventListener('click', async () => {{
    try {{ await navigator.clipboard.writeText(report); status.textContent = ' Report copied'; }}
    catch {{ status.textContent = ' Clipboard unavailable. Use the Markdown download.'; }}
  }});
}})();
</script>''', unsafe_allow_javascript=True)


def _targeted(data, *, game_id, player_id, stat, operator, threshold, snapshot):
    from src.phase42.slate import SlateLeg
    from src.phase43.context import ContextResearch

    try:
        condition = SlateLeg(game_id, "player_prop", stat=stat, operator=operator, threshold=threshold, player_id=player_id)
    except ValueError as error:
        empty("Research condition unavailable", str(error))
        return
    record = data.analyses.get(snapshot) if snapshot is not None else data.analyses.game(game_id)
    if not record or record["game"]["game_id"] != game_id:
        empty("Research is pending", "A saved pregame snapshot is required to investigate this condition.")
        return
    player = next((row for row in record["players"] if row["player_id"] == player_id), None)
    if not player:
        empty("Player research unavailable", "This player has no analysis in the selected snapshot.")
        return
    saved = next((row for row in player.get("individual_predictions", ()) if row.get("stat") == condition.stat
                  and row.get("operator") == condition.operator and row.get("threshold") == condition.threshold), None)
    if saved is None and player.get("donors") and condition.stat in player["donors"]["columns"]:
        simulation = data.simulation(record, player_id)
        estimate = simulation.threshold(condition.stat, condition.threshold, condition.operator)
        saved = {"probability": estimate["probability"], "projection": simulation.forecast.summary(condition.stat),
                 "validation_status": "experimental_distribution"}
    leg = condition.to_dict() | {"player_name": player.get("player_name")}
    section(condition_title(leg), f'Saved pregame evidence · {time_label(record["cutoff_at"], data.zone, full=True)}')
    from src.court.full_slate import team_summary

    team = team_summary(data, record["game"])
    result = ContextResearch(data.view, record["cutoff_at"]).leg(record["game"], leg, player=player, model=saved,
                                                                team_forecast=team)
    render_condition_evidence(result, key=f"{game_id}-{player_id}")
    st.html(link_to("Open player profile", "players", player=player_id, game=game_id, stat=stat,
                    operator=operator, threshold=threshold))


def render_research(data, *, game_id=None, player_id=None, stat=None, operator=None, threshold=None, snapshot=None):
    st.title("Daily Research")
    if game_id and player_id and stat and operator and threshold is not None:
        _targeted(data, game_id=game_id, player_id=player_id, stat=stat, operator=operator, threshold=threshold,
                  snapshot=snapshot)
        return
    days = report_dates(data.root, data.service.environment)
    if not days:
        empty("The first report is pending", "The worker builds daily research from saved pregame forecasts.")
        return
    day = st.selectbox("Slate date", days, key="cp43-report-date")
    report = read_report(data.root, data.service.environment, day)
    if not report:
        empty("Research report unavailable", "The selected report has no readable saved evidence.")
        return
    games, singles, combinations = report["games"], report["single_candidates"], report["combinations"]
    st.caption(f'Nonmonetary paper research · Saved {time_label(report["source_forecast_at"], data.zone, full=True)}')
    metric_tiles([("Matchups", len(games)), ("Player analyses", sum(g["players_analyzed"] for g in games)),
                  ("Individual candidates", len(singles)), ("Combination candidates", len(combinations))])
    with st.expander("Advanced data coverage"):
        names = {"shots": "Shot locations", "events": "Play-by-play", "matchups": "Observed defenders"}
        for kind, coverage in report.get("advanced_coverage", {}).items():
            if last := coverage.get("last_game"):
                age = (data.date - pd.Timestamp(last).date()).days
                st.caption(f'{names.get(kind, kind)} · {coverage["games"]:,} games · latest {last} ({max(age, 0)} days ago)')
            else:
                st.caption(f'{names.get(kind, kind)} · no verified coverage')
    for game in games:
        section(f'{game["away"]} at {game["home"]}', time_label(game["tipoff"], data.zone, full=True))
        for row in game["injuries"]:
            if row["player"]:
                st.caption(f'{row["player"]} · {row["status"].replace("_", " ").capitalize()}')
    if singles:
        section("Individual research")
        position = st.selectbox("Player condition", range(len(singles)), format_func=lambda i: singles[i]["title"])
        active = singles[position]
        render_condition_evidence(active["research"], key=f"player-{position}")
        _market(active["leg"].get("market_assessment"))
    if combinations:
        section("Combination research")
        index = st.selectbox("Combination", range(len(combinations)), format_func=lambda i: " / ".join(
            item["title"] for item in combinations[i]["conditions"]))
        active = combinations[index]
        forecast = active["forecast"]
        metric_tiles([("Joint model probability", pct(forecast.get("probability")))])
        for assumption in forecast.get("assumptions", ()):
            st.caption(assumption)
        _market(forecast.get("market_assessment"))
        condition_index = st.selectbox("Condition evidence", range(len(active["conditions"])),
                                       format_func=lambda i: active["conditions"][i]["title"])
        render_condition_evidence(active["conditions"][condition_index]["research"],
                                  key=f"combination-{index}-{condition_index}")
    section("Export research report")
    markdown = format_report(report)
    left, center, right = st.columns(3)
    left.download_button("Markdown", markdown, f"courtpredict-{day}.md", "text/markdown", on_click="ignore")
    center.download_button("Plain text", format_report(report, markdown=False), f"courtpredict-{day}.txt", "text/plain",
                           on_click="ignore")
    right.download_button("JSON evidence", json.dumps(report, ensure_ascii=False, indent=2), f"courtpredict-{day}.json",
                          "application/json", on_click="ignore")
    _copy(markdown)
