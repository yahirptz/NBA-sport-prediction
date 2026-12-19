"""Present revisioned analyst performance, postgame reviews, and matched experiments."""

import streamlit as st

from src.court.components import label, number, pct, section, time_label
from src.phase5.accountability import analyst_profiles, postgame_review
from src.phase5.comparison import comparison_summary
from src.phase5.memory import collective_learning


def _counts(values):
    return " · ".join(f"{label(key)} {value:,}" for key, value in values.items()) or "No reviewed observations"


def _analyst_dashboard(store):
    profiles = analyst_profiles(store)
    names = {profile["analyst_id"]: profile["name"] for profile in profiles}
    with st.expander("Analyst Performance"):
        identity = st.selectbox("Analyst", tuple(names), format_func=names.get, key="analyst-performance-role")
        profile = next(row for row in profiles if row["analyst_id"] == identity)
        st.markdown(f'**{profile["completed_sessions"]} completed research sessions** · '
                    f'{profile["verified_factual_claims"]} verified and {profile["rejected_factual_claims"]} rejected receipts')
        st.write(f'{profile["evaluated_expectations"]} evaluated expectations · '
                 f'{profile["correct_measurable_predictions"]} met their rule · '
                 f'{profile["incorrect_measurable_predictions"]} missed it · {profile["unresolved_predictions"]} unresolved')
        st.caption(f'{profile["distinct_graded_games"]} distinct graded games · '
                   f'{profile["contradicting_evidence_discovered"]} contrary evidence references · '
                   f'{profile["lessons_retrieved"]} scoped lessons supplied')
        if profile.get("average_execution_seconds") is not None:
            st.caption(f'Average measured execution {profile["average_execution_seconds"]:.1f} seconds')
        if identity == "skeptic":
            st.caption(f'{profile["successful_challenges"]} supported challenges · '
                       f'{profile["incorrect_challenges"]} refuted challenges · {profile["unresolved_challenges"]} unadjudicated')
        for metric, outcomes in (profile["specialty_metrics"].get("observations_by_metric") or {}).items():
            count = outcomes.get("point_observations", 0)
            if count:
                st.caption(f'{label(metric)} · {count} measured observations · MAE {number(outcomes.get("mean_absolute_error"))}')
        for title, records in (("Recent verified findings", profile["recent_findings"]),
                               ("Recent measured misses", profile["recent_mistakes"])):
            if not records:
                continue
            st.markdown(f"**{title}**")
            for row in records[:4]:
                if row.get("actual") is not None:
                    st.write(f'{label(row.get("metric"))} · Expected {number(row.get("expected"))} · '
                             f'Observed {number(row["actual"])}')
                else:
                    st.write(row.get("text") or row.get("label") or row.get("condition"))
                source = row.get("evidence_id") or row.get("box_revision")
                if source:
                    st.caption(f"Evidence {source}")
        st.caption(profile["sample_description"])
        with st.expander("Specialty, model versions and receipt breakdown"):
            st.json({key: profile[key] for key in ("specialty_metrics", "model_versions", "supporting_evidence_quality",
                                                   "claim_classifications", "rejected_by_reason")})


def _collective_dashboard(store, zone):
    learning = collective_learning(store, limit=8)
    with st.expander("Collective Learning"):
        st.markdown(f'**{learning["sessions"]} saved sessions** · {learning["official_combinations"]} paper combinations · '
                    f'{learning["evaluated_combinations"]} resolved')
        st.write(f'{learning["records"]:,} retained memory receipts · {learning["individual_records"]:,} individual · '
                 f'{learning["shared_records"]:,} shared')
        st.caption(f'{learning["active_records"]:,} usable among {learning["records_scanned"]:,} reviewed receipts')
        st.caption(f'Combination results · {_counts(learning["combination_outcomes"])}')
        st.caption(f'Individual conditions · {_counts(learning["condition_outcomes"])}')
        st.caption(f'Forecast expectations · {_counts(learning["expectations"])}')
        st.markdown("**What CourtPredict Learned From Recent Games**")
        if not learning["recent_lessons"]:
            st.caption("Verified observations will appear as the background worker grades saved research.")
        for row in learning["recent_lessons"][:5]:
            observed = row.get("observed") or {}
            if observed.get("actual") is not None:
                name = row.get("condition") or label(observed.get("metric"))
                st.write(f'{name} · {label(observed.get("metric"))} expected {number(observed.get("expected"))}, '
                         f'observed {number(observed["actual"])}')
            else:
                st.write(f'{row.get("condition") or row["claim"]} · {label(observed.get("status"), "Reviewed")}')
            suffix = " · Counterexample to saved interval" if row.get("counterexamples") else ""
            st.caption(f'{label(row["reliability_level"])} · {time_label(row["last_reviewed_at"], zone, full=True)}{suffix}')
        for pattern in learning["recurring_findings"]:
            st.write(f'{label(pattern["metric"])} · {pattern["counterexample_dates"]} dates with interval misses · '
                     f'{pattern["distinct_games"]} observed games')
        for pattern in learning.get("supported_source_patterns", ())[:3]:
            st.write(pattern["claim"])
            st.caption(f'Source archive · {pattern["sample_size"]} observations · {pattern["dates"]} dates')
        if learning["recently_retrieved"]:
            with st.expander("Recently retrieved lessons"):
                for row in learning["recently_retrieved"][:5]:
                    st.write(row.get("claim") or label(row.get("evaluation_status")))
        st.caption(_counts(learning["levels"]))
        st.caption(_counts(learning["uncertainties"]))


def _comparison_dashboard(store):
    study = comparison_summary(store)
    with st.expander("AI vs. Statistical Engine"):
        st.markdown(f'**{study["registered_studies"]} prospective studies** · {study["matched_scored_studies"]} fully scored · '
                    f'{study["matched_game_day_groups"]} matched date groups')
        arms = study["arms"]
        selected = st.selectbox("Research method", tuple(arms), format_func=lambda key: arms[key]["label"],
                                key="analyst-comparison-method")
        result = arms[selected]
        observed, matched = result["observed"], result["matched"]
        st.write(f'{result["selected"]} selections · {pct(result["coverage"])} coverage · '
                 f'{pct(result["abstention_rate"])} abstention')
        for title, score in (("Matched combinations", matched["joint"]), ("Matched individual conditions", matched["conditions"])):
            st.markdown(f'**{title}** · {score["n"]} scored')
            if score["n"]:
                st.caption(f'Success {pct(score["rate"])} · Model estimate {pct(score["mean_probability"])} · '
                           f'Calibration gap {pct(score["calibration_gap"])} · Brier {number(score["brier"], decimals=4)} · '
                           f'Log loss {number(score["log_loss"], decimals=4)}')
        if not study["matched_scored_studies"]:
            st.caption("Matched accuracy and calibration will appear after all methods have verified results for the same slate.")
        if observed["joint"]["n"]:
            st.caption(f'All observed selections for this method · {observed["joint"]["n"]} scored')
        paired = study["paired_vs_engine"].get(selected) or {}
        if paired.get("slates"):
            st.write(f'{paired["slates"]} paired slates · {paired["day_groups"]} date groups · '
                     f'Brier improvement {number(paired["average_brier_improvement"], decimals=4)}')
            interval = paired.get("grouped_interval") or {}
            if interval.get("lower") is not None:
                st.caption(f'95% grouped interval {number(interval["lower"], decimals=4)} to '
                           f'{number(interval["upper"], decimals=4)} · Positive dates {pct(interval["win_fraction"])}')
            else:
                st.caption("The grouped interval requires results across at least two game dates.")
        st.caption(_counts(result["decisions"]))


def render_learning(store, data):
    section("Evaluation and learning")
    _analyst_dashboard(store)
    _collective_dashboard(store, data.zone)
    _comparison_dashboard(store)
    with st.expander("Paper forecast calibration"):
        if st.button("Check archived calibration", key="paper-calibration-audit"):
            from src.phase5.comparison import audit_predictions
            from src.phase53.calibration import analyze_archive

            st.session_state["paper-calibration-result"] = analyze_archive(audit_predictions(store))
        if report := st.session_state.get("paper-calibration-result"):
            archive, shadow = report["archive"], report["matched_shadow"]
            st.write(f'{archive["n"]} exactly evaluated combinations across {report["archive_overlap_groups"]} date groups')
            st.caption(f'Mean saved probability {pct(archive["mean_probability"])} · '
                       f'Observed success {pct(archive["success_rate"])}')
            st.write(f'{shadow["original"]["n"]} matched chronological scores · '
                     f'Original Brier {number(shadow["original"]["brier"], decimals=4)} · '
                     f'Calibration candidate Brier {number(shadow["intercept"]["brier"], decimals=4)}')
            st.caption("Diagnostic only. Published forecasts keep their original probabilities.")


def render_postgame(store, run_id, zone, *, case_id=None):
    review = postgame_review(store, run_id)
    if review is None:
        return
    with st.expander("Postgame research review"):
        st.caption(f'Verified review · {time_label(review["evaluated_at"], zone, full=True)}')
        cases = [case for case in review["forecasts"] if not case_id or case.get("id") == case_id]
        for case in cases:
            counts = case.get("leg_counts") or {}
            st.markdown(f'**{label(case.get("status"), "Awaiting result")}** · Original estimate {pct(case.get("probability"))}')
            if counts:
                st.caption(_counts(counts))
            for leg in case.get("legs", ()):
                if leg.get("actual_value") is not None:
                    st.write(f'{label(leg.get("stat"))} · Observed {number(leg["actual_value"])} · {label(leg.get("status"))}')
        for item in review.get("expectations", ())[:8]:
            if item.get("actual") is not None:
                st.write(f'{label(item.get("metric"))} · Expected {number(item.get("expected"))} · '
                         f'Observed {number(item["actual"])} · {label(item.get("verdict") or item.get("status"))}')
        with st.expander("Attributed observations and unresolved assumptions"):
            st.json({key: review.get(key) for key in ("summary", "attributions", "assumptions", "follow_up",
                                                    "analyst_contributions")})
