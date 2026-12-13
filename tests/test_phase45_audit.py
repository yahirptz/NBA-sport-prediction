import pytest

from src.phase45.audit import (_comparative, _expected_joint, _marginal_selection, _opportunity_capture, _overlap,
                               _same_events_production, _valid_capture, grade_original_leg)
from src.phase45.shadow import ALGORITHM


TIP = "2026-12-13T01:00:00+00:00"
AT = "2026-12-13T00:55:00+00:00"
LEG = {"game_id": "1", "leg_id": "L", "tipoff_at": TIP, "market_type": "player_prop", "stat": "pts",
       "player_id": 1, "team_id": 2, "operator": ">", "threshold": 20., "probability": .58,
       "data_cutoff": AT, "prediction_timestamp": AT, "model_version": "shadow", "revision": "a",
       "source": "official", "status": "push", "actual_value": 20}


def test_grade_replays_exact_push_signed_spread_and_void():
    box = {"player_id": 1, "team_id": 2, "pts": 20, "played": True}
    assert grade_original_leg(LEG, player=box)["verified"]
    assert grade_original_leg(LEG | {"actual_value": 18}, player=box)["verified"] is False
    void = grade_original_leg(LEG | {"status": "void"}, player=box | {"played": False})
    assert void["expected_status"] == "void" and void["verified"]
    assert grade_original_leg(LEG, player=box | {"team_id": 3})["verified"] is None
    spread = LEG | {"market_type": "spread", "player_id": None, "threshold": -3.5,
                    "status": "lost", "actual_value": 3}
    assert grade_original_leg(spread, membership=(2, 3), points={2: 100, 3: 97})["verified"]
    assert grade_original_leg(spread, membership=(2, 3), points={2: 100, 4: 97})["reference"] == "box_unavailable"
    assert _expected_joint([{"expected_status": "void"}, {"expected_status": "lost"}]) == ("lost", None)
    assert _expected_joint([{"expected_status": "won"}, {"expected_status": "push"}]) == ("push", 0)


def test_capture_must_precede_actual_start_and_every_saved_input():
    game = {"actual_tipoff_at": TIP}
    record = {"game_ids": ["1"], "legs": [LEG], "cutoff_at": AT, "lock_at": TIP, "created_at": AT}
    assert _valid_capture(record, {"1": game})
    assert not _valid_capture(record, {"1": {"actual_tipoff_at": AT}})
    assert not _valid_capture(record | {"legs": [LEG | {"prediction_timestamp": TIP}]}, {"1": game})


def test_game_overlap_connects_transitively_and_withholds_two_date_interval():
    first = {"date": "2026-12-10", "game_ids": ["a"], "status": "lost", "joint_hit": 0, "probability": .3,
             "independence": .25, "legs": [_line("l", .5), _line("r", .5)]}
    data = [first, first | {"game_ids": ["c"]}, first | {"game_ids": ["a", "c"]},
            first | {"game_ids": ["d"], "date": "2026-12-11"}]
    overlap = _overlap(data)
    assert overlap["connected_game_block_sizes"] == [3, 1]
    assert overlap["game_size_effective_blocks"] == pytest.approx(1.6)
    control = _comparative(data)
    assert control["paired_product_minus_joint_brier"]["day_block_95_interval"] is None
    assert control["paired_product_minus_joint_brier"]["delta"] == pytest.approx(-.0275)


def _line(name, probability, **fields):
    return LEG | {"leg_id": name, "probability": probability, "status": "won", **fields}


def test_selection_comparison_counts_each_occurrence_and_weights_same_direction_lines():
    picked = _line("sel", .58, status="lost")
    records = [{"legs": [picked]}, {"legs": [picked]}]
    population = [{"legs": [leg]} for leg in (picked, _line("matched", .54), _line("other", .95),
                                             _line("opposite", .55, operator="<"))]
    result = _marginal_selection(records, population)
    assert result["selected_occurrences"]["saved_conditions"] == 2
    assert result["selected_unique_conditions"]["saved_conditions"] == 1
    assert result["same_cutoff_and_model_scored_matches"] == 1
    region = result["eligible_region_matched_selection_diagnostic"]
    assert region["selected_covered"] == 1
    assert region["metrics"]["selected_brier"] == pytest.approx(.58 ** 2)
    assert region["metrics"]["comparator_observed_probability_sample_rate"] == 1


def test_production_pairing_handles_complement_but_does_not_match_a_different_event():
    official = {"game_id": "1", "player_id": 1, "target": "pts", "threshold": 20, "operator": ">=",
                "kind": "model", "evaluation_status": "evaluated", "outcome": 1, "probability": .75,
                "game_date": "2026-12-12", "cutoff_at": AT, "created_at": AT, "scheduled_tipoff_at": TIP}
    under = LEG | {"operator": "<", "threshold": 19.5, "status": "lost", "probability": .20}
    mismatch = under | {"leg_id": "other", "threshold": 20.5}
    result = _same_events_production([{"legs": [under, mismatch]}], [official])
    assert result["matched_conditions"] == result["matched_identical_data_cutoffs"] == 1
    assert result["production"]["mean_probability"] == .25
    assert result["paired_shadow_minus_production_brier"]["delta"] == pytest.approx(.04 - .0625)


def test_opportunity_capture_pairs_only_same_cutoff_snapshot_and_verified_label():
    production = {"snapshot_id": 5, "game_id": "1", "player_id": 1, "target": "pts", "threshold": 20, "operator": ">=",
                  "kind": "model", "evaluation_status": "evaluated", "actual": {"played": True},
                  "outcome": 1, "probability": .65, "box_revision": "box", "official": True, "stage": "final",
                  "game_date": "2026-12-12", "cutoff_at": AT, "created_at": AT, "scheduled_tipoff_at": TIP}
    candidate = production | {"kind": "shadow", "model_name": ALGORITHM, "model_version": "fixed-version", "probability": .8}
    sample = [
        production, candidate, candidate, candidate | {"snapshot_id": 6},
        candidate | {"player_id": 2, "evaluation_status": "void_nonparticipation", "actual": {"played": False}},
        candidate | {"official": False, "stage": "initial", "snapshot_id": 2, "evaluation_status": "awaiting_result"},
        candidate | {"game_id": "3", "cutoff_at": "2026-12-13T00:54:00+00:00"},
        production | {"game_id": "3"}, candidate | {"scheduled_tipoff_at": AT}, candidate | {"model_name": "unrelated"},
    ]

    class Ledger:
        def predictions(self, *, since):
            assert since == "2026-12-12"
            return sample

    report = _opportunity_capture(Ledger(), "2026-12-12", "2026-12-12")
    saved = report["official"]
    assert saved["captured_conditions"] == 4 and saved["games"] == 2
    assert saved["played_scored"] == 3 and saved["matched_production_conditions"] == saved["matched_played_scored"] == 1
    assert saved["paired_opportunity_minus_production_brier"]["delta"] == pytest.approx(.04 - .1225)
    assert saved["paired_opportunity_minus_production_brier"]["day_block_95_interval"] is None
    assert saved["by_version"]["fixed-version"]["by_target"]["pts"]["matched_played_scored"] == 1
    assert report["initial"]["played_scored"] == 0
