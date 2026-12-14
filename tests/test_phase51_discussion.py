import json

from src.phase5.analysts import run_analysts
from src.phase5.benchmark import _valid_probe, model_rank, without_memory


def _snapshot():
    roles = ["statistical", "skeptic"]
    rows = [
        ("saved-model", "joint", "model_forecasts", "supporting", roles),
        ("minutes-risk", "joint", "projected_minutes", "contradicting", roles),
        ("comparable-minutes", "joint", "projected_minutes", "supporting", roles),
        ("other-forecast", "solo", "model_forecasts", "supporting", roles),
        ("memory-case", "joint", "research_memory", "contradicting", roles),
    ]
    facts = {key: {"id": key, "candidate_id": candidate, "tool": tool, "stance": stance,
                   "roles": scoped, "label": key, "text": f"Verified observation for {key}.",
                   "kind": "collective_memory" if key == "memory-case" else "frozen_reference"}
             for key, candidate, tool, stance, scoped in rows}
    return {"candidates": [
        {"id": "joint", "title": "Linked research conditions", "kind": "joint",
         "evidence_ids": [key for key in facts if key != "other-forecast"]},
        {"id": "solo", "title": "An individual condition", "kind": "player", "evidence_ids": ["other-forecast"]},
    ], "evidence": facts}


def _condition(*, citation=None, assessment="mixed", conclusion="", position="supporting"):
    row = {"candidate_id": "c01", "assessment": assessment, "conclusion": conclusion,
           "supporting": [], "contradicting": [], "uncertainties": [], "missing": []}
    if citation:
        row[position] = [citation]
    return row


class ScriptedDiscussion:
    def __init__(self, *, addressed=True, unsupported_response=False, rejects=False):
        self.calls = []
        self.addressed, self.unsupported_response, self.rejects = addressed, unsupported_response, rejects

    def chat(self, model, messages, schema, **options):
        system = messages[0]["content"]
        context = json.loads(messages[1]["content"])["saved_candidates"]
        self.calls.append((system, context, schema))
        if "Select a meaningful weakness" in system:
            answer = _condition(citation="e002", position="contradicting",
                                assessment="reject" if self.rejects else "mixed",
                                conclusion="The conditional rotation leaves the paired condition uncertain.")
        elif "Respond directly" in system:
            answer = (_condition(citation="e004", conclusion="There is a ninety percent chance of playing.")
                      if self.unsupported_response else
                      _condition(citation="e003", conclusion="Comparable rotation evidence directly addresses the minutes concern."))
        elif "Check whether" in system:
            answer = _condition(citation="e003", assessment="descriptive" if self.addressed else "mixed",
                                conclusion="The additional rotation sample addresses the original concern.")
        elif "Consolidate the saved" in system:
            answer = _condition(citation="e001", assessment="mixed",
                                conclusion="The linked projection remains conditional on rotation.")
        elif "Skeptic Analyst" in system:
            answer = _condition(citation="e002", position="contradicting")
        else:
            answer = _condition(citation="e001", assessment="supporting")
        return {"conditions": [answer], "tool_requests": []}, {"eval_count": 45, "prompt_eval_count": 250}


def test_collaboration_uses_independent_findings_and_persists_real_verified_exchange():
    model, events = ScriptedDiscussion(), []
    result = run_analysts(model, "local", _snapshot(), analysis_id="live", mode="quick",
                          collaborate=True, progress=events.append)
    assert result["status"] == "completed" and len(model.calls) == 6
    for _, context, _ in model.calls[:2]:
        assert all("shared_findings" not in row and "peer_assessments" not in row for row in context)
    assert "e005" in {fact["id"] for fact in model.calls[0][1][0]["evidence"]}
    assert [row["round"] for row in events if row.get("stage") == "discussion" and row["state"] == "running"] == [1, 2, 3, 4]
    challenge, response, recheck = [row for row in result["discussion"] if row["round"] == 3]
    assert [row["kind"] for row in (challenge, response, recheck)] == ["challenge", "response", "resolution"]
    assert challenge["evidence_ids"] == ["minutes-risk"]
    assert response["evidence_ids"] == recheck["evidence_ids"] == ["comparable-minutes"]
    assert recheck["challenge_id"] == response["challenge_id"] == challenge["id"]
    assert result["disagreements"][0]["status"] == "resolved"
    assert result["collaboration"]["resolved"] == 1
    assert result["head_decision"] == {"status": "reviewed", "candidate_ids": ["joint"]}
    assert all(row["verified"] for row in result["discussion"])


def test_a_response_without_eligible_evidence_preserves_dissent_and_rejections():
    client = ScriptedDiscussion(unsupported_response=True, rejects=True)
    result = run_analysts(client, "local", _snapshot(), analysis_id="live", mode="quick", collaborate=True)
    assert len(client.calls) == 5
    assert [row["kind"] for row in result["discussion"] if row["round"] == 3] == ["challenge"]
    assert result["collaboration"]["unresolved"] == 1
    assert result["disagreements"][0]["status"] == "unresolved"
    assert result["head_decision"] == {"status": "abstained", "candidate_ids": []}
    assert result["head"]["conditions"][0]["skeptic_rejection"]
    rejected = result["metrics"]["citation_summary"]["rejected_by_reason"]
    assert rejected["out_of_scope_evidence"] == rejected["unverified_numerical_text"] == 1


def test_new_evidence_does_not_resolve_disagreement_without_skeptic_confirmation():
    model = ScriptedDiscussion(addressed=False)
    result = run_analysts(model, "local", _snapshot(), analysis_id="live", mode="quick", collaborate=True)
    record = result["disagreements"][0]
    assert record["response_id"] and not record["resolution_id"]
    assert record["status"] == "unresolved"
    head_context = model.calls[-1][1][0]["shared_findings"]
    assert any(row["kind"] == "challenge" and row["status"] == "unresolved" for row in head_context)


def test_cancel_at_debate_keeps_shared_findings_and_skips_head():
    model, events = ScriptedDiscussion(), []
    result = run_analysts(
        model, "local", _snapshot(), analysis_id="live", mode="quick", collaborate=True, progress=events.append,
        cancelled=lambda: any(event.get("stage") == "debate" for event in events),
    )
    assert len(model.calls) == 2
    assert result["status"] == "cancelled"
    assert all(row["round"] == 1 for row in result["discussion"])
    assert not result["head"]


def test_benchmark_memory_control_keeps_original_rows_and_uses_strict_types():
    source = _snapshot()
    target = without_memory(source)
    assert set(target["evidence"]) == set(source["evidence"]) - {"memory-case"}
    assert "memory-case" in source["candidates"][0]["evidence_ids"]
    assert "memory-case" not in target["candidates"][0]["evidence_ids"]
    assert target["evidence"]["minutes-risk"] == source["evidence"]["minutes-risk"]
    assert not _valid_probe({"count": True}, {"count": {"type": "integer"}})
    assert _valid_probe({"count": 1}, {"count": {"type": "integer"}})
    safe = {"collaborative": {"status": "completed", "final_assessment": {"matches_frozen_forecast": True}}}
    unsupported = {"probes": {"strict": {"correct": True}},
                   "collaborative": {"status": "completed", "final_assessment": {"matches_frozen_forecast": False}}}
    assert model_rank(safe) > model_rank(unsupported)
