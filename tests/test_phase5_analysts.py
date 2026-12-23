from collections import deque
from copy import deepcopy
import json

import pytest
import requests

from src.phase5.analysts import ALL_ROLES, MODES, run_analysts
from src.phase5.llm import AnalysisCancelled, InvalidOllamaResponse, OllamaClient, OllamaError, OllamaUnavailable, local_endpoint
from src.phase5.settings import ResearchSettings


LOCAL = {"name": "qwen2.5:3b", "model": "qwen2.5:3b", "digest": "a" * 64,
         "size": 2_000_000_000, "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}


class FakeResponse:
    def __init__(self, *, status=200, body=None, frames=()):
        self.status_code = status
        self.content = json.dumps(body).encode()
        self.frames = frames
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.closed = True

    def iter_lines(self, **_):
        for frame in self.frames:
            yield frame if isinstance(frame, bytes) else json.dumps(frame).encode()


class FakeHTTP:
    def __init__(self, responses):
        self.responses, self.calls = deque(responses), []
        self.trust_env = True

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        result = self.responses.popleft()
        if isinstance(result, Exception):
            raise result
        return result

    def close(self):
        pass


@pytest.mark.parametrize("endpoint", [
    "https://api.ollama.com", "http://127.0.0.1.example.com", "http://user@localhost:11434",
    "http://127.0.0.1/public", "http://127.0.0.1:11434?proxy=true", "http://localhost:11434#rewrite",
    "http://[::2]:11434", "http://127.0.0.1:0", "http://local\nhost:11434",
])
def test_transport_refuses_remote_origin_credentials_and_url_overrides(endpoint):
    with pytest.raises(ValueError, match="Ollama|loopback"):
        local_endpoint(endpoint)


def test_ollama_uses_installed_local_model_and_reports_stream_metrics():
    status = FakeResponse(body={"models": [LOCAL, LOCAL | {"name": "gpt-oss:cloud"},
                                           LOCAL | {"name": "remote-alias", "remote_model": "general"}]})
    stream = FakeResponse(frames=[{"message": {"content": '{"conditions": []'}},
                                  {"message": {"content": ', "tool_requests": []}'}, "done": True,
                                   "load_duration": 100, "prompt_eval_count": 25, "eval_count": 12}])
    http = FakeHTTP([status, stream])
    client = OllamaClient("http://localhost:11434/", session=http)
    assert local_endpoint("http://[::1]:11435") == "http://[::1]:11435"
    assert client.list_models() == [LOCAL]
    with pytest.raises(OllamaError, match="installed local"):
        client.chat("remote-alias", [], {})
    result, metrics = client.chat("qwen2.5:3b", [{"role": "user", "content": "Evidence"}], {"type": "object"})
    assert result == {"conditions": [], "tool_requests": []}
    assert (metrics["eval_count"], metrics["load_duration"], metrics["model_digest"]) == (12, 100, "a" * 64)
    assert not http.trust_env
    assert stream.closed
    assert http.calls[0][1] == "http://127.0.0.1:11434/api/tags"
    assert http.calls[-1][2]["allow_redirects"] is False
    assert http.calls[-1][2]["json"]["stream"] is True
    assert "tools" not in http.calls[-1][2]["json"]


def test_unavailable_and_redirected_ollama_fail_without_fallback():
    client = OllamaClient(session=FakeHTTP([requests.ConnectionError("offline")]))
    with pytest.raises(OllamaUnavailable, match="unavailable"):
        client.list_models()
    reply = FakeResponse(status=302)
    http = FakeHTTP([reply])
    with pytest.raises(OllamaError, match="302"):
        OllamaClient(session=http).list_models()
    assert reply.closed and len(http.calls) == 1


def test_cancellation_closes_chat_response_without_retry():
    inventory = FakeResponse(body={"models": [LOCAL]})
    stream = FakeResponse(frames=[b'{"done":false}'])
    http = FakeHTTP([inventory, stream])
    client = OllamaClient(session=http)
    checks = {"n": 0}

    def cancel_after_response():
        checks["n"] += 1
        return checks["n"] >= 3

    with pytest.raises(AnalysisCancelled):
        client.chat("qwen2.5:3b", [], {}, cancelled=cancel_after_response)
    assert stream.closed and len(http.calls) == 2


def _snapshot():
    return {"id": "frozen", "cutoff_at": "2026-12-13T21:00:00Z",
            "candidates": [{"id": "condition", "title": "Player over eight rebounds", "status": "research_only",
                            "evidence_ids": ["model-evidence", "context-evidence"]},
                           {"id": "distinct", "title": "Away score", "status": "research_only",
                            "evidence_ids": ["other-evidence"]}],
            "evidence": {
                "model-evidence": {"id": "model-evidence", "candidate_id": "condition", "label": "Saved forecast",
                                   "value": .58, "text": "Frozen probability 58%", "tool": "model_forecasts",
                                   "provenance": {"snapshot_id": 17}, "kind": "frozen_reference",
                                   "roles": ["statistical", "skeptic"]},
                "context-evidence": {"id": "context-evidence", "candidate_id": "condition", "label": "Uncertain minutes",
                                     "value": {"minutes": 19}, "text": "Projected minutes 19",
                                     "tool": "projected_minutes", "stance": "contradicting",
                                     "provenance": {"snapshot_id": 17}, "roles": ["statistical", "skeptic"]},
                "other-evidence": {"id": "other-evidence", "candidate_id": "distinct", "label": "Archived team score",
                                   "value": 103, "text": "Archived score 103", "tool": "model_forecasts",
                                   "roles": ["statistical", "skeptic"]}}}


def _answer(*, supporting=("e001",), contradicting=(), candidate="c01", conclusion="Limited availability weakens the outlook.",
            assessment="mixed", more=()):
    return {"conditions": [{"candidate_id": candidate, "supporting": list(supporting),
                            "contradicting": list(contradicting), "uncertainties": [], "missing": [],
                            "conclusion": conclusion, "assessment": assessment}], "tool_requests": list(more)}


class MockModel:
    def __init__(self, responses):
        self.responses, self.calls = deque(responses), []

    def chat(self, model, messages, _schema, **kw):
        self.calls.append((model, messages, kw))
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response, {"prompt_eval_count": 30, "eval_count": 10}


def test_analysts_verify_snapshot_ids_reject_numbers_and_keep_skeptic_has_authority():
    evidence = _snapshot()
    unchanged = deepcopy(evidence)
    provider = MockModel([_answer(supporting=("e001", "e002", "e003"), conclusion="He exceeds 95% confidence"),
                          _answer(supporting=("e001",), contradicting=("e002",), assessment="reject"),
                          _answer(supporting=("e002",), assessment="supporting", conclusion="The forecast is one hundred percent.")])
    progress = []
    config = ResearchSettings(quick_response_tokens=360)
    result = run_analysts(provider, "qwen2.5:3b", evidence, analysis_id="research", mode="quick", progress=progress.append,
                          response_tokens=config.response_token_limit("quick"))
    assert result["metrics"]["response_token_limit"] == 360
    assert all(call[2]["max_tokens"] == 360 for call in provider.calls)
    assert evidence == unchanged
    assert list(result["analysts"]) == ["statistical", "skeptic", "head"]
    assert result["metrics"]["prompt_eval_count"] == 90 and result["metrics"]["calls"] == 3
    statistical = result["analysts"]["statistical"]["conditions"][0]
    assert statistical["supporting"] == ["model-evidence"]
    assert statistical["contradicting"] == ["context-evidence"]
    assert statistical["conclusion"] == ""
    assert any(item.get("evidence_id") == "e003" for item in result["rejected_claims"])
    assert all(claim["provenance"]["snapshot_id"] == 17 for claim in result["verified_claims"])
    assert result["head"]["conditions"][0]["assessment"] == "reject"
    assert result["head"]["conditions"][0]["skeptic_rejection"] is True
    assert result["head"]["conditions"][0]["conclusion"] == ""
    assert [event["agent_id"] for event in progress if "result" in event] == ["statistical", "skeptic", "head"]


def test_invalid_schema_has_bounded_retries_and_later_role_survives():
    client = MockModel([{}, InvalidOllamaResponse("bad schema"), _answer(), _answer()])
    output = run_analysts(client, "local", _snapshot(), analysis_id="test", mode="quick")
    assert output["analysts"]["statistical"]["state"] == "failed"
    assert output["analysts"]["skeptic"]["state"] == "completed"
    assert output["metrics"]["calls"] == 4 and output["status"] == "partial"
    assert output["metrics"]["statuses"] == {"invalid": 2, "completed": 2}


def test_accountability_prompt_counts_shared_sources_once_and_versions_new_runs():
    client = MockModel([_answer(), _answer(), _answer()])
    output = run_analysts(client, "local", _snapshot(), analysis_id="test", mode="quick", instruction_profile="phase52")
    assert output["instructions_version"] == "basketball-analysts-6.3"
    assert len(client.calls) == 3
    for _, messages, _ in client.calls:
        assert "Count shared evidence once even when analysts agree" in messages[0]["content"]
        assert "Distinguish observed association from a verified cause" in messages[0]["content"]


def test_tools_enforce_role_scope_and_cache_identical_snapshot_queries():
    request = {"tool": "model_forecasts", "candidate_id": "c01"}
    client = MockModel([_answer(more=(request, {"tool": "shell", "candidate_id": "c01"},
                                      {"tool": "player_statistics", "candidate_id": "c99"})),
                        _answer(more=(request,)), _answer()])

    class Tools:
        def __init__(self):
            self.calls = []

        def call(self, name, arguments):
            self.calls.append((name, arguments))
            return {"evidence_ids": ["model-evidence", "other-evidence"], "availability": "available"}

    tools = Tools()
    output = run_analysts(client, "local", _snapshot(), analysis_id="test", mode="quick", tools=tools)
    assert tools.calls == [("model_forecasts", {"candidate_id": "condition"})]
    assert [item["status"] for item in output["tool_requests"]] == ["completed", "denied", "denied", "cached"]
    assert output["tool_requests"][0]["evidence_ids"] == ["model-evidence"]
    assert output["metrics"]["tool_executions"] == 1


def test_cancelling_work_preserves_completed_role_evidence_and_prohibits_more_calls():
    client = MockModel([_answer()])
    events = []
    output = run_analysts(client, "local", _snapshot(), analysis_id="test", mode="deep",
                          progress=events.append, cancelled=lambda: any("result" in event for event in events))
    assert output["status"] == "cancelled"
    assert list(output["analysts"]) == ["statistical"]
    assert output["verified_claims"][0]["value"] == .58
    assert output["metrics"]["calls"] == 1


def test_all_nine_roles_share_single_client_and_stop_on_unavailable_local_model():
    client = MockModel([_answer(supporting=(), conclusion="")] * 9)
    output = run_analysts(client, "local", _snapshot(), analysis_id="test", mode="deep")
    assert list(output["analysts"]) == list(ALL_ROLES)
    assert all(call[0] == "local" for call in client.calls)
    assert MODES["maximum"].num_ctx > MODES["deep"].num_ctx > MODES["quick"].num_ctx
    unavailable = run_analysts(MockModel([OllamaUnavailable("Start local Ollama.")]), "local", _snapshot(),
                               analysis_id="test", mode="maximum")
    assert unavailable["status"] == "unavailable"
    assert list(unavailable["analysts"]) == ["statistical"]


def _wide_snapshot():
    candidates = [{"id": f"game-condition-{index}", "title": f"Condition {index}", "evidence_ids": [f"evidence-{index}"]}
                  for index in range(14)]
    evidence = {f"evidence-{index}": {"id": f"evidence-{index}", "candidate_id": f"game-condition-{index}",
                                     "label": "Saved forecast", "value": .5, "text": "Saved chance 50%"}
                for index in range(14)}
    return {"id": "wide-snapshot", "candidates": candidates, "evidence": evidence}


class BatchModel:
    def __init__(self, *, failures=(), unauthorized=False):
        self.calls = []
        self.failures = set(failures)
        self.unauthorized = unauthorized

    def chat(self, model, messages, schema, **options):
        group = json.loads(messages[1]["content"])["saved_candidates"]
        self.calls.append((group, schema, options))
        if len(self.calls) in self.failures:
            raise InvalidOllamaResponse("Response filled its token budget.", {"done_reason": "length"})
        records = [{"candidate_id": row["id"], "assessment": "mixed",
                    "supporting": [row["evidence"][0]["id"]] if row["evidence"] else []} for row in group]
        requests = [{"candidate_id": "c14", "tool": "model_forecasts"}] if self.unauthorized and len(self.calls) == 1 else []
        return {"conditions": records, "tool_requests": requests}, {"eval_count": 70}


def test_maximum_batches_every_finalist_with_short_schema_and_preserves_refs():
    client = BatchModel()
    snapshot = _wide_snapshot()
    events = []
    report = run_analysts(client, "local", snapshot, analysis_id="wide", mode="maximum", progress=events.append)
    assert len(report["analysts"]) == 9 and report["status"] == "completed"
    assert len(client.calls) == 27 and [len(call[0]) for call in client.calls[:3]] == [5, 5, 4]
    assert all(call[2]["max_tokens"] == 730 and call[1]["properties"]["conditions"]["maxItems"] <= 5 for call in client.calls)
    all_ids = [row["id"] for row in snapshot["candidates"]]
    for result in report["analysts"].values():
        assert [row["candidate_id"] for row in result["conditions"]] == all_ids
        assert result["completed_batches"] == 3
    assert len(report["verified_claims"]) == 14 * 9
    assert len([event for event in events if event["stage"] == "analyst_batch"]) == 18
    assert {item["batch"] for item in report["metrics"]["call_metrics"]} == {1, 2, 3}


def test_collaborative_deep_batches_a_full_shortlist_into_four_conditions():
    client = BatchModel()
    snapshot = _wide_snapshot()
    snapshot["candidates"] = snapshot["candidates"][:8]
    report = run_analysts(client, "local", snapshot, analysis_id="deep", mode="deep", collaborate=True)
    assert report["status"] == "completed"
    assert [len(call[0]) for call in client.calls] == [4] * 18
    assert all(row["completed_batches"] == 2 for row in report["analysts"].values())
    assert all(call[2]["max_tokens"] == 620 for call in client.calls)


def test_maximum_batch_boundary_denies_tool_access_outside_presented_finalists():
    class Tools:
        def call(self, _name, _args):
            raise AssertionError("Tool must stay inside the presented finalist batch")

    output = run_analysts(BatchModel(unauthorized=True), "local", _wide_snapshot(), analysis_id="wide",
                          mode="maximum", tools=Tools())
    assert output["tool_requests"][0]["status"] == "denied"
    assert output["metrics"]["tool_executions"] == 0


def test_maximum_retains_earlier_and_later_batches_when_retries_fail():
    events = []
    report = run_analysts(BatchModel(failures={2, 3}), "local", _wide_snapshot(), analysis_id="wide",
                          mode="maximum", progress=events.append)
    result = report["analysts"]["statistical"]
    assert report["status"] == "partial" and result["state"] == "partial"
    assert result["completed_batches"] == 2 and result["batch_errors"][0]["batch"] == 2
    assert len(result["conditions"]) == 14 and len(result["verified_claims"]) == 9
    first = next(event for event in events if event["stage"] == "analyst_batch")
    assert len(first["result"]["verified_claims"]) == 5
    assert len(report["analysts"]["head"]["conditions"]) == 14


def test_maximum_cancellation_checkpoints_partial_role():
    events = []
    client = BatchModel()
    report = run_analysts(client, "local", _wide_snapshot(), analysis_id="wide", mode="maximum",
                          progress=events.append, cancelled=lambda: any(event["stage"] == "analyst_batch" for event in events))
    assert report["status"] == "cancelled"
    assert len(client.calls) == 1 and len(report["verified_claims"]) == 5
    assert report["analysts"]["statistical"]["state"] == "partial"
    assert events[-1]["result"]["state"] == "partial"
