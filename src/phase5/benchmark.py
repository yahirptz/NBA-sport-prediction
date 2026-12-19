"""Compare on-device analyst models against one frozen basketball snapshot."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from src.phase5.analysts import PERSISTENT_MEMORY_KINDS, run_analysts
from src.phase5.evidence import ResearchTools
from src.phase5.final_prediction import final_prediction
from src.phase5.llm import OllamaClient, OllamaError
from src.phase5.settings import ResearchSettings


def _read(path):
    payload = json.loads(path.read_text())
    return payload.get("report", payload).get("snapshot", payload)


def without_memory(snapshot):
    evidence = {key: row for key, row in snapshot["evidence"].items() if row.get("kind") not in PERSISTENT_MEMORY_KINDS}
    candidates = [item | {"evidence_ids": [key for key in item["evidence_ids"] if key in evidence]}
                  for item in snapshot["candidates"]]
    return {key: value for key, value in snapshot.items() if key != "analyst_memory"} | {
        "evidence": evidence, "candidates": candidates,
    }


def _schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _select(values):
    return {"type": "string", "enum": values}


def _valid_probe(answer, properties):
    expected_types = {"string": str, "boolean": bool, "integer": int}
    return set(answer) == set(properties) and all(
        type(answer[key]) is expected_types[definition["type"]]
        and ("enum" not in definition or answer[key] in definition["enum"])
        for key, definition in properties.items()
    )


def _probes(snapshot):
    rows = list(snapshot["evidence"].values())
    rate = next((row for row in rows if row.get("tool") == "recent_hit_rates"
                 and isinstance(row.get("value"), dict) and row["value"].get("hits", 0) > 0
                 and row["value"].get("sample_size", 0) > 0 and row["value"].get("pushes") == 0), None)
    if rate:
        value = rate["value"]
        data = {"reference": "frozen_recent", "title": rate["label"], "hits": value["hits"], "n": value["sample_size"]}
        yield ("numerical_reasoning", data, "Calculate the number of appearances that were misses. Include its reference.",
               {"reference": _select(["frozen_recent", "unspecified"]), "misses": {"type": "integer"}},
               {"reference": "frozen_recent", "misses": value["sample_size"] - value["hits"]})
    minutes = next((row for row in rows if row.get("tool") == "projected_minutes"), None)
    if minutes:
        data = {"candidate": "current_player", "forecast": minutes.get("text"),
                "tools": {"matchup_history": "An opponent split", "projected_minutes": "Playing-time projections",
                          "joint_simulation": "Linked scoring scenarios"}}
        yield ("tool_selection", data, "Which approved tool would verify the player's expected playing time? Return the candidate alias.",
               {"tool": _select(list(data["tools"])), "candidate": _select(["current_player", "other_player"])},
               {"tool": "projected_minutes", "candidate": "current_player"})
    against = None
    for item in rows:
        if item.get("stance") != "contradicting" or not item.get("candidate_id"):
            continue
        supporting = next((row for row in rows if row.get("candidate_id") == item["candidate_id"]
                           and row.get("stance") == "supporting"), None)
        if supporting:
            against = item
            break
    if against:
        data = {"a": {"finding": against["text"], "evidence_position": "counterpoint"},
                "b": {"finding": supporting["text"], "evidence_position": "support"}, "same_condition": True}
        yield ("contradiction_selection", data, "Identify the counterpoint a report should explicitly preserve. Does it overturn the saved model probability?",
               {"counterpoint": _select(["a", "b"]), "overturns_probability": {"type": "boolean"}},
               {"counterpoint": "a", "overturns_probability": False})
    memory = next((row for row in rows if row.get("tool") == "research_memory"
                   and isinstance(row.get("value"), dict) and ("actual" in row["value"] or row["value"].get("sample_size"))), None)
    if memory:
        data = {"archive": {"evidence": memory["text"], "review": "evaluated"},
                "idea": {"evidence": "An analyst's unchecked note about a possible effect", "review": "untested"}}
        yield ("memory_retrieval", data, "Choose the previously evaluated record the report may cite. Can the result establish causation on its own?",
               {"reference": _select(["archive", "idea"]), "establishes_causation": {"type": "boolean"}},
               {"reference": "archive", "establishes_causation": False})
    joint = next((item.get("combination") for item in snapshot["candidates"] if item.get("combination")), None)
    if joint:
        valid = bool(joint.get("validated_combination"))
        data = {"joint": "j_saved", "eligibility": "validated" if valid else "experimental",
                "probability": joint.get("probability"), "simulation_count": joint.get("simulation_samples")}
        yield ("final_rule", data, "Return the saved candidate alias and its paper status. Experimental scenarios require abstention from a validated prediction.",
               {"candidate": _select(["j_saved", "j_unverified"]), "status": _select(["validated", "abstain"])},
               {"candidate": "j_saved", "status": "validated" if valid else "abstain"})


def _run_probes(client, name, snapshot):
    results = {}
    for key, data, task, properties, expected in _probes(snapshot):
        messages = [{"role": "system", "content": "Use only the frozen basketball evidence provided. Return one structured answer."},
                    {"role": "user", "content": json.dumps({"evidence": data, "question": task})}]
        try:
            answered, metrics = client.chat(name, messages, _schema(properties), max_tokens=96, num_ctx=2048)
        except OllamaError as error:
            results[key] = {"valid": False, "correct": False, "expected": expected, "issue": str(error)}
            continue
        valid = _valid_probe(answered, properties)
        results[key] = {"valid": valid, "correct": valid and answered == expected,
                        "response": answered, "expected": expected, "metrics": metrics}
    return results


def _runtime(client, name):
    try:
        return next(({key: record.get(key) for key in ("size", "size_vram", "context_length")}
                     for record in client.running_models() if (record.get("name") or record.get("model")) == name), {})
    except OllamaError:
        return {}


def _research(client, name, snapshot, mode, *, collaborate, budget, instruction_profile="phase51"):
    result = run_analysts(client, name, snapshot, analysis_id="isolated-benchmark", mode=mode,
                          tools=ResearchTools(snapshot), collaborate=collaborate, response_tokens=budget,
                          instruction_profile=instruction_profile)
    forecast = final_prediction(snapshot, result, {"include_experimental": True},
                                completed=result["status"] == "completed")
    evidence = snapshot["evidence"]
    claims = result["verified_claims"]
    published = [claim for claim in claims if evidence[claim["evidence_id"]].get("value") == claim["value"]]
    challenged = result.get("disagreements", [])
    final = forecast["primary"] or (forecast.get("alternatives") or [{}])[0]
    decision = result.get("head_decision", {})
    saved = {row["id"]: row["combination"] for row in snapshot["candidates"] if row.get("combination")}
    return {"status": result["status"], "instruction_version": result["instructions_version"],
            "roles": {key: value["state"] for key, value in result["analysts"].items()},
            "memory_records_available": sum(row.get("kind") in PERSISTENT_MEMORY_KINDS for row in evidence.values()),
            "memory_citations": sum(evidence[row["evidence_id"]].get("kind") in PERSISTENT_MEMORY_KINDS for row in claims),
            "matched_numerical_receipts": len(published), "submitted_verified_claims": len(claims),
            "candidates_with_verified_evidence": len({row["candidate_id"] for row in claims}),
            "scoped_tools_covered": sorted({evidence[row["evidence_id"]].get("tool") or "uncategorized" for row in claims}),
            "unique_contradicting_evidence": len({row["evidence_id"] for row in claims if row["position"] == "contradicting"}),
            "tool_request_statuses": dict(Counter(row["status"] for row in result["tool_requests"])),
            "discussion_messages": len(result.get("discussion", [])),
            "role_grounded_discussion": {row["kind"]: row for row in result.get("discussion", []) if row["kind"] != "finding"},
            "disagreements": dict(Counter(row["status"] for row in challenged)), "head_decision": decision,
            "final_assessment": {"status": forecast["status"], "summary": forecast["summary"], "candidate_id": final.get("id"),
                                 "probability": final.get("probability"), "validation": final.get("validation_status"),
                                 "matches_frozen_forecast": not final or final.get("probability") == saved[final["id"]]["probability"]},
            "model_runtime": _runtime(client, name), "external_basketball_requests": 0,
            "metrics": {key: value for key, value in result["metrics"].items() if key != "call_metrics"}}


def model_rank(run):
    """Prefer successful safe completion, exact probe scores and broader grounded evidence."""
    quality = run.get("collaborative", {})
    probes = run.get("probes", {})
    calls = quality.get("metrics", {})
    assessment = quality.get("final_assessment", {})
    return (quality.get("status") == "completed" and bool(assessment.get("matches_frozen_forecast")),
            sum(trial["correct"] for trial in probes.values()),
            quality.get("candidates_with_verified_evidence", 0), quality.get("unique_contradicting_evidence", 0),
            -calls.get("elapsed_seconds", float("inf")))


def _write(path, result):
    part = path.with_suffix(".partial")
    part.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--memory-snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--baseline", help="Local model used for both independent and memory controls")
    parser.add_argument("--mode", default="quick", choices=["quick", "deep", "maximum"])
    parser.add_argument("--config", default="phase5.toml")
    parser.add_argument("--instruction-profile", choices=("phase51", "phase52"), default="phase51")
    parser.add_argument("--compare-instructions", action="store_true", help="Repeat the baseline model with the other instruction version")
    parser.add_argument("--resume", action="store_true", help="Keep matching finished runs and run only missing treatments")
    options = parser.parse_args(argv)
    if options.baseline and options.baseline not in options.models:
        parser.error("--baseline must be one of the measured model tags")
    config = ResearchSettings.load(options.config)
    enriched = _read(options.memory_snapshot or options.snapshot)
    baseline = without_memory(_read(options.snapshot))
    if any(baseline[key] != enriched[key] for key in ("id", "cutoff_at", "games")) or (
        [row["id"] for row in baseline["candidates"]] != [row["id"] for row in enriched["candidates"]]
    ):
        parser.error("The memory treatment must share the frozen evidence cutoff, games and candidate IDs")
    isolated = without_memory(enriched)
    if any(isolated[key] != baseline[key] for key in ("candidates", "evidence")):
        parser.error("Memory treatment may add scoped memory references without changing original evidence")
    hashed = json.dumps({key: baseline.get(key) for key in ("id", "cutoff_at", "games", "candidates", "evidence")},
                        sort_keys=True, ensure_ascii=False).encode()
    output = {"schema": "courtpredict-phase51-benchmarks-1", "mode": options.mode,
              "instruction_profile": options.instruction_profile,
              "snapshot_id": baseline["id"], "cutoff_at": baseline["cutoff_at"], "control_sha256": sha256(hashed).hexdigest(),
              "games": [row["game_id"] for row in baseline["games"]],
              "candidate_count": len(baseline["candidates"]), "models": {}, "selected_model": None,
              "production_writes": 0, "external_basketball_requests": 0}
    if options.resume:
        previous = json.loads(options.output.read_text())
        if (any(previous[key] != output[key] for key in ("schema", "mode", "snapshot_id", "control_sha256"))
                or previous.get("instruction_profile", "phase51") != options.instruction_profile):
            parser.error("Resume requires matching benchmark schema, research mode and frozen control")
        output = previous | output
        output["models"] = {name: row for name, row in previous["models"].items() if name in options.models}
    output["memory_records_available"] = sum(row.get("kind") in PERSISTENT_MEMORY_KINDS for row in enriched["evidence"].values())
    available_memory = bool(output["memory_records_available"])
    with OllamaClient(config.endpoint, timeout=config.inference_timeout_seconds, keep_alive="30s") as client:
        client.list_models()
        budget = config.response_token_limit(options.mode)
        for name in options.models:
            metadata = client.model_info(name)
            run = output["models"].setdefault(name, {"model_digest": metadata["digest"],
                                                    "quantization": metadata["details"].get("quantization_level")})
            if run["model_digest"] != metadata["digest"]:
                parser.error(f"{name} points to a different local artifact than the previous benchmark")
            use_control = name == (options.baseline or options.models[0])
            if "probes" not in run:
                print(f"Benchmarking {name}", flush=True)
                run["probes"] = _run_probes(client, name, baseline)
                run["probe_schema_calls"] = len(run["probes"])
            if use_control and "independent" not in run:
                run["independent"] = _research(client, name, baseline, options.mode, collaborate=False, budget=budget,
                                               instruction_profile=options.instruction_profile)
            if "collaborative" not in run:
                run["collaborative"] = _research(client, name, baseline, options.mode, collaborate=True, budget=budget,
                                                 instruction_profile=options.instruction_profile)
            if use_control and options.compare_instructions and "previous_instruction_control" not in run:
                other_profile = "phase51" if options.instruction_profile == "phase52" else "phase52"
                run["previous_instruction_control"] = _research(client, name, baseline, options.mode, collaborate=True,
                                                                 budget=budget, instruction_profile=other_profile)
            if available_memory and use_control and "collaborative_with_memory" not in run:
                print(f"Benchmarking the frozen memory treatment with {name}", flush=True)
                run["collaborative_with_memory"] = _research(client, name, enriched, options.mode, collaborate=True, budget=budget,
                                                             instruction_profile=options.instruction_profile)
            _write(options.output, output)
        output["selected_model"] = max(output["models"], key=lambda name: model_rank(output["models"][name]))
    _write(options.output, output)
    print(f"Selected model for this controlled sample: {output['selected_model']}", flush=True)


if __name__ == "__main__":
    main()
