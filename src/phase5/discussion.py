"""Persist evidence-backed exchanges from bounded analyst collaboration."""

from collections import defaultdict


CHALLENGE_LIMITS = {"quick": 1, "deep": 2, "maximum": 3}


def _citations(condition):
    return list(dict.fromkeys(condition.get("contradicting", []) + condition.get("supporting", [])))


class Discussion:
    """Only record an exchange when an analyst selected verified evidence."""

    def __init__(self, book, mode, progress):
        self.book, self.mode, self.progress = book, mode, progress
        self.messages, self.disagreements = [], []
        self.shared = defaultdict(list)

    def phase(self, number):
        if self.progress is not None:
            self.progress({"stage": "discussion", "round": number, "state": "running"})

    def _record(self, number, kind, result, condition, *, status, challenge_id=None):
        references = _citations(condition)
        if not references:
            return None
        first = self.book.rows[references[0]]
        finding = condition.get("conclusion") or first.get("text") or first.get("label") or "Selected a saved evidence reference."
        message = {
            "id": f"message-{len(self.messages) + 1}", "round": number, "kind": kind,
            "agent_id": result["agent_id"], "role": result["role"], "candidate_id": condition["candidate_id"],
            "finding": finding, "evidence_ids": references, "verified": True, "status": status,
            "challenge_id": challenge_id, "assessment": condition.get("assessment"),
            "basis": "analyst_summary" if condition.get("conclusion") else "selected_reference",
        }
        self.messages.append(message)
        if self.progress is not None:
            self.progress({"stage": "discussion", "round": number, "state": "recorded", "discussion": message})
        return message

    def record_independent(self, result):
        for condition in result.get("conditions", []):
            finding = self._record(1, "finding", result, condition, status="shared")
            if finding:
                self.shared[condition["candidate_id"]].append(finding)

    def publish(self):
        receipt = {key: [item["id"] for item in rows] for key, rows in self.shared.items() if rows}
        if self.progress is not None and receipt:
            self.progress({"stage": "discussion", "round": 2, "state": "published", "findings_by_candidate": receipt})
        return receipt

    def _ordered(self, candidates):
        return [row for key in candidates for row in self.shared[key]]

    def _challenge_candidates(self):
        ranked = []
        for key, candidate in self.book.candidates.items():
            findings = self.shared[key]
            citations = {ref for row in findings for ref in row["evidence_ids"]}
            reviews = {row["assessment"] for row in findings}
            contrary = any(self.book.rows[ref].get("stance") == "contradicting" for ref in citations)
            dissent = "reject" in reviews or "insufficient" in reviews and "supporting" in reviews
            is_joint = candidate.get("kind") == "joint"
            if citations and (contrary or dissent or is_joint or candidate.get("status") == "research_only"):
                ranked.append((key, (is_joint, dissent, contrary, len(reviews))))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return [key for key, _ in ranked[:CHALLENGE_LIMITS[self.mode]]]

    def _response_role(self, candidate, challenge, specialists):
        relevant = set(challenge["evidence_ids"])
        challenge_rows = [self.book.rows[key] for key in relevant]
        challenge_tools = {row.get("tool") for row in challenge_rows}
        options = []
        for role in specialists:
            if role.id in {"skeptic", "head"}:
                continue
            seen = {ref for row in self.shared[candidate] if row["agent_id"] == role.id for ref in row["evidence_ids"]}
            available = [key for key in self.book.by_id[candidate]
                         if key not in (relevant | seen) and self.book.allowed(candidate, key, role.id)]
            same_tool = [key for key in available if self.book.rows[key].get("tool") in challenge_tools]
            revisitable = [key for key in same_tool if self.book.allowed(candidate, key, "skeptic")]
            if available:
                options.append((role.id, revisitable + same_tool + available,
                                (len(revisitable), len(same_tool), len(challenge_tools.intersection(role.tools)))))
        if options:
            role, priority, _ = max(options, key=lambda item: item[-1])
            return role, list(dict.fromkeys(priority))
        return None, []

    def review(self, review, specialists):
        planned = self._challenge_candidates()
        if not planned:
            return
        results = review("skeptic", "challenge", planned, self._ordered(planned), {})
        challenges = []
        for row in results.get("conditions", []):
            if not row.get("contradicting") or row.get("assessment") not in {"mixed", "insufficient", "reject"}:
                continue
            challenge = self._record(3, "challenge", results, row, status="raised")
            if challenge:
                challenges.append(challenge)

        revisitable = {}
        for challenge in challenges:
            candidate = challenge["candidate_id"]
            record = {
                "id": f"disagreement-{len(self.disagreements) + 1}", "candidate_id": candidate,
                "challenge_id": challenge["id"], "status": "unresolved", "evidence_ids": list(challenge["evidence_ids"]),
                "response_id": None, "resolution_id": None,
            }
            self.disagreements.append(record)
            role, priority = self._response_role(candidate, challenge, specialists)
            if not role:
                continue
            context = [challenge, *(item for item in self.shared[candidate] if item["agent_id"] != role)]
            result = review(role, "response", [candidate], context, {candidate: priority})
            row = next((item for item in result.get("conditions", []) if item["candidate_id"] == candidate), None)
            if row is None:
                continue
            novel = set(_citations(row)).intersection(priority)
            if not novel:
                continue
            response = self._record(3, "response", result, row, status="addressed", challenge_id=challenge["id"])
            record["response_id"] = response["id"]
            record["evidence_ids"] = list(dict.fromkeys(record["evidence_ids"] + response["evidence_ids"]))
            if visible := [ref for ref in response["evidence_ids"]
                            if ref in novel and self.book.allowed(candidate, ref, "skeptic")]:
                revisitable[candidate] = (record, challenge, response, visible)

        if revisitable:
            contexts = [entry for _, challenge, response, _ in revisitable.values() for entry in (challenge, response)]
            references = {key: row[-1] for key, row in revisitable.items()}
            check = review("skeptic", "recheck", list(revisitable), contexts, references)
            for row in check.get("conditions", []):
                if row.get("assessment") != "descriptive":
                    continue
                record, challenge, _, offered = revisitable[row["candidate_id"]]
                if not set(_citations(row)).intersection(offered):
                    continue
                resolution = self._record(3, "resolution", check, row, status="resolved", challenge_id=challenge["id"])
                record["status"] = "resolved"
                record["resolution_id"] = resolution["id"]
                record["evidence_ids"] = list(dict.fromkeys(record["evidence_ids"] + resolution["evidence_ids"]))

    def record_head(self, result):
        for condition in result.get("conditions", []):
            self._record(4, "decision", result, condition, status=condition["assessment"])

    def head_context(self):
        statuses = {row["challenge_id"]: row["status"] for row in self.disagreements}
        return [row | {"status": statuses.get(row.get("challenge_id") or row["id"], row["status"])}
                for row in sorted(self.messages, key=lambda row: row["round"], reverse=True)]

    def decision(self, head):
        if not head:
            return {"status": "unavailable", "candidate_ids": []}
        order = {"supporting": 0, "descriptive": 1, "mixed": 2}
        candidates = [row for row in head["conditions"]
                      if self.book.candidates[row["candidate_id"]].get("kind") == "joint"
                      and row["assessment"] in order and _citations(row)]
        candidates.sort(key=lambda row: order[row["assessment"]])
        keys = [row["candidate_id"] for row in candidates]
        return {"status": "reviewed" if keys else "abstained", "candidate_ids": keys}
