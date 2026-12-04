"""Record future training artifacts and reviews independently of the frozen inference path."""
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from src.phase1.storage import atomic_bytes, job_lock, timestamp, utc_now


class ModelRegistry:
    """Persist candidate evidence and review decisions for a future promotion workflow."""

    def __init__(self, root, *, now=utc_now):
        self.root = Path(root) / "model-registry"
        self.now = now

    @staticmethod
    def _write(path, value):
        atomic_bytes(path, json.dumps(value, allow_nan=False, sort_keys=True, indent=2).encode())

    def register_candidate(self, artifact, *, dataset_version, training_cutoff, feature_schema, feature_columns,
                           training_run):
        """Store a candidate and the data/split metadata required to review it."""
        artifact = Path(artifact)
        cutoff = timestamp(training_cutoff)
        now = timestamp(self.now())
        feature_columns = list(feature_columns)
        if (not dataset_version or not feature_schema or not feature_columns
                or len(set(feature_columns)) != len(feature_columns) or cutoff >= now
                or not training_run.get("configuration") or not training_run.get("algorithm")):
            raise ValueError("Candidate registration requires a past cutoff, ordered schema and training configuration")
        payload = artifact.read_bytes()
        version = sha256(payload).hexdigest()
        folder = self.root / "candidates" / version
        run_id = uuid4().hex
        document = dict(run_id=run_id, model_version=version, artifact="model.joblib", registered_at=now.isoformat(),
                        dataset_version=dataset_version, training_cutoff=cutoff.isoformat(), feature_schema=feature_schema,
                        feature_columns=feature_columns, training_run=training_run, role="candidate")
        with job_lock(self.root):
            if not (folder / "model.joblib").exists():
                atomic_bytes(folder / "model.joblib", payload)
            self._write(folder / f"{run_id}.json", document)
        return document

    def record_comparison(self, *, champion_version, challenger_version, validation_start, validation_end, metrics):
        observed = timestamp(self.now())
        start, end = timestamp(validation_start), timestamp(validation_end)
        if (not champion_version or not challenger_version or champion_version == challenger_version
                or start >= end or end > observed or not metrics):
            raise ValueError("Record distinct versions and completed chronological validation evidence")
        comparison_id = uuid4().hex
        evidence = dict(comparison_id=comparison_id, champion=champion_version, challenger=challenger_version,
                        validation_start=start.isoformat(), validation_end=end.isoformat(), metrics=metrics,
                        recorded_at=observed.isoformat())
        self._write(self.root / "comparisons" / f"{comparison_id}.json", evidence)
        return evidence

    def review(self, comparison, *, decision, reviewer):
        """Append an explicit recommendation. Phase 2 continues to load its frozen artifacts."""
        if decision not in {"hold", "promote", "rollback"} or not reviewer:
            raise ValueError("A review requires an explicit decision and reviewer")
        identifier = comparison.get("comparison_id", "")
        if len(identifier) != 32 or any(char not in "0123456789abcdef" for char in identifier):
            raise ValueError("Review requires a recorded comparison")
        if not (self.root / "comparisons" / f"{identifier}.json").is_file():
            raise ValueError("Review requires a recorded comparison")
        result = dict(comparison_id=identifier, decision=decision, reviewer=reviewer,
                      recorded_at=timestamp(self.now()).isoformat())
        self._write(self.root / "reviews" / f"{uuid4().hex}.json", result)
        return result
