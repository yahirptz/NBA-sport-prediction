"""Historical target definitions and the frozen Phase 2 model registry."""
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from operator import ge, gt, le, lt

from src.preprocess import TARGETS as ACADEMIC_TARGETS

OPERATORS = {">=": ge, ">": gt, "<=": le, "<": lt}
DOUBLE_FIELDS = ("pts", "reb", "ast", "stl", "blk")


@dataclass(frozen=True)
class Target:
    statistic: str
    threshold: float
    operator: str = ">="
    target_type: str = "threshold"
    model_requirements: str | None = None
    trained_model_available: bool = False

    def evaluate(self, player):
        value = target_value(self.statistic, player)
        return (value, int(OPERATORS[self.operator](value, self.threshold))) if value is not None else (None, None)


STATS = {
    "pts": ("pts",), "reb": ("reb",), "ast": ("ast",), "fg3m": ("fg3m",),
    "stl": ("stl",), "blk": ("blk",), "tov": ("tov",), "minutes": ("minutes",),
    "fgm": ("fgm",), "fga": ("fga",), "fg3a": ("fg3a",), "ftm": ("ftm",), "fta": ("fta",),
    "ft_pct": ("ftm", "fta"), "oreb": ("oreb",), "dreb": ("dreb",), "stl_blk": ("stl", "blk"),
    "pts_reb": ("pts", "reb"), "pts_ast": ("pts", "ast"), "reb_ast": ("reb", "ast"),
    "pts_reb_ast": ("pts", "reb", "ast"), "double_double": DOUBLE_FIELDS, "triple_double": DOUBLE_FIELDS,
}
DEFAULT_THRESHOLDS = ACADEMIC_TARGETS | {
    "fg3m": 2, "stl": 1, "blk": 1, "tov": 2, "minutes": 25, "fga": 12, "fta": 4, "stl_blk": 2,
    "pts_reb": 25, "pts_ast": 23, "reb_ast": 8, "pts_reb_ast": 28, "double_double": 1, "triple_double": 1,
}
SPECIALIZED_CLASSIFICATION_THRESHOLDS = {"ftm": 4, "fta": 5}


def target_registry(overrides=None):
    """List supported target calculations and identify the three trained thresholds."""
    definitions = []
    for statistic, configuration in (DEFAULT_THRESHOLDS | (overrides or {})).items():
        options = configuration if isinstance(configuration, dict) else {"threshold": configuration}
        threshold = options["threshold"]
        operator = options.get("operator", ">=")
        if (statistic not in STATS or operator not in OPERATORS or isinstance(threshold, bool)
                or not isinstance(threshold, Real) or not isfinite(threshold) or threshold < 0):
            raise ValueError(f"Invalid target configuration for {statistic}")
        trained = ACADEMIC_TARGETS.get(statistic) == threshold and operator == ">="
        definitions.append(Target(statistic, threshold, operator,
                                  "binary" if statistic in {"double_double", "triple_double"} else "threshold",
                                  "Compatible frozen academic pipeline" if trained else "Validated trained model",
                                  trained))
    return definitions


def registry_rows(overrides=None):
    return [asdict(item) for item in target_registry(overrides)]


def target_value(statistic, player):
    """Compute a true outcome from one aligned player-game record."""
    fields = STATS.get(statistic)
    if fields is None:
        raise ValueError(f"Unsupported statistic {statistic!r}")
    values = [player.get(field) for field in fields]
    known = [value for value in values if not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)]
    if statistic in {"double_double", "triple_double"}:
        hits = sum(value >= 10 for value in known)
        required = 2 if statistic == "double_double" else 3
        if hits >= required:
            return 1
        return 0 if hits + len(values) - len(known) < required else None
    if statistic == "ft_pct":
        return values[0] / values[1] if len(known) == 2 and 0 <= values[0] <= values[1] and values[1] > 0 else None
    return sum(known) if len(known) == len(values) else None


def historical_joint_outcomes(view, player_id, definitions, *, limit=100):
    """Return aligned observed outcomes for one player's validated appearances."""
    from src.phase1.storage import latest_box

    definitions = tuple(definitions)
    if len(definitions) < 2 or limit < 1:
        raise ValueError("Choose two or more historical conditions and a positive sample limit")
    current = latest_box(view, "players")
    if current.empty:
        return {"player_id": player_id, "sample_size": 0, "joint_hits": 0, "joint_hit_rate": None, "games": []}
    appearances = current.loc[current.player_id.eq(player_id) & current.played.eq(True)].sort_values(
        ["game_date", "game_id"], ascending=False).head(limit)
    records = []
    for row in appearances.to_dict("records"):
        outcomes = [definition.evaluate(row)[1] for definition in definitions]
        if all(value is not None for value in outcomes):
            records.append({"game_id": row["game_id"], "game_date": str(row["game_date"])[:10],
                            "outcomes": outcomes, "all_hit": all(outcomes)})
    hits = sum(row["all_hit"] for row in records)
    return {"player_id": player_id, "conditions": [asdict(item) for item in definitions],
            "sample_size": len(records), "missing_outcome_games": len(appearances) - len(records),
            "joint_hits": hits, "joint_hit_rate": hits / len(records) if records else None, "games": records}
