"""Universal legs and shared, point-in-time NBA game scenarios."""
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations, islice, zip_longest
from math import ceil, floor, inf, isfinite, prod
from numbers import Real

import numpy as np
import pandas as pd

from src.phase1.storage import timestamp
from src.phase1.features import LEGACY_FINAL_HOUR
from src.phase1.pipeline import regular_history
from src.phase2.targets import DOUBLE_FIELDS, OPERATORS, target_value
from src.phase3.distribution import COMBINATIONS, EASTERN, SUPPORTED_TARGETS
from src.phase4.joint import OWN_HISTORY_MIX, PHASE4_METHOD, PropLeg, _wilson, combination_issues as player_issues

MARKETS = ("player_prop", "moneyline", "spread", "game_total", "team_total")
TEAM_STAT = {"moneyline": "win", "spread": "margin", "game_total": "points", "team_total": "points"}
SLATE_VERSION = "phase42-games-environment-v1"
PLAYER_STATS = {*SUPPORTED_TARGETS, "oreb", "dreb", "fg2m", "fg2a"}
ALIASES = {"player": "player_prop", "prop": "player_prop", "total": "game_total", "team_moneyline": "moneyline",
           "team_spread": "spread", "point_spread": "spread"}
_SIGNS = {"over": ">", "under": "<", "at_least": ">=", "at_most": "<=", "cover": ">", "fail_to_cover": "<", "win": ">"}
_OPPOSITE = {">": "<=", ">=": "<", "<": ">=", "<=": ">"}


def _identity(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid NBA player or team identifier {value!r}") from exc
    if isinstance(value, (bool, np.bool_)) or parsed <= 0 or isinstance(value, Real) and parsed != value:
        raise ValueError(f"Invalid NBA player or team identifier {value!r}")
    return parsed


@dataclass(frozen=True)
class SlateLeg:
    """One NBA condition. A spread line is the handicap added to the selected side."""

    game_id: str
    market_type: str
    stat: str | None = None
    threshold: float = 0.0
    operator: str = ">"
    player_id: int | None = None
    team_id: int | None = None

    def __post_init__(self):
        if self.game_id is None or not (game_id := str(self.game_id).strip()):
            raise ValueError("An NBA game identifier is required")
        market = ALIASES.get(self.market_type, self.market_type)
        op = _SIGNS.get(self.operator, self.operator)
        line = self.threshold
        if market not in MARKETS or op not in OPERATORS:
            raise ValueError("Unsupported statistical market or comparison")
        if (not isinstance(line, Real) or isinstance(line, (bool, np.bool_)) or not isfinite(line)
                or (market != "spread" and line < 0)):
            raise ValueError("A finite threshold is required. Only spread handicaps can be negative")
        if market == "moneyline" and (line != 0 or op != ">"):
            raise ValueError("A moneyline leg must select a team to win")
        if market == "player_prop":
            if self.stat not in PLAYER_STATS:
                raise ValueError("Unsupported player statistic")
            object.__setattr__(self, "player_id", _identity(self.player_id))
        elif self.player_id is not None:
            raise ValueError("Only a player prop may name a player")
        if market in {"moneyline", "spread", "team_total"} or self.team_id is not None:
            if market == "game_total":
                raise ValueError("A game total covers both teams")
            object.__setattr__(self, "team_id", _identity(self.team_id))
        object.__setattr__(self, "stat", self.stat if market == "player_prop" else TEAM_STAT[market])
        object.__setattr__(self, "game_id", game_id)
        object.__setattr__(self, "market_type", market)
        object.__setattr__(self, "operator", op)
        object.__setattr__(self, "threshold", float(line) or 0.0)

    @property
    def event_key(self):
        subject = self.player_id if self.market_type == "player_prop" else self.team_id
        return self.game_id, self.market_type, subject, self.stat, self.operator, self.threshold

    @property
    def leg_id(self):
        return sha256(repr(self.event_key).encode()).hexdigest()[:24]

    @property
    def direction(self):
        greater = self.operator in {">", ">="}
        if self.market_type == "moneyline":
            return "win"
        if self.market_type == "spread":
            return "cover" if greater else "fail_to_cover"
        return "over" if greater else "under"

    def to_dict(self):
        return {"leg_id": self.leg_id, "game_id": self.game_id, "market_type": self.market_type, "stat": self.stat,
                "threshold": self.threshold, "operator": self.operator, "direction": self.direction,
                "player_id": self.player_id, "team_id": self.team_id}

    @classmethod
    def parse(cls, raw):
        if isinstance(raw, cls):
            return raw
        return cls(raw["game_id"], raw.get("market_type", "player_prop"), raw.get("stat", raw.get("statistic")),
                   raw.get("threshold", raw.get("line", 0.0)), raw.get("operator", raw.get("direction", ">")),
                   raw.get("player_id"), raw.get("team_id"))

    def masks(self, values):
        line = -self.threshold if self.market_type == "spread" else self.threshold
        wins = OPERATORS[self.operator](values, line)
        pushes = np.equal(values, line) & (self.operator in {">", "<"}) & (self.market_type != "moneyline")
        return wins, pushes


UniversalLeg = SlateLeg


def team_value(leg, home, away, home_team_id, away_team_id):
    """Use team-perspective scores or raw scoring margin before applying a handicap."""
    if leg.market_type == "game_total":
        return home + away
    if leg.team_id not in (home_team_id, away_team_id):
        raise ValueError("The selected team is not part of the game")
    score, opponent = (home, away) if leg.team_id == home_team_id else (away, home)
    return score if leg.market_type == "team_total" else score - opponent


def player_value(stat, row):
    """Read a supported player outcome, deriving two-point fields from verified shots."""
    if stat in {"fg2m", "fg2a"}:
        total, threes = ("fgm", "fg3m") if stat == "fg2m" else ("fga", "fg3a")
        if row.get(total) is None or row.get(threes) is None:
            return None
        return row[total] - row[threes]
    return target_value(stat, row)


def _integer_bounds(operator, value):
    if operator == ">":
        return floor(value) + 1, inf
    if operator == ">=":
        return ceil(value), inf
    if operator == "<":
        return -inf, ceil(value) - 1
    return -inf, floor(value)


def _score_constraint(leg, home, *, negate=False):
    op = _OPPOSITE[leg.operator] if negate else leg.operator
    low, high = _integer_bounds(op, -leg.threshold if leg.market_type == "spread" else leg.threshold)
    if leg.market_type == "game_total":
        return "total", low, high
    if leg.market_type == "team_total":
        return "home" if leg.team_id == home else "away", low, high
    return ("margin", low, high) if leg.team_id == home else ("margin", -high, -low)


def _score_feasible(constraints):
    """Eliminate away score exactly over integers for each ordinary winning side."""
    bounds = {"home": (0, inf), "away": (0, inf), "margin": (-inf, inf), "total": (0, inf)}
    for stat, low, high in constraints:
        previous_low, previous_high = bounds[stat]
        bounds[stat] = max(low, previous_low), min(high, previous_high)
    if any(low > high for low, high in bounds.values()):
        return False
    team_low, team_high = bounds["home"]
    away_low, away_high = bounds["away"]
    total_low, total_high = bounds["total"]
    margin_low, margin_high = bounds["margin"]
    for delta_low, delta_high in ((margin_low, min(-1, margin_high)), (max(1, margin_low), margin_high)):
        if delta_low > delta_high:
            continue
        low, high = team_low, team_high
        lower = ((0, away_low), (-1, total_low), (1, -delta_high))
        upper = ((0, away_high), (-1, total_high), (1, -delta_low))
        for (a, b), (c, d) in ((lo, hi) for lo in lower for hi in upper if lo[1] != -inf and hi[1] != inf):
            slope, intercept = a - c, d - b
            if slope > 0:
                high = min(high, intercept // slope)
            elif slope < 0:
                low = max(low, -((-intercept) // slope))
            elif intercept < 0:
                low, high = 1, 0
        if low <= high:
            return True
    return False


def _allocation(player_groups, home, away, team_by_player):
    """Lower bounds avoid impossible team totals for specified players or assists."""
    totals = defaultdict(list)
    for player_id, conditions in player_groups.items():
        team = team_by_player.get(player_id) or next((leg.team_id for leg in conditions if leg.team_id), None)
        lower = {leg.stat: max(0, _integer_bounds(leg.operator, leg.threshold)[0]) for leg in conditions
                 if leg.operator in {">", ">="}}
        made_twos = lower.get("fg2m", 0)
        made_threes = lower.get("fg3m", 0)
        shots = 2 * max(lower.get("fgm", 0), made_twos + made_threes) + made_threes
        points = max(shots + lower.get("ftm", 0), lower.get("pts", 0))
        totals[team].append((points, lower.get("ast", 0)))
    constraints = []
    for side, team in (("home", home), ("away", away)):
        roster = totals.get(team)
        if not roster:
            continue
        floor_points = max(sum(p for p, _ in roster), 2 * sum(a for _, a in roster), max(p + 2 * a for p, a in roster))
        constraints.append((side, floor_points, inf))
    return constraints


def _sides(game):
    if isinstance(game, GameScenarios):
        return game.home_team_id, game.away_team_id, game.team_by_player
    return _identity(game["home_team_id"]), _identity(game["away_team_id"]), game.get("team_by_player", {})


def combination_issues(legs, games=None):
    """Reject duplicate, contradictory, and provably redundant conditions."""
    legs = tuple(SlateLeg.parse(leg) for leg in legs)
    if not 2 <= len(legs) <= 8:
        return ("Choose two to eight conditions for manual analysis",)
    if len({leg.event_key for leg in legs}) != len(legs):
        return ("Duplicate statistical conditions",)
    by_game = defaultdict(list)
    for leg in legs:
        by_game[leg.game_id].append(leg)
    for game_id, group in by_game.items():
        prop_groups, team_conditions = defaultdict(list), []
        for leg in group:
            if leg.market_type == "player_prop":
                prop_groups[leg.player_id].append(leg)
            else:
                team_conditions.append(leg)
        for conditions in prop_groups.values():
            if len({leg.team_id for leg in conditions if leg.team_id}) > 1:
                return ("A player cannot represent opposing teams in one game",)
            supported = [PropLeg(leg.stat, leg.operator, leg.threshold) for leg in conditions
                         if leg.stat in SUPPORTED_TARGETS]
            # The original helper's upper limit is four, so check every relevant subset for manual longer builds.
            if len(supported) >= 2:
                for subset in combinations(supported, min(4, len(supported))):
                    if issues := player_issues(subset):
                        return issues
            by_stat = defaultdict(list)
            for leg in conditions:
                if leg.stat != "minutes":
                    by_stat[leg.stat].append(_integer_bounds(leg.operator, leg.threshold))
            if any(max(low for low, _ in bounds) > min(high for _, high in bounds) for bounds in by_stat.values()):
                return ("Contradictory player conditions",)
            if any(sum(low != -inf for low, _ in bounds) > 1 or sum(high != inf for _, high in bounds) > 1
                   for bounds in by_stat.values()):
                return ("Redundant player thresholds",)
        if games is None:
            identities = sorted({leg.team_id for leg in group if leg.team_id is not None})
            if len(identities) > 2:
                return ("A game has only two opposing teams",)
            home, away = (identities + [0, -1])[:2]
            teams = {}
        else:
            if game_id not in games:
                return ("A condition refers to an unavailable game",)
            home, away, teams = _sides(games[game_id])
            if any(leg.team_id and (leg.team_id not in (home, away) or teams.get(leg.player_id, leg.team_id) != leg.team_id)
                   for leg in group):
                return ("A condition conflicts with a game's saved team identity",)
        allocation = _allocation(prop_groups, home, away, teams)
        constraints = [_score_constraint(leg, home) for leg in team_conditions]
        if not _score_feasible(allocation + constraints):
            return ("Contradictory team scores, margins, or player scoring requirements",)
        for index, leg in enumerate(team_conditions):
            other = allocation + constraints[:index] + constraints[index + 1:]
            if not _score_feasible(other + [_score_constraint(leg, home, negate=True)]):
                return ("Redundant team outcome conditions",)
    return ()


def _as_vector(values, *, integers=False):
    numeric = np.asarray(values)
    if (numeric.ndim != 1 or not len(numeric) or numeric.dtype.kind not in "iuf" or not np.isfinite(numeric).all()
            or (numeric < 0).any() or integers and (np.floor(numeric) != numeric).any()):
        raise ValueError("A game scenario requires finite nonnegative box-score vectors")
    return numeric


def _validate_player_box(values):
    makes_attempts = (("fgm", "fga"), ("fg3m", "fg3a"), ("fg2m", "fg2a"), ("ftm", "fta"))
    if any({made, attempts} <= values.keys() and (values[made] > values[attempts]).any()
           for made, attempts in makes_attempts):
        raise ValueError("Made shots cannot exceed shot attempts in a player game scenario")
    if {"fgm", "fga", "fg3m", "fg3a"} <= values.keys():
        two_made = values["fgm"].astype(float, copy=False) - values["fg3m"]
        two_attempts = values["fga"].astype(float, copy=False) - values["fg3a"]
        if (two_made < 0).any() or (two_attempts < two_made).any():
            raise ValueError("Player game scenarios require coherent two-point and three-point shooting")
    if {"pts", "fgm", "fg3m", "ftm"} <= values.keys():
        points = 2. * values["fgm"] + values["fg3m"] + values["ftm"]
        if (values["pts"] != points).any():
            raise ValueError("Player game scenario points must equal made baskets and free throws")


@dataclass
class GameScenarios:
    game_id: str
    home_team_id: int
    away_team_id: int
    cutoff_at: str
    home_scores: np.ndarray | None
    away_scores: np.ndarray | None
    players: dict
    team_by_player: dict = field(default_factory=dict)
    player_metadata: dict = field(default_factory=dict)
    coupled_players: frozenset = field(default_factory=frozenset)
    model_versions: dict = field(default_factory=dict)
    scheduled_tipoff_at: str | None = None
    team_support: int | None = None
    prediction_timestamp: str | None = None

    def __post_init__(self):
        self.game_id = str(self.game_id)
        self.home_team_id, self.away_team_id = _identity(self.home_team_id), _identity(self.away_team_id)
        if self.home_team_id == self.away_team_id:
            raise ValueError("Expected two different teams")
        self.cutoff_at = timestamp(self.cutoff_at).isoformat()
        self.prediction_timestamp = timestamp(self.prediction_timestamp or self.cutoff_at).isoformat()
        if self.scheduled_tipoff_at:
            self.scheduled_tipoff_at = timestamp(self.scheduled_tipoff_at).isoformat()
            if timestamp(self.cutoff_at) >= timestamp(self.scheduled_tipoff_at):
                raise ValueError("Game simulation inputs must precede scheduled tipoff")
        self.team_by_player = {_identity(key): _identity(value) for key, value in self.team_by_player.items()}
        if set(self.team_by_player.values()) - {self.home_team_id, self.away_team_id}:
            raise ValueError("A player simulation refers to a team outside this game")
        self.players = {_identity(pid): {stat: _as_vector(values, integers=stat != "minutes") for stat, values in line.items()}
                        for pid, line in self.players.items()}
        if any(len({len(vector) for vector in box.values()}) > 1 for box in self.players.values()):
            raise ValueError("A player game scenario requires shooting vectors aligned on the same draws")
        for box in self.players.values():
            _validate_player_box(box)
        if (self.home_scores is None) != (self.away_scores is None):
            raise ValueError("Both home and away scores are needed for team outcomes")
        lengths = {len(vector) for line in self.players.values() for vector in line.values()}
        if self.home_scores is not None:
            self.home_scores = _as_vector(self.home_scores, integers=True).astype(np.int64, copy=False)
            self.away_scores = _as_vector(self.away_scores, integers=True).astype(np.int64, copy=False)
            if len(self.home_scores) != len(self.away_scores) or np.any(self.home_scores == self.away_scores):
                raise ValueError("Paired score draws must share sample size and have a game winner")
            lengths.update((len(self.home_scores), len(self.away_scores)))
        if len(lengths) != 1:
            raise ValueError("Scenario vectors must exist and share the same sample size within a game")
        self.samples = lengths.pop()

    def values(self, leg):
        if leg.game_id != self.game_id:
            raise ValueError("A condition refers to the wrong game scenario")
        if leg.market_type == "player_prop":
            if (leg.player_id not in self.players or leg.stat not in self.players[leg.player_id]
                    or leg.team_id is not None and self.team_by_player.get(leg.player_id) != leg.team_id):
                raise ValueError("This player, team identity, or statistic has no usable pregame distribution")
            return self.players[leg.player_id][leg.stat]
        if self.home_scores is None:
            raise ValueError("A coherent score distribution is unavailable for this game")
        return team_value(leg, self.home_scores, self.away_scores, self.home_team_id, self.away_team_id)


def observed_totals(view, cutoff):
    """Return totals from complete verified boxes available strictly before the forecast day."""
    cutoff = timestamp(cutoff)
    teams, versions = regular_history(view.read("teams")), view.read("box_versions")
    if teams.empty or versions.empty:
        return {}
    explicit = versions.retrieved_at.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    clocks = pd.to_datetime(versions.retrieved_at.where(explicit), utc=True, format="mixed", errors="coerce")
    known = versions.loc[versions.revision.eq("seed") | clocks.le(cutoff)].drop_duplicates("game_id", keep="last")
    data = teams.merge(known[["game_id", "revision"]], on=["game_id", "revision"], how="inner")
    local = cutoff.tz_convert(EASTERN)
    dates = data.game_date.astype("string").str[:10]
    legacy_boundary = (local.tz_localize(None) - pd.Timedelta(hours=LEGACY_FINAL_HOUR)).date().isoformat()
    data = data.loc[dates.lt(local.date().isoformat()) & (~data.revision.eq("seed") | dates.lt(legacy_boundary))]
    actual = data.groupby("game_id").agg(total=("pts", "sum"), sides=("team_id", "nunique"), rows=("pts", "count"))
    return actual.loc[actual.sides.eq(2) & actual.rows.eq(2), "total"].to_dict()


def _seed(seed, *identity):
    return int.from_bytes(sha256(repr((seed, *identity)).encode()).digest()[:8], "big")


def _environment_draws(weights, totals, own_games, score_rank, rng):
    """Condition intact donor rows on matched historical total-score thirds."""
    if own_games < 18 or not np.isfinite(totals).all() or len(set(totals[:own_games])) < 10:
        return rng.choice(len(weights), size=len(score_rank), p=weights), False
    order = np.argsort(totals, kind="stable")
    mass = weights[order].cumsum()
    mass[-1] = 1.0
    group = np.minimum((score_rank * 3).astype(int), 2)
    uniform = (group + rng.random(len(group))) / 3
    return order[np.searchsorted(mass, uniform, side="right")], True


def _player_scenarios(player, record, history, score_rank, samples, seed):
    donors = player["donors"]
    fields = {key: idx for idx, key in enumerate(donors["columns"])}
    data = donors["data"]
    own = donors["own_games"]
    weights = np.array(donors["weights"], dtype=float)
    if record.get("method") == PHASE4_METHOD:
        weights *= 1 - OWN_HISTORY_MIX
        weights[:own] += OWN_HISTORY_MIX / own
    rng = np.random.default_rng(_seed(seed, record["game"]["game_id"], player["player_id"]))
    if history and "game_id" in fields and score_rank is not None:
        totals = np.array([history.get(str(row[fields["game_id"]]), np.nan) for row in data], dtype=float)
        positions, coupled = _environment_draws(weights, totals, own, score_rank, rng)
    else:
        positions, coupled = rng.choice(len(weights), size=samples, p=weights), False
    values = {}
    for key in fields.keys() & PLAYER_STATS:
        vector = np.array([row[fields[key]] for row in data], dtype=float)
        if np.isfinite(vector).all():
            values[key] = vector[positions]
    for key, total, threes in (("fg2m", "fgm", "fg3m"), ("fg2a", "fga", "fg3a")):
        if {total, threes} <= values.keys() and (values[total] >= values[threes]).all():
            values[key] = values[total] - values[threes]
    return values, coupled


def game_scenarios(record, team_forecast=None, *, samples=5_000, seed=42, history=None):
    """Create a reusable local game bank using original player and team inputs."""
    if type(samples) is not int or not 1 <= samples <= 100_000:
        raise ValueError("Choose between 1 and 100,000 scenario draws")
    game = record["game"]
    versions = {}
    home, away, score_rank = None, None, None
    if team_forecast is not None:
        if hasattr(team_forecast, "simulate"):
            scores = team_forecast.simulate(samples, _seed(seed, game["game_id"], "team"))
            team_manifest = team_forecast.snapshot()
            team_ids = tuple(team_manifest.get("team_ids", (game["home_team_id"], game["away_team_id"])))
            if str(team_manifest.get("game_id", game["game_id"])) != str(game["game_id"]) or team_ids != (
                    game["home_team_id"], game["away_team_id"]):
                raise ValueError("The team forecast does not belong to this game and teams")
            versions["teams"] = team_manifest["version"]
            versions["team_cutoff"] = team_manifest.get("cutoff_at")
            if (versions["team_cutoff"] and game.get("tipoff_at")
                    and timestamp(versions["team_cutoff"]) >= timestamp(game["tipoff_at"])):
                raise ValueError("Team score inputs must precede scheduled tipoff")
        else:
            scores = np.asarray(team_forecast)
            team_manifest = {}
        if scores.shape != (samples, 2):
            raise ValueError("Expected one paired score per game simulation")
        home, away = scores.T
        rng = np.random.default_rng(_seed(seed, game["game_id"], "total-rank"))
        order = np.lexsort((rng.random(samples), home + away))
        score_rank = np.empty(samples)
        score_rank[order] = (np.arange(samples) + .5) / samples
        versions["teams"] = versions.get("teams", "joint-box-score")
    else:
        team_manifest = {}
    versions["players"] = record.get("model_version", record.get("method", "weighted-observed-box-scores"))
    players, teams, meta, linked = {}, {}, {}, set()
    for row in record.get("players", []):
        if not row.get("donors") or row.get("state") == "excluded" or row.get("availability") in {"confirmed_unavailable", "out"}:
            continue
        player_id = _identity(row["player_id"])
        values, coupled = _player_scenarios(row, record, history, score_rank, samples, seed)
        players[player_id] = values
        teams[player_id] = row["team_id"]
        meta[player_id] = {key: row[key] for key in ("player_name", "availability", "availability_evidence", "team", "quality") if key in row}
        meta[player_id]["support"] = row["donors"]["own_games"]
        if coupled:
            linked.add(player_id)
    return GameScenarios(game["game_id"], game["home_team_id"], game["away_team_id"], record["cutoff_at"], home, away,
                         players, teams, meta, frozenset(linked), versions, game.get("tipoff_at"), team_manifest.get("support"),
                         record.get("created_at"))


def _round_robin(groups):
    for batch in zip_longest(*groups):
        yield from (value for value in batch if value is not None)


def _subject_order(bucket):
    subjects = defaultdict(list)
    for leg, _ in bucket:
        subjects[leg.player_id or leg.team_id].append(leg)
    return list(_round_robin(subjects.values()))


def _candidate_stream(pool, game_pools, length):
    def across_games(legs):
        return len({leg.game_id for leg in legs}) > 1

    return (_round_robin([combinations(game, length) for game in game_pools]),
            filter(across_games, combinations(pool, length)))


class SlateAnalysis:
    """Evaluate a slate with coherent within-game sampling and explicit cross-game assumptions."""

    def __init__(self, banks):
        bank_list = list(banks.values() if isinstance(banks, dict) else banks)
        self.games = {bank.game_id: bank for bank in bank_list}
        if len(self.games) != len(bank_list):
            raise ValueError("Use exactly one pregame scenario bank per game")
        self._masks = {}

    def _leg(self, raw):
        leg = SlateLeg.parse(raw)
        game = self.games.get(leg.game_id)
        if game is None:
            raise ValueError("A condition refers to an unavailable game")
        if leg.market_type == "player_prop" and leg.team_id is None and leg.player_id in game.team_by_player:
            leg = SlateLeg.parse(leg.to_dict() | {"team_id": game.team_by_player[leg.player_id]})
        masks = self._masks.get(leg)
        if masks is None:
            values = game.values(leg)
            masks = self._masks[leg] = leg.masks(values)
        wins, pushes = masks
        meta = game.player_metadata.get(leg.player_id, {})
        model_key = "players" if leg.market_type == "player_prop" else "teams"
        team_cutoff = game.model_versions.get("team_cutoff")
        uses_team = model_key == "teams" or leg.player_id in game.coupled_players
        cutoff_at = max(timestamp(game.cutoff_at), timestamp(team_cutoff)).isoformat() if uses_team and team_cutoff else game.cutoff_at
        prediction_at = max(timestamp(cutoff_at), timestamp(game.prediction_timestamp)).isoformat()
        result = leg.to_dict() | {"probability": float(wins.mean()), "push_probability": float(pushes.mean()),
                                 "loss_probability": float(np.logical_not(wins | pushes).mean()),
                                 "model_version": game.model_versions.get(model_key, SLATE_VERSION), "data_cutoff": cutoff_at,
                                 "prediction_timestamp": prediction_at, "tipoff_at": game.scheduled_tipoff_at,
                                 "validation_status": "shadow", "historical_support": meta.get("support", game.team_support),
                                 "availability": meta.get("availability"), "availability_evidence": meta.get("availability_evidence"),
                                 "player_name": meta.get("player_name"), "team": meta.get("team")}
        return leg, game, masks, result

    def individual(self, leg):
        return self._evaluate([leg], allow_single=True)

    def evaluate(self, legs):
        return self._evaluate(legs, allow_single=False)

    def _evaluate(self, legs, *, allow_single):
        parsed = [self._leg(raw) for raw in legs]
        if (not allow_single or len(parsed) != 1) and (issues := combination_issues([entry[0] for entry in parsed], self.games)):
            raise ValueError(issues[0])
        grouped = defaultdict(list)
        rows = []
        for leg, game, masks, result in parsed:
            grouped[leg.game_id].append((leg, masks))
            rows.append(result)
        games, risks = [], []
        for game_id, bucket in grouped.items():
            game = self.games[game_id]
            wins, pushes = zip(*(masks for _, masks in bucket), strict=True)
            p = float(np.logical_and.reduce(wins).mean())
            acceptable = float(np.logical_and.reduce(np.logical_or(wins, pushes)).mean())
            participants = {leg.player_id for leg, _ in bucket if leg.player_id is not None}
            mixed = any(leg.market_type != "player_prop" for leg, _ in bucket) and bool(participants)
            complete_link = participants <= game.coupled_players
            if (len(participants) > 1 or mixed) and not complete_link:
                risks.append(f"{game_id} has limited matched historical game environments; some player draws are unlinked")
            games.append({"game_id": game_id, "probability": p, "acceptance_probability": acceptable,
                          "samples": game.samples, "mc_interval": _wilson(p, game.samples),
                          "dependence": "historical_total_score_strata" if (mixed or len(participants) > 1) and complete_link
                          else "unlinked_player_fallback" if mixed or len(participants) > 1
                          else "intact_player_boxes" if participants else "paired_team_scores"})
        scope, market_group = combination_groups(rows)
        probability = prod(game["probability"] for game in games)
        if len(games) > 1:
            risks.append("Different games factor conditionally; cross-game common errors have not been calibrated")
        if any(row["player_id"] for row in rows):
            risks.append("Conditional on listed players appearing; sampled player boxes are not a complete roster simulation")
        cutoffs = [timestamp(row["data_cutoff"]) for row in rows]
        acceptance = prod(game["acceptance_probability"] for game in games)
        return {"legs": rows, "game_ids": list(grouped), "probability": probability, "joint_probability": probability,
                "push_probability": max(0.0, acceptance - probability), "loss_probability": 1.0 - acceptance,
                "independence": prod(row["probability"] for row in rows), "per_game": games, "scope": scope,
                "market_group": market_group, "validation_status": "shadow", "model_version": SLATE_VERSION,
                "cutoff_at": max(cutoffs).isoformat(), "assumptions": risks,
                "mc_interval": [prod(game["mc_interval"][0] for game in games), prod(game["mc_interval"][1] for game in games)],
                "cross_game_dependence_bounds": [max(0.0, sum(game["probability"] for game in games) + 1 - len(games)),
                                                 min(game["probability"] for game in games)],
                "market_quote": None, "market_comparison": "No verified exact combined quote with settlement rules"}

    def generate(self, legs, *, lengths=(2, 3, 4), limit=16, max_candidates=30, max_evaluations=240,
                 min_probability=.12, max_probability=.92):
        """Search a bounded, game- and market-diverse prefiltered candidate pool."""
        lengths = tuple(dict.fromkeys(lengths))
        if not lengths or set(lengths) - {2, 3, 4, 5} or min(limit, max_candidates, max_evaluations) <= 0:
            raise ValueError("Automatic analysis uses two through five conditions and positive search limits")
        buckets = defaultdict(lambda: defaultdict(list))
        seen = set()
        for entry in legs:
            try:
                leg, _, _, result = self._leg(entry)
            except ValueError:
                continue
            if leg.event_key in seen or not min_probability <= result["probability"] <= max_probability:
                continue
            seen.add(leg.event_key)
            buckets[leg.game_id][leg.market_type].append((leg, result))
        for markets in buckets.values():
            for bucket in markets.values():
                bucket.sort(key=lambda pair: (-_support(pair[1]), abs(pair[1]["probability"] - .60), pair[0].leg_id))
        local = [list(islice(_round_robin([_subject_order(bucket) for bucket in markets.values()]), min(12, max_candidates)))
                 for markets in buckets.values()]
        pool = list(islice(_round_robin(local), max_candidates))
        players = [leg for leg in pool if leg.market_type == "player_prop"]
        player_games = [[leg for leg in game if leg.market_type == "player_prop"] for game in local]
        streams = []
        for length in lengths:
            streams.extend(_candidate_stream(pool, local, length))
            if len(players) >= length:
                streams.extend(_candidate_stream(players, player_games, length))
        groups = defaultdict(list)
        examined = set()
        for combo in islice(_round_robin(streams), max_evaluations):
            key = tuple(sorted(leg.leg_id for leg in combo))
            if key in examined:
                continue
            examined.add(key)
            try:
                analysis = self.evaluate(combo)
            except ValueError:
                continue
            if min_probability <= analysis["probability"] <= max_probability:
                groups[(len(combo), analysis["scope"], analysis["market_group"])].append(analysis)
        for group in groups.values():
            group.sort(key=lambda row: (-min(_support(leg) for leg in row["legs"]), abs(row["probability"] - .45)))
        found = []
        for row in _round_robin(groups.values()):
            found.append(row)
            if len(found) == limit:
                break
        return found


def _support(leg):
    value = leg.get("historical_support")
    return value if isinstance(value, Real) else 0


def combination_groups(legs):
    games = {leg["game_id"] for leg in legs}
    people = {leg.get("player_id") for leg in legs if leg.get("player_id")}
    teams = {leg.get("team_id") for leg in legs if leg.get("team_id")}
    count = sum(leg["market_type"] == "player_prop" for leg in legs)
    market = "player_only" if count == len(legs) else "mixed" if count else "team_only"
    scope = "cross_game" if len(games) > 1 else "single_player" if count == len(legs) and len(people) == 1 else (
        "same_team" if teams and len(teams) == 1 else "opposing_players" if count == len(legs) and len(teams) > 1 else "same_game")
    return scope, market
