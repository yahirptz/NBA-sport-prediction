"""Chronological holdout for the bounded Phase 4.2 slate search."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase1.features import LEGACY_FINAL_HOUR
from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.distribution import EASTERN, OutcomeDistribution, _stamp_series, history_from_view
from src.phase3.training import probability_metrics
from src.phase4.analysis import _donors
from src.phase4.joint import PHASE4_METHOD
from src.phase42.models import TeamScoreModel, _build_context, _observations, team_design, team_history
from src.phase42.slate import SlateAnalysis, SlateLeg, game_scenarios, player_value, team_value


def _as_of(day):
    return (day + pd.Timedelta(hours=8)).tz_localize(EASTERN).tz_convert("UTC")


def _known_roster(players, cutoff):
    played = players.loc[players.played.eq(True) & players.team_id.notna()].copy()
    day = cutoff.tz_convert(EASTERN).tz_localize(None).normalize()
    before = played.game_day.lt(day)
    observable = played.available_at.notna() & played.available_at.le(cutoff)
    return played.loc[before & observable & played.game_day.ge(day - pd.Timedelta(days=28))]


def _historical_player_inputs(view, now):
    players, versions = view.read("players"), view.read("box_versions")
    dates = pd.to_datetime(players.game_date.astype("string").str[:10], format="%Y-%m-%d", errors="coerce")
    seeds = (dates + pd.Timedelta(days=1, hours=LEGACY_FINAL_HOUR)).dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    data = players.copy()
    data["game_day"] = dates
    data["seed_available"] = seeds
    data["team_id"] = data.team_id.fillna(data.team.map(TEAM_IDS))
    release = versions[["game_id", "revision"]].assign(version_clock=_stamp_series(versions.retrieved_at))
    release = release.sort_values("version_clock", kind="stable").drop_duplicates(["game_id", "revision"], keep="first")
    data = data.merge(release, on=["game_id", "revision"], how="inner", validate="many_to_one")
    fields = [name for name in ("observed_at", "completed_at", "published_at", "retrieved_at") if name in data]
    clocks = pd.DataFrame({name: _stamp_series(data[name]) for name in fields})
    invalid = (data[fields].notna() & clocks.isna()).any(axis=1)
    observed = clocks.assign(version_clock=data.version_clock).max(axis=1)
    seeded = data.revision.eq("seed")
    data["available_at"] = observed.where(~seeded, data.seed_available)
    data = data.loc[data.available_at.le(now) & (seeded | (~invalid & data.version_clock.notna()))].copy()
    completed = data.groupby(["game_id", "revision"], as_index=False).available_at.max()
    first = completed.sort_values("available_at", kind="stable").drop_duplicates("game_id", keep="first")
    data = data.drop(columns="available_at").merge(first, on=["game_id", "revision"], how="inner", validate="many_to_one")
    # The stage-known clock is conservative for the archived prior rows and
    # never admits a later correction as an earlier player feature.
    data["observed_at"] = data.available_at
    data["published_at"] = None
    data["completed_at"] = None
    return data


def _roster(clubs, eligible):
    previous = eligible.sort_values(["game_day", "game_id"], kind="stable")
    belongs = previous.drop_duplicates("player_id", keep="last").set_index("player_id").team_id
    players = []
    for club in clubs:
        roster = previous.loc[previous.team_id.eq(club) & previous.player_id.isin(belongs.index[belongs.eq(club)])]
        if roster.empty:
            continue
        recent = roster.groupby("player_id", sort=False).tail(10).groupby("player_id", sort=False).minutes.agg(["size", "mean"])
        ids = recent.loc[recent["size"].ge(5)].nlargest(3, "mean").index
        players.extend((int(pid), int(club)) for pid in ids)
    return players


def _player_record(fixture, rosters, model, cutoff):
    game_id = str(fixture["game_id"])
    home, away = int(fixture["home_team_id"]), int(fixture["away_team_id"])
    players = []
    for pid, club in _roster((home, away), rosters):
        try:
            forecast = model.forecast(pid, cutoff=cutoff, context={"home": club == home, "opponent_id": away if club == home else home})
        except ValueError:
            continue
        players.append({"player_id": pid, "team_id": club, "donors": _donors(forecast)})
    return {"game": {"game_id": game_id, "home_team_id": home, "away_team_id": away, "game_date": fixture["game_date"]},
            "cutoff_at": cutoff.isoformat(), "players": players, "method": PHASE4_METHOD}


def _menu(bank):
    game = bank.game_id
    for team in (bank.home_team_id, bank.away_team_id):
        yield SlateLeg(game, "moneyline", team_id=team)
        yield SlateLeg(game, "spread", threshold=-4.5, team_id=team)
    yield SlateLeg(game, "game_total", threshold=224.5)
    for pid, values in bank.players.items():
        for stat in ("pts", "reb", "ast", "fta", "ftm"):
            if stat not in values:
                continue
            line = np.floor(np.median(values[stat])) + .5
            yield SlateLeg(game, "player_prop", stat, float(line), ">", player_id=pid)


def _label(candidate, games, observed):
    hit = True
    for row in candidate["legs"]:
        leg = SlateLeg.parse(row)
        fixture = games[leg.game_id]
        if leg.market_type == "player_prop":
            box = observed.get((leg.game_id, leg.player_id))
            if box is None or box["played"] is not True:
                return None
            value = player_value(leg.stat, box)
            if value is None:
                return None
        else:
            value = team_value(leg, fixture["home_pts"], fixture["away_pts"], fixture["home_team_id"], fixture["away_team_id"])
        win, _ = leg.masks(value)
        hit &= bool(win)
    return int(hit)


def _metrics(events):
    if not events:
        return {"scored": 0}
    dates, target, candidate, independence, unlinked = zip(*events, strict=True)
    target, candidate, independence, unlinked = tuple(np.array(values) for values in (target, candidate, independence, unlinked))
    difference = (candidate - target)**2 - (unlinked - target)**2
    return {"scored": len(target), "days": len(set(dates)), "joint": probability_metrics(target, candidate),
            "all_legs_independent": probability_metrics(target, independence),
            "same_player_and_team_only_dependence": probability_metrics(target, unlinked),
            "joint_minus_unlinked_brier": float(difference.mean()),
            "paired_day_cluster_95pct": paired_day_bootstrap(dates, difference)}


def run_slate_benchmark(view, *, start="2026-01-01", end="2026-04-12", slates=30, games_per_slate=3,
                        samples=2048, seed=2026, now=None):
    """Fit before the window and evaluate only forecasts built at each historical day cutoff."""
    if type(slates) is not int or slates < 1 or type(games_per_slate) is not int or not 2 <= games_per_slate <= 15:
        raise ValueError("Choose positive dated slates and two to fifteen games per slate")
    if type(samples) is not int or not 100 <= samples <= 100_000:
        raise ValueError("The benchmark requires 100 to 100,000 draws per game")
    now = timestamp(utc_now() if now is None else now)
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    team_rows = team_history(view, now)
    if team_rows.empty:
        return {"status": "unavailable", "reason": "no verified team boxes"}
    dates = team_rows.loc[team_rows.game_date.between(begin, finish)].groupby("game_date").game_id.size()
    dates = dates.loc[dates >= 2].index
    if not len(dates):
        return {"status": "unavailable", "reason": "no dates with two verified completed games"}
    anchors = _as_of(begin)
    team_model = TeamScoreModel.fit(team_rows, cutoff=anchors, design=team_design(team_rows))
    # Later query context may include records from the holdout. The prediction path
    # still filters their verified observation clocks and dates at each query cutoff.
    team_model.context = _build_context(_observations(team_rows))
    history = history_from_view(view, now)
    if history.empty:
        return {"status": "unavailable", "reason": "no verified player boxes"}
    prior = _historical_player_inputs(view, now)
    player_model = OutcomeDistribution.fit(prior, cutoff=now)
    active = prior[["game_id", "game_day", "player_id", "team_id", "played", "minutes", "available_at"]]
    held_ids = team_rows.loc[team_rows.game_date.between(begin, finish), "game_id"]
    label_fields = ["game_id", "player_id", "played", "pts", "reb", "ast", "fta", "ftm"]
    actual = {(str(row["game_id"]), int(row["player_id"])): row for row in
              history.loc[history.game_id.isin(held_ids), label_fields].to_dict("records")}
    events, groups = [], defaultdict(list)
    coverage = defaultdict(int)
    indices = np.linspace(0, len(dates)-1, min(slates, len(dates)), dtype=int)
    rng = np.random.default_rng(seed)
    for index in indices:
        day = dates[index]
        cutoff = _as_of(day)
        rosters = _known_roster(active, cutoff)
        games = team_rows.loc[team_rows.game_date.eq(day)].sample(n=min(games_per_slate, int((team_rows.game_date == day).sum())),
                                                                random_state=int(rng.integers(2**31)))
        verified = team_rows.loc[team_rows.available_at.le(cutoff) & team_rows.game_date.lt(day)]
        totals = dict(zip(verified.game_id.astype(str), verified.home_pts + verified.away_pts, strict=True))
        banks, unlinked, labels = [], [], {}
        for fixture in games.to_dict("records"):
            record = _player_record(fixture, rosters, player_model, cutoff)
            try:
                forecast = team_model.predict(record["game"], cutoff=cutoff)
            except ValueError:
                continue
            banks.append(game_scenarios(record, forecast, samples=samples, seed=seed, history=totals))
            unlinked.append(game_scenarios(record, forecast, samples=samples, seed=seed))
            labels[record["game"]["game_id"]] = fixture
        if len(banks) < 2:
            continue
        coverage["slates"] += 1
        coverage["games"] += len(banks)
        coverage["player_banks"] += sum(len(bank.players) for bank in banks)
        coverage["player_banks_with_matched_environments"] += sum(len(bank.coupled_players) for bank in banks)
        worker, baseline = SlateAnalysis(banks), SlateAnalysis(unlinked)
        menu = [leg for bank in banks for leg in _menu(bank)]
        saved = worker.generate(menu, limit=36, max_candidates=30, max_evaluations=360)
        coverage["generated"] += len(saved)
        for candidate in saved:
            outcome = _label(candidate, labels, actual)
            if outcome is None:
                coverage["unresolved_or_not_played"] += 1
                continue
            compared = baseline.evaluate(candidate["legs"])
            event = day.date().isoformat(), outcome, candidate["probability"], candidate["independence"], compared["probability"]
            events.append(event)
            for key, value in (("scope", candidate["scope"]), ("market", candidate["market_group"]), ("length", len(candidate["legs"]))):
                groups[f"{key}:{value}"].append(event)
    return {"status": "historically_evaluated_research", "window": [start, end], "forecast_cutoff": "08:00 Eastern",
            "score_fit_through": team_model.training_through, "score_model_knowledge_cutoff": anchors.isoformat(),
            "games_requested_per_slate": games_per_slate, "samples_per_game": samples, "selected_slates": len(indices),
            "coverage": dict(coverage), "overall": _metrics(events), "groups": {name: _metrics(group) for name, group in groups.items()},
            "limitations": ["Player identity and expected role derive from the last verified prior team and minutes. Historical injuries,"
                            " official pregame lineups and prices are unavailable in this replay.",
                            "The model conditions on player participation. Missing and non-participating outcomes are reported as coverage losses.",
                            "The bounded menu and ranking are assessed end to end for a date-stratified sampled slate.",
                            "Within-game matching approximates score-environment dependence. Roster box totals are not jointly simulated.",
                            "Cross-game conditional factorization is a modeling assumption. Results do not constitute prospective evidence."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-04-12")
    parser.add_argument("--slates", type=int, default=30)
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args(argv)
    view = ParquetStore(options.root).view()
    report = run_slate_benchmark(view, start=options.start, end=options.end, slates=options.slates,
                                games_per_slate=options.games, samples=options.samples)
    encoded = json.dumps(report, indent=2, allow_nan=False).encode() + b"\n"
    atomic_bytes(options.out or options.root / "phase42/slate_benchmark.json", encoded)
    print(encoded.decode())


if __name__ == "__main__":
    main()
