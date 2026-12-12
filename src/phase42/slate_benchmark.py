"""Chronological holdout for bounded slate research and an optional recalibration trial."""
import argparse
from collections import defaultdict
import json
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.phase1.features import LEGACY_FINAL_HOUR
from src.phase1.pipeline import regular_history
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
    players, versions = regular_history(view.read("players")), view.read("box_versions")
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
        else:
            value = team_value(leg, fixture["home_pts"], fixture["away_pts"], fixture["home_team_id"], fixture["away_team_id"])
        if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
            return None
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


def chronological_calibration(events, *, strata=None):
    """Fit a selection-specific logit map on earlier dates and score it on later dates."""
    if strata is not None and len(strata) != len(events):
        raise ValueError("Every calibration observation must have its own subgroup labels")
    dates = sorted({row[0] for row in events})
    if len(dates) < 12:
        return {"status": "insufficient_evidence", "days": len(dates)}
    fence = dates[max(6, min(len(dates) - 6, int(len(dates) * .60)))]
    calibration = [row for row in events if row[0] < fence]
    holdout = [row for row in events if row[0] >= fence]
    if min(len(calibration), len(holdout)) < 50 or len({row[1] for row in calibration}) < 2:
        return {"status": "insufficient_evidence", "days": len(dates), "calibration_rows": len(calibration),
                "holdout_rows": len(holdout)}

    def inputs(rows):
        p = np.asarray([row[2] for row in rows]).clip(1e-6, 1 - 1e-6)
        return (np.log(p) - np.log1p(-p)).reshape(-1, 1)

    with threadpool_limits(limits=1):
        fitted = LogisticRegression(C=1., max_iter=150).fit(inputs(calibration), [row[1] for row in calibration])
        predicted = fitted.predict_proba(inputs(holdout))[:, 1]
    holdout_days, outcomes, baseline, lower, upper = map(np.asarray, zip(*holdout, strict=True))
    outcomes, baseline = outcomes.astype(int), baseline.astype(float)
    revised = np.clip(predicted, lower.astype(float), upper.astype(float))
    delta = (revised - outcomes) ** 2 - (baseline - outcomes) ** 2
    interval = paired_day_bootstrap(holdout_days, delta)
    result = {"status": "historical_holdout", "calibration_window": [dates[0], max(row[0] for row in calibration)],
              "calibration_rows": len(calibration), "holdout_window": [fence, dates[-1]], "holdout_rows": len(holdout),
              "holdout_days": len(set(holdout_days)), "raw": probability_metrics(outcomes, baseline),
              "recalibrated": probability_metrics(outcomes, revised), "paired_brier_delta": float(delta.mean()),
              "paired_day_cluster_95pct": interval, "clipped_to_leg_probability_bounds": int((revised != predicted).sum()),
              "live_promotion": False}
    if strata is not None:
        groups = defaultdict(list)
        holdout_strata = [names for row, names in zip(events, strata, strict=True) if row[0] >= fence]
        for index, names in enumerate(holdout_strata):
            for name in names:
                groups[name].append(index)
        details = {}
        for name, indices in groups.items():
            row_count, day_count = len(indices), len(set(holdout_days[indices]))
            detail = {"rows": row_count, "days": day_count, "status": "insufficient_subgroup_evidence"}
            if row_count >= 20 and day_count >= 3:
                detail |= {"status": "historical_holdout", "raw": probability_metrics(outcomes[indices], baseline[indices]),
                           "recalibrated": probability_metrics(outcomes[indices], revised[indices])}
            details[name] = detail
        result["subgroups"] = details
    return result


def _policy_candidates(worker, menu, settings, *, lengths):
    available = worker.generate(menu, lengths=lengths, limit=settings.max_saved_combinations * 3,
                                max_candidates=settings.max_candidates, max_evaluations=settings.max_evaluations)
    supported = [candidate for candidate in available
                 if settings.min_joint_probability <= candidate["probability"] <= settings.max_joint_probability
                 and all(group["dependence"] != "unlinked_player_fallback" for group in candidate["per_game"])]
    return supported[:settings.max_saved_combinations]


def run_slate_benchmark(view, *, start="2026-01-01", end="2026-04-12", slates=30, games_per_slate=3,
                        samples=2048, seed=2026, now=None, phase43=False):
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
    calibration_events, calibration_strata, previous_events = [], [], []
    if phase43:
        from src.phase42.config import IntelligenceSettings

        search = IntelligenceSettings()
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
        if phase43:
            for prior_candidate in _policy_candidates(worker, menu, search, lengths=(2, 3, 4)):
                previous = _label(prior_candidate, labels, actual)
                if previous is not None:
                    previous_events.append((previous, prior_candidate["probability"]))
            saved = _policy_candidates(worker, menu, search, lengths=search.combination_lengths)
        else:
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
            strata = (f"scope:{candidate['scope']}", f"market:{candidate['market_group']}", f"length:{len(candidate['legs'])}")
            if phase43:
                marginals = [leg["probability"] for leg in candidate["legs"]]
                calibration_events.append((*event[:3], max(0., sum(marginals) + 1 - len(marginals)), min(marginals)))
                calibration_strata.append(strata)
            for key in strata:
                groups[key].append(event)
    report = {"status": "historically_evaluated_research", "window": [start, end], "forecast_cutoff": "08:00 Eastern",
            "score_fit_through": team_model.training_through, "score_model_knowledge_cutoff": anchors.isoformat(),
            "games_requested_per_slate": games_per_slate, "samples_per_game": samples, "selected_slates": len(indices),
            "coverage": dict(coverage), "overall": _metrics(events), "groups": {name: _metrics(group) for name, group in groups.items()},
            "limitations": ["Player identity and expected role derive from the last verified prior team and minutes. Historical injuries,"
                            " official pregame lineups and prices are unavailable in this replay.",
                            "The model conditions on player participation. Missing and non-participating outcomes are reported as coverage losses.",
                            "The bounded menu and ranking are assessed end to end for a date-stratified sampled slate.",
                            "Within-game matching approximates score-environment dependence. Roster box totals are not jointly simulated.",
                            "Cross-game conditional factorization is a modeling assumption. Results do not constitute prospective evidence."]}
    if phase43:
        report["selection_policy"] = {"lengths": search.combination_lengths, "max_candidates": search.max_candidates,
                                      "max_evaluations": search.max_evaluations, "max_saved_per_slate": search.max_saved_combinations,
                                      "historically_reconstructed_candidate_menu": True}
        report["previous_policy_selected"] = probability_metrics(*zip(*previous_events, strict=True)) if previous_events else {"n": 0}
        report["limitations"].append("Previous-policy metrics use the same menu, support gates and search budget with two, three and four conditions. The selections can differ.")
        report["selection_recalibration"] = chronological_calibration(calibration_events, strata=calibration_strata)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-04-12")
    parser.add_argument("--slates", type=int, default=30)
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--phase43", action="store_true", help="Compare Phase 4.3 search and test chronological recalibration")
    options = parser.parse_args(argv)
    view = ParquetStore(options.root).view()
    report = run_slate_benchmark(view, start=options.start, end=options.end, slates=options.slates,
                                games_per_slate=options.games, samples=options.samples, phase43=options.phase43)
    encoded = json.dumps(report, indent=2, allow_nan=False).encode() + b"\n"
    destination = "phase43/slate_benchmark.json" if options.phase43 else "phase42/slate_benchmark.json"
    atomic_bytes(options.out or options.root / destination, encoded)
    print(encoded.decode())


if __name__ == "__main__":
    main()
