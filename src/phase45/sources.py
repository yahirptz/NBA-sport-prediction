"""Inventory stored NBA observations, provider availability, provenance and freshness."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, latest, latest_box, timestamp, utc_now
from src.phase42.advanced import TABLES, read_advanced
from src.phase42.court import _known_before
from src.phase42.rotation import LINEUP_STINTS
from src.phase44.rotations import PLAYER_ROTATIONS


PROVIDERS = {
    "billmill_game_events": {
        "provider": "Bill Mill NBA Data", "kind": "observed play-by-play and shot locations",
        "granularity": "game event", "refresh": "season asset published incrementally",
        "license": "Public query and download documented by publisher",
        "url": "https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md",
        "limitations": "Box-validated game records. Optical tracking fields are absent.",
    },
    "billmill_game_rotations": {
        "provider": "Bill Mill NBA Data", "kind": "validated lineup reconstruction",
        "granularity": "player stint", "refresh": "published season asset imported on demand",
        "license": "Public query and download documented by publisher",
        "url": "https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md",
        "limitations": "Historical substitutions and rotation stints require box agreement.",
    },
    "historical_archive": {
        "provider": "HoopsMatic NBA Data Archive", "kind": "archived events, shots and observed historical matchups",
        "granularity": "event, located shot or player-defender game record", "refresh": "historical release assets",
        "license": "Apache-2.0 as published", "url": "https://github.com/jsierrahoopshype/nba-data-archive",
        "limitations": "Historical matchup release ends in 2025–26 and does not identify current assignments.",
    },
    "official_cdn": {
        "provider": "NBA CDN", "kind": "observed published game events",
        "granularity": "game event", "refresh": "periodic game feed",
        "license": "NBA source attribution; publisher restrictions apply",
        "url": "https://www.nba.com/stats/quicklinks", "limitations": "Recorded HTTP 403 responses. No Phase 4.5 retries.",
    },
    "nba_playertrack": {
        "provider": "NBA Stats", "kind": "advertised optical tracking aggregates",
        "granularity": "player-game tracking box or dashboard aggregate depending on endpoint",
        "refresh": "provider dashboard update", "license": "No bulk reuse grant verified",
        "url": "https://www.nba.com/stats/quicklinks",
        "limitations": "Only published endpoint documentation was confirmed. No live player-game tracking rows are eligible.",
    },
    "sportvu_2015": {
        "provider": "SportVU community mirrors", "kind": "archived optical coordinates",
        "granularity": "player and ball tracking frames, 2015–16 partial season",
        "refresh": "static historical mirror", "license": "Data redistribution terms not verified",
        "url": "https://github.com/linouk23/NBA-Player-Movements",
        "limitations": "Historical research archive. Current-season records and comparable recent coverage are unavailable.",
    },
    "ramirobentes": {
        "provider": "Ramiro Bentes NBA Data", "kind": "play-by-play, possessions and reconstructed lineups",
        "granularity": "event, possession, lineup", "refresh": "archive through documented 2025–26 release",
        "license": "Separate data license not verified", "url": "https://github.com/ramirobentes/nba_data",
        "limitations": "Candidate historical event source. Optical tracking categories are absent.",
    },
}
UNAVAILABLE = ("rebound_chances", "offensive_rebound_chances", "defensive_rebound_chances", "contested_rebounds",
               "uncontested_rebounds", "potential_assists", "secondary_assists", "passes", "touches",
               "time_of_possession", "drives", "paint_touches", "post_touches", "catch_and_shoot", "pull_up_shots",
               "open_shots", "wide_open_shots", "contested_shots", "current_defender_assignments",
               "current_matchup_possessions", "shot_contests", "pick_and_roll", "isolation", "transition")


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}


def _group(frame, *, receipt="retrieved_at"):
    if frame.empty:
        return {"rows": 0, "games": 0, "first_game": None, "latest_game": None, "last_retrieval": None}
    dates = frame["game_date"].astype(str) if "game_date" in frame else pd.Series(dtype=str)
    known = pd.to_datetime(frame.get(receipt, pd.Series(dtype=str)), utc=True, format="mixed", errors="coerce")
    receipt_at = known.max()
    return {"rows": len(frame), "games": int(frame.game_id.nunique()),
            "first_game": dates.min() if len(dates) else None, "latest_game": dates.max() if len(dates) else None,
            "last_retrieval": receipt_at.isoformat() if pd.notna(receipt_at) else None}


def _validated_games(view, cutoff):
    games = view.read("games")
    teams = latest_box(view, "teams")
    if games.empty or teams.empty:
        return {}
    matches = teams.loc[teams["team_id"].notna()].groupby("game_id")["team_id"].nunique()
    grades = latest(_known_before(games, cutoff), ["game_id"])
    eligible = grades.loc[grades.status.eq("final") & grades.game_id.isin(matches.index[matches.eq(2)])]
    return {season: set(group.game_id) for season, group in eligible.groupby("season", observed=True)}


def _coverage(frame, eligible, *, receipt="retrieved_at"):
    record = _group(frame, receipt=receipt)
    unique_ids = set(frame.game_id) if "game_id" in frame else set()
    record["seasons"] = {}
    for season, ids in sorted(eligible.items()):
        matched = len(ids & unique_ids)
        if matched or str(season) >= "2025-26":
            record["seasons"][season] = {"verified_final_games": len(ids), "covered_games": matched,
                                         "missing_game_fraction": 1 - matched / len(ids)}
    return record


def inventory(view, *, at, probes=None, opportunities=None):
    """Report actual game-level coverage and the source behind each supported family."""
    cutoff = timestamp(at)
    eligible = _validated_games(view, cutoff)
    providers = {key: meta | {"coverage": {}} for key, meta in PROVIDERS.items()}
    sources = {}
    for kind in TABLES:
        records = read_advanced(view, kind, cutoff)
        sources[kind] = _coverage(records, eligible)
        if not records.empty:
            for source, group in records.groupby("source_kind", observed=True):
                if source in providers:
                    providers[source]["coverage"][kind] = _coverage(group, eligible)
    rotations = view.read(PLAYER_ROTATIONS)
    if not rotations.empty:
        rotations = _known_before(rotations, cutoff)
    sources["player_rotation_stints"] = _coverage(rotations, eligible)
    providers["billmill_game_rotations"]["coverage"] = {"player_rotation_stints": sources["player_rotation_stints"]}
    lineups = view.read(LINEUP_STINTS)
    if not lineups.empty and "evidence_available_at" in lineups:
        received = pd.to_datetime(lineups.evidence_available_at, utc=True, format="mixed", errors="coerce")
        recorded = pd.to_datetime(lineups.derived_at, utc=True, format="mixed", errors="coerce")
        lineups = lineups.loc[received.le(cutoff) & recorded.le(cutoff)]
    sources["reconstructed_lineups"] = _coverage(lineups, eligible, receipt="evidence_available_at")
    if opportunities is not None:
        sources["derived_on_court_opportunities"] = _coverage(opportunities, eligible, receipt="available_at")
    return {"generated_at": cutoff.isoformat(), "providers": providers, "categories": sources,
            "unavailable_tracking": {name: {"rows": 0, "state": "unavailable"} for name in UNAVAILABLE},
            "direct_current_optical_tracking_rows": 0, "probes": probes or {},
            "transport_cost": "No paid subscriptions; recorded transport counts are separate from game coverage."}


def main():
    from src.phase45.store import read_saved

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--opportunities", type=Path, help="Include a locally derived opportunity Parquet")
    parser.add_argument("--probes", type=Path, help="Include recorded external source verification observations")
    args = parser.parse_args()
    view = ParquetStore(args.root).view()
    at = timestamp(utc_now())
    frame = pd.read_parquet(args.opportunities) if args.opportunities else read_saved(view, cutoff=at)[0]
    probes = args.probes or args.root / "phase45" / "production" / "source-probes.json"
    result = inventory(view, at=at, opportunities=frame, probes=_read_json(probes))
    output = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        atomic_bytes(args.output, output.encode())
    else:
        print(output)


if __name__ == "__main__":
    main()
