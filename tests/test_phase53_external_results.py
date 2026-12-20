"""External result grading never substitutes an aggregate score for a missing leg."""
from datetime import timedelta

from src.phase1.storage import timestamp
from src.phase53.sports_results import collect_external_results, external_results_due


OPEN_DATE = "2026-12-19"
NOW = timestamp("2026-12-20T04:00:00Z")
START = "2026-12-19T22:00:00Z"
FINAL = {"type": {"state": "post", "completed": True, "name": "STATUS_FINAL"}}
LIVE = {"type": {"state": "in", "completed": False, "name": "STATUS_IN_PROGRESS"}}


def football(height=27, visit=17, *, match_id="401", status=FINAL):
    teams = [
        {"team": {"id": "12", "displayName": "Kansas City Chiefs", "shortDisplayName": "Chiefs",
                  "logo": "https://a.espncdn.com/i/teamlogos/nfl/500/kc.png"}, "score": str(height), "homeAway": "home"},
        {"team": {"id": "13", "displayName": "Denver Broncos", "shortDisplayName": "Broncos",
                  "logo": "https://other.example/i/teamlogos/nfl/500/den.png"}, "score": str(visit), "homeAway": "away"},
    ]
    return {"id": match_id, "date": START, "status": status, "competitions": [
        {"id": match_id, "date": START, "status": status, "competitors": teams}]}


def leg(sport="NFL", market="moneyline", **kwargs):
    return {"sport": sport, "market": market, "event_date": OPEN_DATE,
            "team": "Chiefs", "operator": ">", "threshold": "0", **kwargs}


def test_reuses_one_scoreboard_across_legs_and_restart(tmp_path):
    requests = []

    def transport(url, params):
        requests.append((url, params))
        return {"events": [football()]}

    inputs = [leg(), leg("NFL", "spread", threshold="-7"), leg("NFL", "game_total", threshold="43.5")]
    graded, count = collect_external_results(tmp_path, inputs, NOW, transport=transport)
    assert [row["status"] for row in graded] == ["won", "won", "won"]
    assert count == len(requests) == 1
    assert graded[0]["actual_value"] == "10"
    assert graded[0]["media_url"] == "https://a.espncdn.com/i/teamlogos/nfl/500/kc.png"
    assert graded[0]["source_event_id"] == "401"
    assert graded[0]["observed_at"] == NOW.isoformat()
    assert not external_results_due(tmp_path, inputs, NOW + timedelta(minutes=5))

    def forbidden(url, params):
        raise AssertionError("Reading a saved result should never call the provider")

    reopened, count = collect_external_results(tmp_path, inputs, NOW + timedelta(minutes=5), transport=forbidden)
    assert reopened == graded
    assert count == 0
    no_refresh, count = collect_external_results(tmp_path, inputs, NOW + timedelta(days=30), transport=forbidden, refresh=False)
    assert no_refresh == graded and count == 0


def test_verified_time_stays_stable_when_another_game_changes(tmp_path):
    inputs = [leg(opponent_name="Broncos")]
    first, _ = collect_external_results(tmp_path, inputs, NOW, transport=lambda *_args: {"events": [football()]})

    def another_game(*_args):
        unrelated_game = football(match_id="402", status=LIVE)
        unrelated_game["competitions"][0]["competitors"][0]["team"]["shortDisplayName"] = "Raiders"
        return {"events": [football(), unrelated_game]}

    repeated, count = collect_external_results(tmp_path, inputs, NOW + timedelta(hours=5), transport=another_game)
    assert count == 1 and repeated == first

    unobserved, count = collect_external_results(tmp_path, inputs, NOW - timedelta(minutes=1), refresh=False)
    assert count == 0 and unobserved[0]["status"] == "open"


def test_old_verified_games_reuse_cache_while_missing_props_remain_due(tmp_path):
    known = leg(event_id="401")
    missing = leg("NFL", "passing_yards", event_id="402", player_name="Unavailable Athlete")
    inputs = [known, missing]

    def transport(_url, params):
        return {"header": football(match_id=params["event"])}

    first, count = collect_external_results(tmp_path, inputs, NOW, transport=transport)
    assert count == 2 and [row["status"] for row in first] == ["won", "pending_verification"]
    later = NOW + timedelta(days=30)
    assert not external_results_due(tmp_path, [known], later)
    assert external_results_due(tmp_path, [missing], later)

    def only_missing(url, params):
        assert params["event"] == "402"
        return transport(url, params)

    repeated, count = collect_external_results(tmp_path, inputs, later, transport=only_missing)
    assert count == 1 and repeated == first


def test_request_budget_services_unchecked_events_before_already_polled_events(tmp_path):
    inputs = [leg(event_id=value) for value in ["401", "402", "403"]]
    requested = []

    def transport(_url, params):
        requested.append(params["event"])
        return {"header": football(match_id=params["event"], status=LIVE)}

    for hour in range(4):
        _, count = collect_external_results(tmp_path, inputs, NOW + timedelta(hours=hour),
                                             transport=transport, max_requests=1)
        assert count == 1
    assert requested == ["401", "402", "403", "401"]


def test_missing_schedule_unreadable_feed_and_ambiguous_event_remain_open(tmp_path):
    unknown_date = leg(event_date=None)
    assert not external_results_due(tmp_path, [unknown_date], NOW)
    pending, count = collect_external_results(tmp_path, [unknown_date], NOW)
    assert pending == [{"status": "open", "reason": "event_date_or_identity_needed"}] and count == 0

    def unavailable(url, params):
        raise ValueError("Service unavailable")

    output, count = collect_external_results(tmp_path, [leg()], NOW, transport=unavailable)
    assert output == [{"status": "open", "reason": "verified_feed_unavailable"}] and count == 1
    assert not external_results_due(tmp_path, [leg()], NOW + timedelta(minutes=2))

    ambiguous = lambda *_args: {"events": [football(), football(match_id="402")]}
    output, count = collect_external_results(tmp_path, [leg()], NOW + timedelta(hours=1), transport=ambiguous)
    assert output == [{"status": "pending_verification", "reason": "event_match_is_ambiguous"}] and count == 1


def test_verified_player_stats_ignore_aggregate_and_dont_fetch_live_box(tmp_path):
    requests = []
    prop = leg("NFL", "passing_yards", player_name="Patrick Mahomes", threshold="200.5")

    def transport(url, params):
        requests.append(url)
        if url.endswith("/scoreboard"):
            return {"events": [football(status=LIVE if len(requests) == 1 else FINAL)]}
        return {"header": football(), "boxscore": {"players": [
            {"team": {"id": "12"}, "statistics": [{"keys": ["passingYards", "rushingYards"], "athletes": [
                {"athlete": {"id": "20", "displayName": "Patrick Mahomes", "headshot": {
                    "href": "https://a.espncdn.com/i/headshots/nfl/players/full/3139477.png"}},
                 "stats": ["235", "23"]},
            ]}]},
        ]}}

    observed, count = collect_external_results(tmp_path, [prop], NOW, transport=transport)
    assert observed[0]["status"] == "open" and count == 1
    graded, count = collect_external_results(tmp_path, [prop, prop | {"player_name": "Missing player"}],
                                             NOW + timedelta(minutes=35), transport=transport)
    assert count == 2
    assert [row["status"] for row in graded] == ["won", "pending_verification"]
    assert graded[0]["actual_value"] == "235"
    assert graded[0]["media_kind"] == "athlete"
    assert graded[1]["reason"] == "verified_statistic_unavailable"


def test_college_football_and_soccer_regulation_result(tmp_path):
    calls = []
    houston = football(1, 1, status={"type":{"name": "STATUS_FULL_TIME", "state": "post", "completed": True}})
    teams = houston["competitions"][0]["competitors"]
    teams[0]["team"] |= {"displayName": "Houston Dynamo FC", "shortDisplayName": "Dynamo"}
    teams[1]["team"] |= {"displayName": "Seattle Sounders FC", "shortDisplayName": "Seattle"}

    def transport(url, params):
        calls.append((url, params))
        return {"events": [houston if "soccer" in url else football()]}

    inputs = [leg("NCAAF"), leg("SOCCER", team="Dynamo", opponent_name="Seattle", league="usa.1"),
              leg("SOCCER", team="Dynamo", league="usa.1", tie_rule="loss"),
              leg("SOCCER", "game_total", team="Dynamo", league="usa.1", threshold="1.5"),
              leg("SOCCER", "draw", team="Dynamo", opponent_name="Seattle", league="usa.1",
                  period="regulation", operator="=", threshold="0")]
    output, count = collect_external_results(tmp_path, inputs, NOW, transport=transport)
    assert count == 2
    assert calls[0][1]["groups"] == 80
    assert [row["status"] for row in output] == ["won", "pending_verification", "lost", "won", "won"]
    assert output[1]["reason"] == "platform_tie_rule_unconfirmed"
    assert output[4]["actual_value"] == "0"


def test_soccer_with_penalties_cannot_be_graded_as_regulation(tmp_path):
    status = {"type": {"state": "post", "completed": True, "name": "STATUS_FINAL", "detail": "FT (PKs)"}}
    output, count = collect_external_results(tmp_path, [leg("SOCCER", league="eng.1")], NOW,
                                             transport=lambda *_args: {"events": [football(status=status)]})
    assert output[0]["reason"] == "regulation_result_required" and count == 1


def test_verified_team_aliases_match_the_canonical_name_on_the_slip(tmp_path):
    match = football(1, 0, status={"type": {"name": "STATUS_FULL_TIME", "state": "post", "completed": True}})
    home, away = match["competitions"][0]["competitors"]
    home["team"].update(displayName="Inter Milan", shortDisplayName="Inter")
    away["team"].update(displayName="AC Milan", shortDisplayName="Milan")
    inputs = [leg("SOCCER", team="Internazionale", opponent_name="AC Milan", league="ita.1")]
    grades, count = collect_external_results(tmp_path, inputs, NOW, transport=lambda *_args: {"events": [match]})
    assert count == 1 and grades[0]["status"] == "won"


def test_tennis_uses_exact_match_and_not_tournament_final(tmp_path):
    competitors = [
        {"id": "1", "type": "athlete", "winner": True, "athlete": {"displayName": "Carlos Alcaraz"},
         "linescores": [{"value": 7}, {"value": 6}]},
        {"id": "2", "type": "athlete", "winner": False, "athlete": {"displayName": "Alex de Minaur"},
         "linescores": [{"value": 6}, {"value": 2}]},
    ]
    matches = [{"id": "25", "date": START, "status": LIVE, "competitors": competitors}]
    event = {"status": FINAL, "date": START, "groupings": [{"grouping": {"slug": "mens-singles"}, "competitions": matches}]}
    alone = leg("TENNIS", team=None, player_name="Carlos Alcaraz", opponent_name="Alex de Minaur", league="atp")
    inputs = [alone, alone | {"market": "aces", "threshold": "4.5"},
              alone | {"market": "total_games", "threshold": "20.5"},
              alone | {"market": "total_sets", "operator": "<", "threshold": "2.5"}]
    still_pending, count = collect_external_results(tmp_path, inputs, NOW, transport=lambda *_args: {"events": [event]})
    assert count == 1 and still_pending[0]["status"] == "open"

    matches[0]["status"] = FINAL
    output, count = collect_external_results(tmp_path, inputs, NOW + timedelta(minutes=35),
                                             transport=lambda *_args: {"events": [event]})
    assert [row["status"] for row in output] == ["won", "pending_verification", "won", "won"] and count == 1
    assert output[0]["source_event_id"] == "25"
    assert output[1]["reason"] == "verified_statistic_unavailable"
    assert [row["actual_value"] for row in output[2:]] == ["21", "2"]

    for athlete, score in zip(competitors, [1, 0], strict=True):
        athlete["linescores"].append({"value": score})  # Unspecified match tiebreak rules need a manual review.
    ambiguous, count = collect_external_results(tmp_path, inputs, NOW + timedelta(hours=5),
                                                transport=lambda *_args: {"events": [event]})
    assert {row["status"] for row in ambiguous} == {"pending_verification"} and count == 1
