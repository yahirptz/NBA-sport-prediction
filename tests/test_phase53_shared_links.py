"""Public shared slips parse into review drafts without recording any cash."""

import json

import pytest

from src.phase53.parser import Resolver, parse_text
from src.phase53.shared_links import import_shared_link, shared_link_identity


BASE = "https://polymarket.us/combos/QWERTY1234ASDFGH5678"
NOW = "2026-12-20T16:00:00+00:00"


def combo_page(*, count=12, limit=12):
    data = [
        ("NFL", "KC Chiefs vs. DEN Broncos", "KC Chiefs to win", "KC Chiefs", "To win", "participant", "KC Chiefs"),
        ("NFL", "GB Packers vs. CHI Bears", "CHI Bears +4.5 Full Game Spread", "CHI Bears +4.5", "Full Game Spread", "participant", "CHI Bears"),
        ("NFL", "NE Patriots vs. BUF Bills", "Under 45.5 Full Game Totals", "Under 45.5", "Full Game Totals", "outcome", ""),
        ("NFL", "JAX Jaguars vs. TEN Titans", "TEN Titans to win", "TEN Titans", "To win", "participant", "TEN Titans"),
        ("NFL", "PHI Eagles vs. DAL Cowboys", "Jalen Hurts Over 220.5 Passing Yards", "Over 220.5", "Passing Yards", "player", "Jalen Hurts"),
        ("NFL", "BAL Ravens vs. PIT Steelers", "PIT Steelers -1.5 Full Game Spread", "PIT Steelers -1.5", "Full Game Spread", "participant", "PIT Steelers"),
        ("NFL", "WAS Commanders vs. CIN Bengals", "WAS Commanders to win", "WAS Commanders", "To win", "participant", "WAS Commanders"),
        ("NFL", "NY Jets vs. ARI Cardinals", "NY Jets to win", "NY Jets", "To win", "participant", "NY Jets"),
        ("NBA", "PHO Suns vs. MEM Grizzlies", "Grizzlies to win", "Grizzlies", "To win", "participant", "Grizzlies"),
        ("NBA", "WAS Wizards vs. BKN Nets", "Wizards +9.5 First Half Spread", "Wizards +9.5", "First Half Spread", "participant", "Wizards"),
        ("NBA", "BOS Celtics vs. PHI 76ers", "Jayson Tatum Over 26.5 Points", "Over 26.5", "Points", "player", "Jayson Tatum"),
        ("NBA", "LAL Lakers vs. DEN Nuggets", "Over 232.5 Full Game Totals", "Over 232.5", "Full Game Totals", "outcome", ""),
    ]
    groups = [{"category": league, "title": game, "eventId": str(8000 + i), "startTime": "2026-12-20T06:30:00Z",
               "selections": [{"id": f"select-{i}", "marketSlug": f"market-{i}", "title": title,
                               "description": description, "selectionTitle": short, "media": {"kind": role, "name": name}}]}
              for i, (league, game, title, short, description, role, name) in enumerate(data[:limit])]
    props = {"comboSlug": "crossd-fixture", "legCount": count, "multiplier": "89.75",
             "seed": {"groups": groups}, "stake": "999.99", "sender": {"username": "fixture"}}
    line = "8e:" + json.dumps(["$", "$L9d", None, props]) + "\n"
    middle = len(line) // 2
    scripts = "".join(f'<script>self.__next_f.push({json.dumps([1, piece])})</script>' for piece in (line[:middle], line[middle:]))
    return f'<html><details><summary>Show selections</summary><div>Collapsed preview</div></details>{scripts}</html>'.encode()


def test_twelve_public_mixed_selections_and_original_financial_terms(tmp_path):
    calls = []

    def transport(url, headers):
        calls.append((url, headers.copy()))
        return 200, {"ETag": '"unchanged"'}, combo_page()

    first = import_shared_link(tmp_path, BASE + "?ref=share#details", now=NOW, transport=transport)
    assert first["error"] is None and first["source_url"] == BASE and first["platform"] == "polymarket"
    assert (first["request_count"], first["expected_legs"], first["displayed_multiplier"]) == (1, 12, "89.75")
    assert {"sender", "stake", "odds", "potential_total", "multiplier"}.isdisjoint(first)
    rows = first["selections"]
    assert [row["sport"] for row in rows].count("NFL") == 8 and len(rows) == 12
    assert rows[0]["opponent"] == "Denver Broncos"
    assert rows[8]["opponent"] == "Phoenix Suns"
    assert rows[9]["period"] == "h1"
    assert rows[4]["participant"] == "Jalen Hurts" and rows[4]["line"] == "220.5"
    assert rows[0]["tipoff_at"] == "2026-12-20T06:30:00+00:00"
    assert rows[0]["event_date"] == "2026-12-20" and rows[0]["source_event_id"] == "8000"
    parsed = parse_text(first["text"], Resolver(), now=NOW)
    assert [entry["leg"]["market"] for entry in parsed["entries"]] == [row["market_hint"] for row in rows]
    assert parsed["entries"][1]["leg"]["opponent_name"] == "Green Bay Packers"
    assert "event_id" not in parsed["entries"][1]["leg"]
    assert parsed["stake"] is None and parsed["odds"] is None and parsed["potential_total"] is None
    from_cache = import_shared_link(tmp_path, BASE + "/", now=NOW, transport=transport, zone="America/Los_Angeles")
    assert from_cache["cached"] and from_cache["request_count"] == 0 and len(calls) == 1
    assert from_cache["source_key"] == first["source_key"]
    assert from_cache["selections"][0]["event_date"] == "2026-12-19"

    def revalidate(url, headers):
        assert url == BASE and headers["If-None-Match"] == '"unchanged"'
        return 304, {}, b""

    unchanged = import_shared_link(tmp_path, BASE, now="2026-12-21T17:00:00Z", transport=revalidate)
    assert unchanged["request_count"] == 1 and unchanged["selections"] == rows


def test_partial_coverage_discloses_expected_count(tmp_path):
    draft = import_shared_link(tmp_path, BASE, now=NOW, transport=lambda *_: (200, {}, combo_page(limit=8)))
    assert draft["expected_legs"] == 12 and len(draft["selections"]) == 8
    assert "exposes 8" in draft["warnings"][0]


@pytest.mark.parametrize("address", [BASE.replace("https:", "http:"), BASE.replace(".us", ".us.example"),
                                       BASE.replace(".us", ".us:443"), BASE.replace(".us", ".us@localhost"),
                                       BASE.replace("/combos", "/login"), BASE + "/%2E%2E",
                                       BASE.replace("https:", "https:\n")])
def test_share_url_rules_reject_unsafe_targets(address):
    with pytest.raises(ValueError, match="link"):
        shared_link_identity(address)


def test_redirect_or_private_share_stays_unavailable_and_is_cached(tmp_path):
    seen = []

    def redirected(url, headers):
        seen.append(url)
        return 302, {"Location": "https://example.invalid/account"}, b""

    result = import_shared_link(tmp_path, BASE, now=NOW, transport=redirected)
    assert result["error"] and result["selections"] == []
    assert import_shared_link(tmp_path, BASE, now=NOW, transport=redirected)["cached"]
    assert seen == [BASE]

    dk = "https://sportsbook.draftkings.com/social/post/c90c5d95-9366-4175-9051-06f54bdb10cb"
    private = b'<html><meta property="og:description" content="Private post on DraftKings" /></html>'
    result = import_shared_link(tmp_path, dk + "?slipAdd", now=NOW, transport=lambda *_: (200, {}, private))
    assert result["source_url"] == dk and "private" in result["error"]

    fd = "https://account.sportsbook.fanduel.com/sportsbook/addToBetslip?shareCode=ABC123"
    result = import_shared_link(tmp_path, fd, now=NOW, transport=redirected)
    assert "app slip" in result["error"] and result["request_count"] == 0 and seen == [BASE]


def test_draftkings_embedded_public_selection(tmp_path):
    dk = "https://sportsbook.draftkings.com/social/post/c90c5d95-9366-4175-9051-06f54bdb10cb"
    state = {"betslipData": {"selections": [{"selectionId": "111", "selectionName": "New York Jets",
                                              "marketName": "Moneyline", "eventName": "New York Jets vs. Buffalo Bills",
                                              "sport": "NFL", "eventStartTime": "2026-12-20T18:00:00Z"}]}}
    html = f'<script>window.__INITIAL_STATE__ = {json.dumps(state)};</script>'.encode()
    result = import_shared_link(tmp_path, dk, now=NOW, transport=lambda *_: (200, {}, html))
    assert result["error"] is None and result["selections"][0]["market_hint"] == "moneyline"
    assert result["selections"][0]["opponent"] == "Buffalo Bills"
