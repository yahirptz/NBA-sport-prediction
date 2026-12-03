from datetime import date, datetime, timezone
from io import BytesIO
from types import SimpleNamespace

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest
from requests import ConnectionError

from src.phase1.injuries import INDEX_URL, InjurySource, parse_report, report_link


CDN = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"
NOON = CDN + "2026-12-03_12_00PM.pdf"
AFTERNOON = CDN + "2026-12-03_04_30PM.pdf"
FUTURE = CDN + "2026-12-03_06_00PM.pdf"
NOW = datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc)
GAMES = [dict(game_id="0022600320", game_date="2026-12-03", tipoff_at="2026-12-04T00:30:00Z",
              home_team_id=1610612748, home_team="MIA", away_team_id=1610612764, away_team="WSH")]
WIZARDS = 1610612764
HEAT = 1610612748


def make_pdf(timestamp, pages):
    """Build a small PDF with the clipping geometry used in official report tables."""
    writer = PdfWriter()
    positions = (24, 121, 201, 265, 426, 587, 667)

    def words(x, y, value):
        escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        return f"q BT /F1 10 Tf {x} {y} Td ({escaped}) Tj ET Q"

    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    for index, lines in enumerate(pages):
        page = writer.add_blank_page(width=842, height=595)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font})})
        operations = [words(x, 533, value) for x, value in zip((290, 355, 438, 540, 602),
                      ("Injury", "Report:", "12/03/26", timestamp, "PM"))]
        if not index:
            operations.append("662 475 160 20 re n")
            operations.extend(words(x - 1, 480, value) for x, value in zip(positions,
                              ("Game", "Game", "Matchup", "Team", "Player", "Current", "Reason")))
        for row_number, cells in enumerate(lines):
            y = 455 - 25 * row_number
            operations.append(f"662 {y - 8} 160 24 re n")
            operations.extend(words(x, y, value) for x, value in zip(positions, cells) if value)
        stream = DecodedStreamObject()
        stream.set_data("\n".join(operations).encode("cp1252"))
        page[NameObject("/Contents")] = stream
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def roster(player_name, player_id, team=WIZARDS, observed="2026-12-03T15:00:00Z"):
    return dict(team_id=team, player_id=player_id, player_name=player_name, retrieved_at=observed)


class FakeHttp:
    def __init__(self, urls, responses):
        self.index = "".join(f'<a href="{url}">Report</a>' for url in urls)
        self.responses = responses
        self.calls = []

    def get(self, url, headers=None):
        self.calls.append(url)
        if url == INDEX_URL:
            return SimpleNamespace(text=self.index)
        result = self.responses[url]
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(content=result)


@pytest.fixture
def afternoon_pdf():
    return make_pdf("04:30", [[
        ("12/03/2026", "07:30 (ET)", "WAS@MIA", "Washington Wizards", "Jokic, Nikola", "Out", "Foot"),
        ("", "", "", "", "Udeh, Jr., Ernest", "Questionable", "Illness"),
    ], [
        ("", "", "", "", "", "", "Management"),
        ("", "", "", "Miami Heat", "", "", "NOT YET SUBMITTED"),
    ]])


def test_pdf_preserves_order_and_continued_reason(afternoon_pdf):
    entries = parse_report(afternoon_pdf, report_link(AFTERNOON))
    assert len(entries) == 3
    assert entries[0].game_date == date(2026, 12, 3)
    assert entries[1].description == "Illness Management"
    assert entries[1].team_name == "Washington Wizards"
    assert entries[2].submission_status == "not_yet_submitted"


def test_matches_eastern_game_date_and_unique_team_names(afternoon_pdf):
    http = FakeHttp([AFTERNOON], {AFTERNOON: afternoon_pdf})
    source = InjurySource(http, now=lambda: NOW)
    snapshots = [roster("Nikola Jokić", 10), roster("Ernest Udeh Jr.", 11),
                 roster("Nikola Jokic", 999, team=HEAT)]
    rows = source.reports(GAMES, snapshots)
    assert not source.failures
    assert source.successful_reports == ["2026-12-03T21:30:00+00:00"]
    assert len({row["row_id"] for row in rows}) == 4
    assert all(row["game_id"] == GAMES[0]["game_id"] and row["event_time"] == "2026-12-04T00:30:00+00:00"
               for row in rows)
    assert all(row["retrieved_at"] == NOW.isoformat() for row in rows)
    players = {row["player_id"]: row for row in rows if row["player_name"]}
    assert players[10]["availability"] == "confirmed_unavailable"
    assert players[11]["player_name"] == "Ernest Udeh Jr."
    assert players[11]["availability"] == "uncertain"
    assert next(row for row in rows if row["team_id"] == HEAT)["availability"] == "missing"


def test_ambiguous_or_future_roster_names_remain_unresolved(afternoon_pdf):
    source = InjurySource(FakeHttp([AFTERNOON], {AFTERNOON: afternoon_pdf}), now=lambda: NOW)
    snapshots = [roster("Nikola Jokic", 10), roster("Nikola Jokić", 12),
                 roster("Ernest Udeh Jr.", 11, observed="2026-12-03T21:45:00Z")]
    history = [dict(player_id=11, player_name="Ernest Udeh Jr.", team_id=WIZARDS, game_date="2026-12-03")]
    rows = source.reports(GAMES, snapshots, player_history=history)
    assert all(row["player_id"] is None for row in rows)


def test_trade_uses_latest_earlier_appearance(afternoon_pdf):
    source = InjurySource(FakeHttp([AFTERNOON], {AFTERNOON: afternoon_pdf}), now=lambda: NOW)
    history = [dict(player_id=10, player_name="Nikola Jokić", team_id=HEAT, game_date="2026-11-30"),
               dict(player_id=10, player_name="Nikola Jokić", team_id=WIZARDS, game_date="2026-12-02")]
    rows = source.reports(GAMES, [], player_history=history)
    assert next(row for row in rows if row["player_name"] == "Nikola Jokic")["player_id"] == 10


def test_poll_dedupes_known_reports_and_excludes_future_publications(afternoon_pdf):
    http = FakeHttp([NOON, AFTERNOON, FUTURE, AFTERNOON], {AFTERNOON: afternoon_pdf})
    source = InjurySource(http, now=lambda: NOW)
    assert source.reports(GAMES, [])
    assert http.calls == [INDEX_URL, AFTERNOON]
    report_id = source.successful_reports[0]
    assert source.reports(GAMES, [], known_report_ids=[report_id]) == []
    assert http.calls == [INDEX_URL, AFTERNOON, INDEX_URL]


def test_failed_pdf_does_not_discard_successful_report(afternoon_pdf):
    http = FakeHttp([NOON, AFTERNOON], {NOON: ConnectionError("network unavailable"), AFTERNOON: afternoon_pdf})
    source = InjurySource(http, now=lambda: NOW)
    assert source.reports(GAMES, [], lookback_hours=6)
    assert source.failures == [f"{NOON}: network unavailable"]
    assert source.successful_reports == [report_link(AFTERNOON).report_id]
    assert [download[0] for download in source.downloads] == [AFTERNOON]


def test_official_timestamp_is_verified_and_other_hosts_are_rejected(afternoon_pdf):
    with pytest.raises(ValueError, match="timestamp disagrees"):
        parse_report(afternoon_pdf, report_link(NOON))
    assert report_link(AFTERNOON.replace("ak-static.cms.nba.com", "other.example")) is None
    assert report_link(CDN + "2026-11-01_01_15AM.pdf").report_id == "2026-11-01T06:15:00+00:00"
    assert report_link(CDN + "2026-03-08_02_15AM.pdf") is None


def test_explicit_archived_link_retries_after_schedule_becomes_available(afternoon_pdf):
    http = FakeHttp([], {AFTERNOON: afternoon_pdf})
    source = InjurySource(http, now=lambda: datetime(2026, 12, 4, 17, 0, tzinfo=timezone.utc))
    assert source.reports([], [], report_urls=[AFTERNOON]) == []
    assert not source.successful_reports
    assert source.unmatched_entries == 3
    assert source.reports(GAMES, [], report_urls=[AFTERNOON])
    assert not source.unmatched_entries
    assert http.calls == [AFTERNOON, AFTERNOON]
