"""Ingest timestamped, public NBA injury reports without inferring availability from silence."""
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
import json
import re
import unicodedata
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from pypdf import PdfReader
from pypdf.errors import PyPdfError


EASTERN = ZoneInfo("America/New_York")
INDEX_URL = "https://www.nba.com/players/injury-report"
REPORT_PATH = re.compile(r"/referee/injury/Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf")
REPORT_HOSTS = {"ak-static.cms.nba.com", "official.nba.com", "www.nba.com"}
HEADLINE = re.compile(r"Injury Report:\s*(\d{2}/\d{2}/\d{2,4})\s*(\d{1,2}:\d{2})\s*(AM|PM)", re.I)
GAME_DATE = re.compile(r"\d{2}/\d{2}/\d{4}")
MATCHUP = re.compile(r"[A-Z]{2,3}@[A-Z]{2,3}")
TEAM_CODES = dict(zip((
    "Atlanta Hawks", "Boston Celtics", "Cleveland Cavaliers", "New Orleans Pelicans", "Chicago Bulls",
    "Dallas Mavericks", "Denver Nuggets", "Golden State Warriors", "Houston Rockets", "LA Clippers",
    "Los Angeles Lakers", "Miami Heat", "Milwaukee Bucks", "Minnesota Timberwolves", "Brooklyn Nets",
    "New York Knicks", "Orlando Magic", "Indiana Pacers", "Philadelphia 76ers", "Phoenix Suns",
    "Portland Trail Blazers", "Sacramento Kings", "San Antonio Spurs", "Oklahoma City Thunder",
    "Toronto Raptors", "Utah Jazz", "Memphis Grizzlies", "Washington Wizards", "Detroit Pistons",
    "Charlotte Hornets",
), "ATL BOS CLE NOP CHI DAL DEN GSW HOU LAC LAL MIA MIL MIN BKN NYK ORL IND PHI PHX POR SAC SAS OKC TOR UTA MEM WAS DET CHA".split()))
CODE_ALIASES = {"SAN": "SAS", "BRK": "BKN", "PHO": "PHX", "WSH": "WAS", "GS": "GSW",
                "NO": "NOP", "NY": "NYK", "UTAH": "UTA"}
KNOWN_STATUSES = {"available": "confirmed_available", "out": "confirmed_unavailable",
                  "probable": "uncertain", "questionable": "uncertain", "doubtful": "uncertain",
                  "unknown": "missing"}
HEADERS = {"User-Agent": "Mozilla/5.0"}


@dataclass(frozen=True)
class ReportLink:
    published_at: datetime
    url: str

    @property
    def report_id(self) -> str:
        return self.published_at.isoformat()


@dataclass(frozen=True)
class ReportEntry:
    game_date: date
    game_time: str
    matchup: str
    team_name: str
    player_name: str
    raw_status: str
    description: str
    submission_status: str


def eastern_timestamp(value: datetime) -> datetime:
    """Choose the later instant when a timestamp on the fall DST fold is ambiguous."""
    result = value.replace(tzinfo=EASTERN, fold=1).astimezone(timezone.utc)
    if result.astimezone(EASTERN).replace(tzinfo=None) != value:
        raise ValueError(f"Invalid Eastern report timestamp {value.isoformat()}")
    return result


def report_link(url: str) -> ReportLink | None:
    parsed = urlsplit(urljoin(INDEX_URL, url))
    match = REPORT_PATH.fullmatch(parsed.path)
    if (parsed.scheme != "https" or parsed.netloc not in REPORT_HOSTS or not match
            or parsed.query):
        return None
    day, hour, minute, period = match.groups()
    try:
        timestamp = eastern_timestamp(datetime.strptime(f"{day} {hour}:{minute} {period}", "%Y-%m-%d %I:%M %p"))
    except ValueError:
        return None
    return ReportLink(timestamp, parsed._replace(fragment="").geturl())


class ReportIndex(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: dict[str, ReportLink] = {}

    def handle_starttag(self, tag, attrs):
        if tag == "a" and (href := dict(attrs).get("href")) and (link := report_link(href)):
            self.links[link.report_id] = link


def _words_and_cells(page):
    words, positions, rectangles = [], [], set()

    def position(matrix, text_matrix):
        x, y = text_matrix[4:6]
        return (matrix[0] * x + matrix[2] * y + matrix[4], matrix[1] * x + matrix[3] * y + matrix[5])

    def visit(text, matrix, text_matrix, _font, _size):
        if text.strip():
            words.append((*position(matrix, text_matrix), text.strip()))

    def operation(operator, args, matrix, text_matrix):
        if operator == b"Tj":
            positions.append(position(matrix, text_matrix))
        if operator == b"re" and matrix[1] == matrix[2] == 0:
            x, y, width, height = map(float, args)
            left = matrix[0] * x + matrix[4]
            first_y = matrix[3] * y + matrix[5]
            last_y = matrix[3] * (y + height) + matrix[5]
            rectangles.add((left, left + matrix[0] * width, min(first_y, last_y), max(first_y, last_y)))

    page.extract_text(visitor_text=visit, visitor_operand_before=operation)
    # With one decoded fragment per drawing operator, prefer the original text positions.
    # The text visitor can report the reset matrix when a text block is closed.
    if len(positions) == len(words):
        words = [(*location, word[2]) for location, word in zip(positions, words)]
    return words, rectangles


def _cell_text(words) -> str:
    text = " ".join(value for _, _, value in sorted(words, key=lambda word: (-round(word[1], 1), word[0])))
    return re.sub(r"\b(Two|Non|Pre|Post)-\s+(?=\w)", r"\1-", " ".join(text.split()))


def _page_rows(words, rectangles, columns, reason_left, header_y):
    # The PDF draws a clip rectangle for each cell. Its reason-column cells locate row bounds,
    # including descriptions that wrap above and below the baseline shared by name and status.
    row_bounds = sorted({(bottom, top) for left, _, bottom, top in rectangles
                         if abs(left - reason_left) < 0.1 and bottom >= 65 and top < header_y},
                        key=lambda bounds: -bounds[1])
    for bottom, top in row_bounds:
        cells = [_cell_text((x, y, text) for x, y, text in words
                            if bottom <= y < top and left <= x < right)
                 for left, right in zip(columns, (*columns[1:], float("inf")))]
        if any(cells):
            yield cells


def parse_report(payload: bytes, link: ReportLink) -> list[ReportEntry]:
    """Read the NBA's tabular PDF in visual order, carrying the game and team across pages."""
    entries = []
    game_date, game_time, matchup, team_name = None, "", "", ""
    columns, reason_left = (), None
    for page in PdfReader(BytesIO(payload)).pages:
        words, rectangles = _words_and_cells(page)
        heading_rows = [word for word in words if word[2] == "Report:"]
        if not heading_rows:
            raise ValueError("PDF is missing its Injury Report timestamp")
        heading_y = heading_rows[0][1]
        heading = HEADLINE.search(_cell_text(word for word in words if abs(word[1] - heading_y) < 0.1))
        if not heading:
            raise ValueError("PDF has an unreadable Injury Report timestamp")
        report_date, report_time, period = heading.groups()
        year_format = "%y" if len(report_date) == 8 else "%Y"
        published = eastern_timestamp(datetime.strptime(f"{report_date} {report_time} {period}",
                                                        f"%m/%d/{year_format} %I:%M %p"))
        if published != link.published_at:
            raise ValueError("PDF publication timestamp disagrees with its official link")
        header_words = [word for word in words if word[2] == "Matchup"]
        header_y = heading_y
        if header_words:
            header_y = header_words[0][1]
            headings = sorted((x, value) for x, y, value in words if abs(y - header_y) < 0.1)
            expected = ("Game", "Game", "Matchup", "Team", "Player", "Current", "Reason")
            starts = [(x, value) for x, value in headings if value in expected]
            if tuple(value for _, value in starts) != expected:
                raise ValueError("NBA Injury Report column layout has changed")
            columns = tuple(x - 1 for x, _ in starts)
            anchor = starts[-1][0]
            reason_left = next((left for left, right, bottom, top in rectangles
                                if left <= anchor <= right and bottom <= header_y <= top
                                and anchor - 8 < left <= anchor), None)
        if reason_left is None:
            raise ValueError("NBA Injury Report is missing its table boundaries")
        page_rows = _page_rows(words, rectangles, columns, reason_left, header_y)
        for index, (raw_date, raw_time, raw_game, team, player, status, description) in enumerate(page_rows):
            if (index == 0 and entries and entries[-1].player_name and description
                    and not any((raw_date, raw_time, raw_game, team, player, status))):
                # A description can continue in the first cell on the following page.
                previous = entries[-1]
                combined = f"{previous.description} {description}".strip()
                entries[-1] = replace(previous, description=combined)
                continue
            if raw_date:
                if not GAME_DATE.fullmatch(raw_date):
                    raise ValueError(f"Unexpected NBA injury game date {raw_date!r}")
                game_date = datetime.strptime(raw_date, "%m/%d/%Y").date()
                matchup, team_name = "", ""
            if raw_game:
                if not MATCHUP.fullmatch(raw_game):
                    raise ValueError(f"Unexpected NBA injury matchup {raw_game!r}")
                matchup, team_name, game_time = raw_game, "", raw_time
            if team:
                team_name = team
            if not (player or description):
                continue
            if not (game_date and matchup and team_name) or bool(player) != bool(status):
                raise ValueError("NBA injury report row has incomplete context or player status")
            summary = description.upper().strip(" .")
            if player:
                submission_status = "submitted"
            elif summary == "NOT YET SUBMITTED":
                submission_status = "not_yet_submitted"
            elif summary in {"NO INJURIES TO REPORT", "NO PLAYERS TO REPORT", "NONE TO REPORT", "NONE"}:
                submission_status = "no_players_to_report"
            else:
                submission_status = "unknown"
            entries.append(ReportEntry(game_date, game_time, matchup, team_name, player, status,
                                       description, submission_status))
    if not entries:
        raise ValueError("NBA Injury Report contained no readable entries")
    return entries


def name_key(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value.casefold())
    return "".join(character for character in folded if character.isalnum())


def full_name(value: str) -> str:
    if "," not in value:
        return value
    surname, given = value.rsplit(",", 1)
    return f"{given.strip()} {surname.replace(',', '').strip()}"


def code_key(value: str) -> str:
    code = value.upper()
    return CODE_ALIASES.get(code, code)


TEAM_NAME_CODES = {name_key(name): code for name, code in TEAM_CODES.items()}
TEAM_NAME_CODES[name_key("Los Angeles Clippers")] = "LAC"


def _game_index(games):
    indexed = defaultdict(list)
    for game in games:
        tipoff = pd.Timestamp(game.get("tipoff_at"))
        if pd.isna(tipoff) or tipoff.tzinfo is None:
            continue
        matchup = f"{code_key(game['away_team'])}@{code_key(game['home_team'])}"
        indexed[(tipoff.tz_convert(EASTERN).date(), matchup)].append((game, tipoff))
    return indexed


def _game_match(entry, games):
    matchup = "@".join(code_key(code) for code in entry.matchup.split("@"))
    options = games[(entry.game_date, matchup)]
    if len(options) > 1:
        options = [(game, tipoff) for game, tipoff in options
                   if tipoff.tz_convert(EASTERN).strftime("%I:%M") in entry.game_time]
    return options[0] if len(options) == 1 else (None, None)


def _name_index(rosters, player_history, published_at):
    roster_time = {}
    names = defaultdict(set)
    dated_rosters = []
    for row in rosters:
        timestamps = [pd.Timestamp(row.get(field)) for field in ("published_at", "retrieved_at")]
        observed = max((timestamp for timestamp in timestamps if pd.notna(timestamp) and timestamp.tzinfo),
                       default=None)
        if observed is None or observed > published_at:
            continue
        team_id = int(row["team_id"])
        player_id = int(row["player_id"])
        if team_id in roster_time:
            roster_time[team_id] = max(roster_time[team_id], observed)
        else:
            roster_time[team_id] = observed
        dated_rosters.append((team_id, player_id, row["player_name"], observed))
    for team_id, player_id, player_name, observed in dated_rosters:
        if observed == roster_time[team_id]:
            names[team_id, name_key(player_name)].add(player_id)

    eastern_day = published_at.astimezone(EASTERN).date()
    oldest = eastern_day - timedelta(days=45)
    latest = {}
    for row in player_history:
        day = pd.Timestamp(row["game_date"]).date()
        if oldest <= day < eastern_day:
            player_id = int(row["player_id"])
            if player_id not in latest or day > latest[player_id][0]:
                latest[player_id] = (day, int(row["team_id"]), row["player_name"])
    for player_id, (_, team_id, player_name) in latest.items():
        names[team_id, name_key(player_name)].add(player_id)
    return names


def _injury_rows(entries, games, names, link, retrieved_at):
    rows, unmatched = {}, 0
    for entry in entries:
        game, tipoff = _game_match(entry, games)
        if game is None:
            unmatched += 1
            continue
        team_code = TEAM_NAME_CODES.get(name_key(entry.team_name))
        sides = {code_key(game[f"{side}_team"]): game[f"{side}_team_id"] for side in ("home", "away")}
        if team_code not in sides:
            unmatched += 1
            continue
        team_id = int(sides[team_code])
        player_name = full_name(entry.player_name) or None
        candidates = names[team_id, name_key(player_name)] if player_name else set()
        player_id = next(iter(candidates)) if len(candidates) == 1 else None
        status = entry.raw_status.lower()
        availability = KNOWN_STATUSES.get(status, "uncertain") if status else "missing"
        row = dict(game_id=str(game["game_id"]), team_id=team_id, report_id=link.report_id,
                   published_at=link.report_id, retrieved_at=retrieved_at, last_updated_at=link.report_id,
                   event_time=tipoff.tz_convert("UTC").isoformat(), source=link.url, game_date=entry.game_date.isoformat(),
                   player_id=None, player_name=None, raw_player_name=None, status="Unknown", raw_status=None,
                   description=None, availability="missing", expected_availability="missing",
                   submission_status=entry.submission_status)
        marker_key = (row["game_id"], team_id, "")
        if marker_key in rows and rows[marker_key]["submission_status"] != entry.submission_status:
            raise ValueError("Official report contains conflicting team submission states")
        if not player_name:
            row["description"] = entry.description or None
        rows[marker_key] = row
        if player_name:
            key = (row["game_id"], team_id, entry.player_name)
            individual = dict(row, player_id=player_id, player_name=player_name, raw_player_name=entry.player_name,
                              status=status.title() if status in KNOWN_STATUSES else entry.raw_status,
                              raw_status=entry.raw_status, description=entry.description or None,
                              availability=availability, expected_availability=availability)
            if key in rows and rows[key] != individual:
                raise ValueError("Official report contains conflicting player entries")
            rows[key] = individual
    for key, row in rows.items():
        identity = json.dumps((link.report_id, *key), ensure_ascii=False).encode("utf-8")
        row["row_id"] = sha256(identity).hexdigest()
    return list(rows.values()), unmatched


class InjurySource:
    """Discover published PDFs without guessing URLs and retain report versions.

    The HTTP client owns timeouts, retries, and rate limiting. Callers persist the
    successful report IDs and original downloads along with normalized rows.
    """

    def __init__(self, http, now=None):
        self.http = http
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.failures: list[str] = []
        self.successful_reports: list[str] = []
        self.downloads: list[tuple[str, str, bytes]] = []
        self.unmatched_entries = 0

    def reports(self, games, rosters, *, player_history=(), known_report_ids=(),
                lookback_hours=2, max_reports=4, report_urls=None):
        """Poll recent publications, or import explicitly supplied official historical URLs."""
        self.failures = []
        self.successful_reports = []
        self.downloads = []
        self.unmatched_entries = 0
        now = self.now()
        if max_reports < 1 or lookback_hours < 0 or now.tzinfo is None:
            raise ValueError("Invalid NBA injury report collection settings")
        if report_urls is None:
            response = self.http.get(INDEX_URL, headers=HEADERS)
            index = ReportIndex()
            index.feed(response.text)
            links = list(index.links.values())
            if not links:
                raise ValueError("NBA injury index did not list official PDF reports")
            links = [link for link in links if link.published_at >= now - timedelta(hours=lookback_hours)]
        else:
            links = [report_link(url) for url in report_urls]
            if any(link is None for link in links):
                raise ValueError("Injury report URLs must link to official NBA injury PDFs")
        known = set(known_report_ids)
        pending = {link.report_id: link for link in links if link.published_at <= now and link.report_id not in known}
        selected = sorted(pending.values(), key=lambda link: link.published_at, reverse=True)[:max_reports]
        indexed_games = _game_index(games)
        rows = []
        roster_rows, historical_rows = list(rosters), list(player_history)
        for link in selected:
            try:
                pdf = self.http.get(link.url, headers=HEADERS)
                payload = pdf.content
                retrieved_at = getattr(pdf, "collected_at", None) or self.now().astimezone(timezone.utc).isoformat()
                self.downloads.append((link.url, retrieved_at, payload))
                entries = parse_report(payload, link)
                names = _name_index(roster_rows, historical_rows, link.published_at)
                matched, unmatched = _injury_rows(entries, indexed_games, names, link, retrieved_at)
                rows.extend(matched)
                self.unmatched_entries += unmatched
                if matched:
                    self.successful_reports.append(link.report_id)
                else:
                    self.failures.append(f"{link.url}: no report entries matched the stored NBA schedule")
            except (requests.RequestException, PyPdfError, OSError, ValueError, KeyError, TypeError) as error:
                self.failures.append(f"{link.url}: {error}")
        return rows
