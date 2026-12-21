"""Local screenshot batches for the existing ticket review and parser."""
from datetime import datetime
from hashlib import sha256
import re

from src.phase53.imports import MAX_UPLOAD, recognize
from src.phase53.parser import PARTS, _has_condition
from src.phase53.sports_identity import normalized, sport_tag
from src.phase53.store import PLATFORMS, decimal_value


MAX_IMAGES = 8
MAX_BATCH = 32 * 1024 * 1024
LEG_COUNT = re.compile(
    r"\b(\d{1,2})\s*(?:[-–]\s*)?(?:markets?|legs?|selections?|picks?)\b|"
    r"\b(?:markets|legs|selections|picks|parlay|combo)\s*[:(]\s*(\d{1,2})\b", re.I
)
TICKET_ID = re.compile(r"\b(?:bet slip|slip|ticket|bet|order)\s*(?:id\b\s*[:#]?|#)\s*([A-Z0-9][A-Z0-9-]{4,59})\b", re.I)
CURRENT_PRICE = re.compile(r"^\s*(?:current|live|displayed)\s+(?:odds|price|multiplier)\s*:?\s*(.*)$", re.I)
RECEIPT_LINE = re.compile(r"^(?:original )?(?:placed (?:odds|multiplier)|parlay odds|combined odds|stake|wager(?:ed)?|"
                          r"amount wagered|entry fee|odds|(?:payout )?multiplier|bet amount|total wager|payout|"
                          r"potential (?:total )?(?:payout|profit|return)|total (?:return|payout)|to win|"
                          r"actual (?:return|payout)|settled payout|amount returned|paid)\b", re.I)
MONEY = re.compile(r"^(?:\$\s*[\d,.]+|[+-]?\d+(?:\.\d+)?[x×]?)$", re.I)
CONTINUATION = re.compile(
    r"^(?:(?:to (?:score|record|get)|total(?:ing)?)\s+)?(?:(?:more than|less than|over|under|at least|at most|"
    r"higher|lower|money ?line|to win|match winner|(?:point )?spread|(?:team |game )?total|"
    r"anytime (?:touchdown|td)|draw|double.double|triple.double)\b|"
    r"[+-]?\d+(?:\.\d+)?\+)", re.I
)
SMALL_MARKET = re.compile(r"^(?:player\s+)?(points?|rebounds?|assists?|made threes|three pointers|steals?|blocks?|"
                          r"passing yards|rushing yards|receiving yards|goals?|aces|games|sets)$", re.I)
PRICE_SUFFIX = re.compile(r"\s*(?:@\s*[+-]?\d+(?:\.\d+)?|\(\s*[+-]\d{3,}\s*\)|\s+[+-]\d{3,})\s*$")
ISO_DAY = re.compile(r"(?:\d{4}-\d{2}-\d{2}|today|tomorrow|yesterday)", re.I)
US_DAY = re.compile(r"[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}")
MONTH_DAY = re.compile(r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}")
PLATFORM_NAMES = {normalized(name): key for key, (name, _) in PLATFORMS.items() if key not in {"other", "other-market"}}
PLATFORM_NAMES.update({"fan duel": "fanduel", "draft kings": "draftkings", "bet mgm": "betmgm", "bet 365": "bet365",
                       "prize picks": "prizepicks"})
NOISE = {"bet slip", "betslip", "my bets", "my picks", "selections", "legs", "picks", "share", "copy link", "hide",
         "total", "won", "lost", "pending", "settled", "cash out", "cashed out", "sportsbook", "parlay", "combo"}


def _lines(text):
    for row in text.translate(str.maketrans({"−": "-", "≥": ">=", "≤": "<", "’": "'"})).splitlines():
        line = re.sub(r"^(?:[•●✓✕✔\-*]\s*|\d{1,2}[.)]\s+)", "", row.strip())
        if line:
            yield " ".join(line.split())


def _unique(values):
    clean = [value for value in values if value]
    return clean[0] if clean and len(set(clean)) == 1 else None


def _position_values(patterns, lines, *, key=str.casefold):
    values = {}
    for pattern in patterns:
        for line in lines:
            if match := re.search(pattern, line, re.I):
                value = match[1].strip()
                values.setdefault(key(value), value)
    return next(iter(values.values())) if len(values) == 1 else None


def _page_date(line):
    if ISO_DAY.fullmatch(line):
        return line
    if US_DAY.fullmatch(line):
        formats = ("%m/%d/%Y",)
    elif MONTH_DAY.fullmatch(line):
        formats = ("%b %d %Y", "%B %d %Y")
    else:
        return None
    for form in formats:
        try:
            return datetime.strptime(line.replace(",", ""), form).date().isoformat()
        except ValueError:
            pass
    return None


def _platform(line):
    for pattern in (LEG_COUNT, TICKET_ID):
        line = pattern.sub(" ", line)
    name = normalized(line)
    for suffix in (" sports betting", " parlay", " combo", " bet slip", " sportsbook", " markets", " us"):
        name = name.removesuffix(suffix)
    return PLATFORM_NAMES.get(name)


def _position(lines, platform):
    if not platform or PLATFORMS[platform][1] != "prediction_market":
        return None
    price_patterns = (
        r"^(?:average (?:entry )?price|entry price|price per (?:share|contract)|avg\.? price)"
        r"\s*:?\s*(\$?\d+(?:\.\d+)?\s*¢?)$",
        r"^(?:(?:Yes|No)\s+)?[\d,]+(?:\.\d+)?\s+(?:shares?|contracts?)"
        r"\s*(?:at|@)\s*(\$?\d+(?:\.\d+)?\s*¢?)$",
    )
    quantity_patterns = (r"^(?:shares?|contracts?|quantity)\s*:?\s*(\d+(?:,\d{3})*(?:\.\d+)?)$",
                         r"^(?:(?:Yes|No)\s+)?(\d+(?:,\d{3})*(?:\.\d+)?)\s+(?:shares?|contracts?)\b")
    title_patterns = (r"^(?:market(?: question)?|question)\s*:\s*(.+)$", r"^(?!market\b|question\b)(.+\?)$")
    fields = {
        "side": _position_values((r"^(?:(?:position|outcome|side|buy|bought)\s*[: ]\s*)?(Yes|No)(?:\s+\d|$)",), lines),
        "entry_price": _position_values(price_patterns, lines,
                                        key=lambda amount: decimal_value(amount.lstrip("$").rstrip("¢").strip())
                                        / (100 if amount.endswith("¢") else 1)),
        "quantity": _position_values(quantity_patterns, lines, key=lambda value: value.replace(",", "")),
        "total_cost": _position_values((r"^(?:total cost|amount paid|cost)\s*:?\s*\$?(\d+(?:,\d{3})*(?:\.\d+)?)$",), lines,
                                       key=lambda value: value.replace(",", "")),
        "title": _position_values(title_patterns, lines, key=normalized),
    }
    if not fields["title"] or not (fields["side"] and (fields["entry_price"] or fields["quantity"])):
        return None
    record = {"platform": platform, **{key: value for key, value in fields.items() if value}}
    record["side"] = record["side"].lower()
    for field in ("quantity", "total_cost"):
        if field in record:
            record[field] = record[field].replace(",", "")
    return record


def _page_lines(lines):
    """Join only clear wrapped selections and retain explicit page-local date and sport context."""
    clean, notes, subject, sport, day = [], [], "", None, None
    for index, line in enumerate(lines):
        if platform := _platform(line):
            notes.append(PLATFORMS[platform][0])
            subject = ""
            continue
        untagged, stated_sport, _, issue = sport_tag(line)
        if stated_sport and not normalized(untagged) and not issue:
            sport = line
            subject = ""
            continue
        if stated_day := _page_date(line):
            day = stated_day
            subject = ""
            continue
        if TICKET_ID.search(line) or CURRENT_PRICE.match(line) or LEG_COUNT.search(line):
            subject = ""
            continue
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        if RECEIPT_LINE.match(line) and (normalized(line) != "to win" or MONEY.fullmatch(next_line)):
            if re.fullmatch(r"[A-Za-z ]+[: ]*", line) and MONEY.fullmatch(next_line):
                line = f"{line.rstrip(':')} {next_line}"
            line = re.sub(r"^(?:original\s+)?(?:(?:placed|combined|parlay)\s+)?odds\b", "Odds", line, flags=re.I)
            line = re.sub(r"^(?:original\s+)?(?:placed\s+)?multiplier\b", "Multiplier", line, flags=re.I)
            line = re.sub(r"^(?:amount wagered|bet amount|total wager)\b", "Stake", line, flags=re.I)
            line = re.sub(r"^original\s+", "", line, flags=re.I)
            notes.append(line)
            subject = ""
            continue
        paired_spread = bool(subject and re.fullmatch(r"[+-]\d+(?:\.\d+)?", line)
                             and normalized(next_line) in {"spread", "point spread", "run line", "puck line"})
        if normalized(line) in NOISE or (MONEY.fullmatch(line) and not paired_spread):
            subject = ""
            continue
        choice = line
        if subject and (CONTINUATION.match(line) or paired_spread):
            fragment = re.sub(r"^(?:to (?:score|record|get))\s+", "", line, flags=re.I)
            choice = f"{subject} {fragment}" + (" Spread" if paired_spread else "")
        if _has_condition(choice):
            price_free = PRICE_SUFFIX.sub("", choice).strip()
            # A signed number on a named spread can be the selection itself.
            if _has_condition(price_free):
                choice = price_free
            if market := SMALL_MARKET.fullmatch(next_line):
                choice += f" {market[1]}"
            if sport and not stated_sport:
                choice = f"{sport}: {choice}"
            if day and not ISO_DAY.search(choice):
                choice = f"{choice} on {day}"
            clean.append(choice)
            subject = ""
        else:
            subject = (line if re.fullmatch(r"[\w .&'()-]{2,90}", line) and not SMALL_MARKET.fullmatch(line)
                       and not any(char.isdigit() for char in line) else "")
    return notes, clean


def recognize_slip(images, *, ocr=None):
    """Read a bounded batch locally and return an editable draft with overlap evidence."""
    images = list(images)
    if not 1 <= len(images) <= MAX_IMAGES or sum(len(image) for image in images) > MAX_BATCH:
        raise ValueError("Choose one to eight screenshots, up to 32 MB total.")
    if any(not 0 < len(image) <= MAX_UPLOAD for image in images):
        raise ValueError("Choose screenshots up to 12 MB each.")
    unique_images = {sha256(image).hexdigest(): image for image in images}
    read = ocr or recognize
    receipts = [read(image) for image in unique_images.values()]
    pages = [list(_lines(receipt.get("text", ""))) for receipt in receipts]
    lines = [line for page in pages for line in page]
    platform = _unique(_platform(line) for line in lines)
    ticket_id = _unique(match[1].casefold() for line in lines if (match := TICKET_ID.search(line)))
    too_many_ids = len({match[1].casefold() for line in lines if (match := TICKET_ID.search(line))}) > 1
    keys = sorted(unique_images)
    fingerprint = (sha256(f"screenshot:{platform}:{ticket_id}".encode()).hexdigest() if platform and ticket_id else
                   keys[0] if len(keys) == 1 else sha256(f"screenshots:{':'.join(keys)}".encode()).hexdigest())
    counts = {int(match[1] or match[2]) for line in lines for match in LEG_COUNT.finditer(line)}
    warnings = [receipt.get("warning") for receipt in receipts if not receipt.get("text") and receipt.get("warning")]
    if too_many_ids:
        warnings.append("Different ticket IDs appeared across screenshots. Confirm they belong to one slip.")
    if len(counts) > 1:
        warnings.append("The screenshots show different selection counts. Confirm the complete slip.")
    elif counts and max(counts) > 30:
        warnings.append("The stated selection count exceeds the tracker’s 30-selection limit.")
    parsed_pages = [_page_lines(page) for page in pages]
    notes = dict.fromkeys(item for note, _ in parsed_pages for item in note)
    choices = {}
    for _, selections in parsed_pages:
        for line in selections:
            choices.setdefault(line.casefold(), line)
    position = _position(lines, platform)
    content = "\n".join([*notes, *choices.values()])
    too_long = len(content) > 12000 or len(PARTS.split(content)) > 45 or any(row.get("truncated") for row in receipts)
    if too_long:
        warnings.append("Some screenshot text exceeds the review limit. Confirm every selection before saving.")
    if not choices and not position and any(receipt.get("text") for receipt in receipts):
        warnings.append("No ticket selections were recognized. Enter them from the screenshots before saving.")
    shown = _unique(match[1].strip() for line in lines if (match := CURRENT_PRICE.match(line)))
    return {"text": content[:12000], "evidence_text": "\n".join(lines)[:12000],
            "fingerprint": fingerprint, "image_fingerprints": keys, "platform": platform,
            "warnings": list(dict.fromkeys(warnings)), "expected_legs": next(iter(counts)) if len(counts) == 1 else None,
            "requires_review": bool(too_many_ids or len(counts) > 1 or (counts and max(counts) > 30) or too_long
                                    or any(not row.get("text") for row in receipts)),
            "engine": ", ".join(dict.fromkeys(receipt.get("engine", "") for receipt in receipts if receipt.get("engine"))),
            "position_fields": position, "displayed_odds": shown}


def _selection_key(leg):
    subject = (leg.get("player_id") or normalized(leg.get("player_name") or "") or leg.get("team_id")
               or normalized(leg.get("team") or "") or normalized(leg.get("label") or ""))
    if leg["market"] == "custom":
        subject = normalized(leg.get("label") or "") or subject
    game = leg.get("game_id") or leg.get("event_id")
    return (leg.get("sport"), game or leg.get("event_date"), subject, normalized(leg.get("opponent_name") or "") if not game else "",
            leg["market"], leg["period"], leg["operator"], decimal_value(leg["threshold"]))


def review_screenshot(draft, parsed):
    """Remove overlaps only after the existing parser identifies equivalent selections."""
    entries = {}
    for entry in parsed["entries"]:
        key = _selection_key(entry["leg"])
        prior = entries.get(key)
        if prior is None or len(entry.get("issues", ())) < len(prior.get("issues", ())):
            entries[key] = entry
    warnings = list(dict.fromkeys([*draft.get("warnings", ()), *parsed.get("warnings", ())]))
    stated = draft.get("expected_legs")
    mismatch = stated is not None and stated != len(entries)
    if mismatch:
        warnings.append(f"The slip states {stated} selections. Review the {len(entries)} recognized selections before saving.")
    sports = list(dict.fromkeys(entry["leg"]["sport"] for entry in entries.values()))
    kind = parsed["kind"]
    if kind != "pickem":
        kind = "parlay" if len(entries) > 1 else "single"
    return parsed | {"entries": list(entries.values()), "warnings": warnings, "extracted_legs": len(entries),
                     "requires_review": bool(draft.get("requires_review") or mismatch),
                     "sports": sports, "sport": ("MIXED" if len(sports) > 1 else sports[0]) if sports else parsed["sport"],
                     "kind": kind}
