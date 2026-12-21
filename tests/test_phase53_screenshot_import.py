"""Local OCR batch review handles overlapping and partial ticket screenshots."""
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageFont
import pytest

from src.phase53.parser import Resolver, parse_text
from src.phase53.screenshot_import import recognize_slip, review_screenshot


NOW = datetime(2026, 12, 19, 18, tzinfo=ZoneInfo("America/Chicago"))


def _parse(draft):
    return review_screenshot(draft, parse_text(draft["text"], Resolver(), now=NOW))


def _ocr(pages, calls=None):
    def read(content):
        if calls is not None:
            calls.append(content)
        return {"text": pages[content], "engine": "OCR fixture"}
    return read


def test_overlapping_screenshots_merge_selections_and_report_origin_terms():
    pages = {
        b"first": """FanDuel Sportsbook
        4-Leg Parlay
        Slip ID: FDL-567891
        Wager
        $12.00
        Original Odds: +550
        Displayed multiplier: 8.75x
        NBA
        12/19/2026
        Boston Celtics
        Moneyline
        Los Angeles Lakers
        +3.5
        Point Spread
        """,
        b"second": """FanDuel
        Slip ID: FDL-567891
        NBA
        2026-12-19
        Boston Celtics ML (+140)
        NFL
        Kansas City Chiefs ML on 2026-12-19
        To Win $66
        """,
    }
    calls = []
    batch = recognize_slip([b"first", b"second", b"first"], ocr=_ocr(pages, calls))
    parsed = _parse(batch)
    assert calls == [b"first", b"second"]
    assert batch["expected_legs"] == 4
    assert batch["displayed_odds"] == "8.75x"
    assert parsed["platform"] == "fanduel" and parsed["stake"] == "12.00"
    assert parsed["odds"] == "+550" and parsed["multiplier"] is None
    assert parsed["potential_profit"] == "66"
    assert parsed["extracted_legs"] == 3 and parsed["sport"] == "MIXED" and parsed["kind"] == "parlay"
    assert parsed["requires_review"]
    assert [entry["leg"]["market"] for entry in parsed["entries"]] == ["moneyline", "spread", "moneyline"]
    assert parsed["entries"][1]["leg"]["threshold"] == "3.5"
    assert any("states 4 selections" in warning and "3 recognized" in warning for warning in parsed["warnings"])
    assert all(entry["leg"]["event_date"] == "2026-12-19" for entry in parsed["entries"])
    assert batch["image_fingerprints"] == sorted(sha256(key).hexdigest() for key in pages)
    recrop = recognize_slip([b"second"], ocr=_ocr(pages))
    assert recrop["fingerprint"] == batch["fingerprint"]


def test_bundle_identity_ignores_order_and_preserves_legacy_single_hash():
    pages = {
        b"left": "NFL Chiefs moneyline",
        b"right": "NBA Boston Celtics ML",
    }
    first = recognize_slip([b"left", b"right"], ocr=_ocr(pages))
    reverse = recognize_slip([b"right", b"left"], ocr=_ocr(pages))
    single = recognize_slip([b"right"], ocr=_ocr(pages))
    assert first["fingerprint"] == reverse["fingerprint"]
    assert single["fingerprint"] == sha256(b"right").hexdigest()
    assert set(single["image_fingerprints"]).issubset(first["image_fingerprints"])


def test_receipt_conflicts_do_not_default_financial_values_or_join_two_ids_silently():
    pages = {
        b"left": "DraftKings\nBet ID: DK-791234\n2 Picks\nWager $10\nOriginal Odds +130\nBoston Celtics ML",
        b"right": "DraftKings\nBet ID: DK-797777\n3 Picks\nWager $25\nOriginal Odds +200\nBoston Celtics ML",
    }
    draft = recognize_slip(pages, ocr=_ocr(pages))
    parsed = _parse(draft)
    assert parsed["stake"] is None and parsed["odds"] is None
    assert draft["expected_legs"] is None and draft["requires_review"]
    for warning in ("Different ticket IDs", "different selection counts", "Multiple stakes", "Multiple prices"):
        assert any(warning in text for text in parsed["warnings"])


def test_prediction_position_fields_only_include_visible_share_terms():
    pages = {
        b"left": """Polymarket US
        Market: Will the Illinois team win?
        Order ID: PM-15283
        Yes 25 shares at 64¢
        Current price: 72¢
        """,
        b"right": """Polymarket
        Will the Illinois team win?
        Total cost: $16.45
        """,
    }
    draft = recognize_slip(pages, ocr=_ocr(pages))
    assert draft["position_fields"] == {"platform": "polymarket", "title": "Will the Illinois team win?",
                                         "side": "yes", "entry_price": "64¢", "quantity": "25", "total_cost": "16.45"}
    assert draft["displayed_odds"] == "72¢"
    assert "Yes 25 shares at 64¢" in draft["evidence_text"]


def test_batch_rejects_excessive_size_and_reports_ocr_failures():
    with pytest.raises(ValueError, match="one to eight"):
        recognize_slip([b"one"] * 9)
    with pytest.raises(ValueError, match="12 MB"):
        recognize_slip([b"x" * (13 * 1024 * 1024)])
    failed = recognize_slip([b"a"], ocr=lambda _: {"text": "", "warning": "Local OCR failure", "engine": "Fake"})
    assert failed["text"] == "" and failed["warnings"] == ["Local OCR failure"] and failed["requires_review"]


def test_truncated_recognition_demands_review():
    clipped = recognize_slip([b"input"], ocr=lambda _: {"text": "Boston Celtics ML", "truncated": True})
    assert clipped["requires_review"]
    assert any("review limit" in warning for warning in clipped["warnings"])


@pytest.mark.parametrize("label", ["12 Markets", "12 Legs", "12 Picks", "12 Selections", "Markets: 12"])
def test_polymarket_count_headers_require_review_when_incomplete(label):
    pages = {b"receipt": f"Polymarket US\n{label}\nNBA Boston Celtics ML on 2026-12-19"}
    draft = recognize_slip(pages, ocr=_ocr(pages))
    preview = _parse(draft)
    assert draft["expected_legs"] == 12
    assert preview["extracted_legs"] == 1 and preview["requires_review"]
    assert any("12 selections" in warning for warning in preview["warnings"])


def test_native_ocr_reads_two_overlapping_rendered_screenshots():
    font = ImageFont.load_default(size=29)

    def make_image(lines):
        image = Image.new("RGB", (560, 270), "#121829")
        draw = ImageDraw.Draw(image)
        for index, line in enumerate(lines):
            draw.text((18, 12 + index * 42), line, font=font, fill="white")
        stream = BytesIO()
        image.save(stream, format="PNG")
        return stream.getvalue()

    first = make_image(["FanDuel", "3-Leg Parlay", "Boston Celtics ML", "Kansas City Chiefs ML", "Stake $10"])
    second = make_image(["FanDuel", "Kansas City Chiefs ML", "Buffalo Bills ML", "Original odds +440"])
    batch = recognize_slip([first, second])
    if not batch["text"]:
        pytest.skip("No local OCR executable is available.")
    parsed = _parse(batch)
    assert parsed["extracted_legs"] == 3
    assert parsed["stake"] == "10" and parsed["odds"] == "+440"
    assert not any("states 3 selections" in warning for warning in parsed["warnings"])
