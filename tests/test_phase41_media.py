"""Exercise local media rendering and durable refresh markers without network access."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import BytesIO

from PIL import Image
import requests

from src.court import media
from src.court.data import DashboardSettings
from src.phase1.validation import TEAM_IDS


NOW = datetime(2026, 12, 4, 15, tzinfo=timezone.utc)
PLAYER = "player-1630178"
TEAM = "team-PHI"
FILE = {"url": "https://upload.wikimedia.org/wikipedia/commons/test.jpg", "source": "https://commons.wikimedia.org/",
        "license": "CC BY 4.0", "name": "Fixture asset", "author": "Fixture"}


class Response:
    headers = {"Content-Type": "image/png"}

    def __init__(self, status, content):
        self.status_code, self.content = status, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError("Fixture availability error")

    def iter_content(self, _):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *details):
        return False


class Session:
    def __init__(self, status=200):
        output = BytesIO()
        Image.new("RGB", (60, 80), color=(120, 30, 195)).save(output, format="PNG")
        self.response = Response(status, output.getvalue())
        self.calls = []

    def get(self, address, **options):
        assert options["stream"] and not options["allow_redirects"]
        self.calls.append(address)
        return self.response


def test_refresh_persists_an_optimized_webp_and_view_embeds_local_data(tmp_path, monkeypatch):
    settings = replace(DashboardSettings(), media_cache=str(tmp_path), headshot_size=32)
    session = Session()
    monkeypatch.setattr(media, "manifest", lambda: {PLAYER: FILE})
    assert media.refresh_media(settings, session=session, now=NOW) == {PLAYER: "cached"}
    with Image.open(tmp_path / f"{PLAYER}.webp") as image:
        assert image.format == "WEBP" and image.size == (32, 32)
    assert media.refresh_media(settings, session=session, now=NOW + timedelta(days=1)) == {PLAYER: "cache_hit"}
    markup = media.media_html(settings, "player", PLAYER.split("-")[1], 'Player "name"')
    assert "data:image/webp;base64," in markup and 'loading="lazy"' in markup and 'Player &quot;name&quot;' in markup
    assert "wikimedia.org" not in markup and len(session.calls) == 1


def test_unavailable_and_broken_assets_use_a_local_placeholder(tmp_path, monkeypatch):
    settings = replace(DashboardSettings(), media_cache=str(tmp_path), media_failure_hours=2)
    session = Session(status=404)
    monkeypatch.setattr(media, "manifest", lambda: {TEAM: FILE})
    monkeypatch.setattr(media, "ASSETS", tmp_path / "no-bundled-assets")
    assert media.refresh_media(settings, session=session, now=NOW) == {TEAM: "unavailable"}
    assert media.refresh_media(settings, session=session, now=NOW + timedelta(hours=1)) == {TEAM: "negative_cache_hit"}
    (tmp_path / f"{TEAM}.webp").write_bytes(b"invalid image bytes")
    markup = media.media_html(settings, "team", "PHI", "Philadelphia", "PHI")
    assert 'role="img"' in markup and 'aria-label="Philadelphia unavailable"' in markup and ">PHI<" in markup
    assert "data:image" not in markup and len(session.calls) == 1
    assert media.refresh_media(settings, session=session, now=NOW + timedelta(hours=3)) == {TEAM: "unavailable"}
    assert len(session.calls) == 2


def test_bundled_team_wordmarks_have_local_images_and_attribution():
    catalog = media.manifest()
    assert {key for key in catalog if key.startswith("team-")} == {f"team-{code}" for code in TEAM_IDS}
    for key, source in catalog.items():
        assert source["license"] and source["author"] and source["source"].startswith("https://commons.wikimedia.org/")
        with Image.open(media.ASSETS / f"{key}.webp") as image:
            assert image.format == "WEBP" and max(image.size) <= 256
