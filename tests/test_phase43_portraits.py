"""Fail closed on mismatched media and preserve provider retry limits."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

from PIL import Image
import requests

from src.court import media
from src.court.data import DashboardSettings


NOW = datetime(2026, 12, 11, 23, tzinfo=timezone.utc)


def test_download_429_halts_remaining_host_requests_and_persists_cooldown(tmp_path, monkeypatch):
    settings = replace(DashboardSettings.load(), media_cache=tmp_path)
    entries = {f"player-{i}": {"url": f"https://upload.wikimedia.org/{i}.webp"} for i in (1, 2)}
    sent = []

    def limited(source, *_):
        sent.append(source["url"])
        response = requests.Response()
        response.status_code = 429
        response.headers["Retry-After"] = format_datetime(NOW + timedelta(minutes=10), usegmt=True)
        response.raise_for_status()

    monkeypatch.setattr(media, "_download", limited)
    assert media.refresh_media(settings, session=None, entries=entries, now=NOW) == dict.fromkeys(entries, "rate_limited")
    assert media.refresh_media(settings, session=None, entries=entries, now=NOW + timedelta(minutes=5), force=True) == dict.fromkeys(entries, "rate_limited")
    assert sent == [entries["player-1"]["url"]]
    assert (tmp_path / "download-cooldowns.json").is_file()


def test_bundled_portrait_survives_broken_or_mismatched_local_cache(tmp_path, monkeypatch):
    assets = tmp_path / "bundled"
    assets.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    settings = replace(DashboardSettings.load(), media_cache=cache)
    path = assets / "player-1.webp"
    Image.new("RGB", (30, 30), "navy").save(path, format="WEBP")
    (cache / path.name).write_bytes(b"not an image")
    monkeypatch.setattr(media, "ASSETS", assets)
    monkeypatch.setattr(media, "manifest", lambda path=None: {"player-1": {"nba_id": 1}})
    markup = media.media_html(settings, "player", 1, "Player One")
    assert media._uri(path, path.stat().st_mtime_ns) in markup

    Image.new("RGB", (30, 30), "red").save(cache / path.name, format="WEBP")
    (cache / "licenses.json").touch()
    monkeypatch.setattr(media, "manifest", lambda path=None: {"player-1": {"nba_id": 2 if path else 1}})
    assert media._uri(path, path.stat().st_mtime_ns) in media.media_html(settings, "player", 1, "Player One")
    assert "unavailable" in media.media_html(settings, "player", 2, "Player Two")
