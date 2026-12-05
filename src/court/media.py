"""Serve attributed local media and refresh approved assets on explicit command."""
import argparse
import base64
from datetime import timedelta
from functools import lru_cache
from html import escape
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps
import requests

from src.court.data import DashboardSettings
from src.phase1.storage import atomic_bytes, timestamp, utc_now

ASSETS = Path(__file__).with_name("assets")
HOSTS = {"upload.wikimedia.org", "thumb.wikimedia.org"}
MAX_BYTES = 20 * 1024 * 1024


@lru_cache(maxsize=4)
def _manifest_at(path, _modified):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest(path=ASSETS / "licenses.json"):
    return _manifest_at(path, path.stat().st_mtime_ns) if path.is_file() else {}


@lru_cache(maxsize=260)
def _uri(path, _modified):
    with Image.open(path) as probe:
        if probe.format != "WEBP":
            raise ValueError("Unexpected cached media format")
        probe.verify()
    return "data:image/webp;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _image_path(settings, key):
    cache = Path(settings.media_cache) / f"{key}.webp"
    return cache if cache.is_file() else ASSETS / f"{key}.webp"


def media_html(settings, kind, identity, label, abbreviated="", *, eager=False):
    """Embed cached bytes so browser navigation cannot contact any image provider."""
    key = f"{kind}-{identity}"
    image = _image_path(settings, key) if key in manifest() else None
    style = "cp-headshot" if kind == "player" else "cp-logo"
    loading = "eager" if eager else "lazy"
    if image is not None:
        try:
            uri = _uri(image, image.stat().st_mtime_ns)
            return f'<img class="{style}" src="{uri}" alt="{escape(label)}" loading="{loading}" decoding="async">'
        except (OSError, ValueError):
            pass
    return (f'<span class="{style} cp-placeholder" role="img" aria-label="{escape(label)} unavailable">'
            f'{escape(abbreviated or "—")}</span>')


def _download(source, size, kind, session):
    url = urlsplit(source["url"])
    if url.scheme != "https" or url.hostname not in HOSTS or not source.get("license") or not source.get("source"):
        raise ValueError("Media refresh requires an attributed Wikimedia Commons HTTPS asset")
    with session.get(url.geturl(), timeout=(5, 15), stream=True, allow_redirects=False,
                     headers={"User-Agent": "CourtPredict/4.1 (local Wikimedia media cache)"}) as response:
        response.raise_for_status()
        if response.status_code != 200 or not response.headers.get("Content-Type", "").lower().startswith("image/"):
            raise ValueError("Unexpected response from the image source")
        content = BytesIO()
        for chunk in response.iter_content(65536):
            content.write(chunk)
            if content.tell() > MAX_BYTES:
                raise ValueError("Media exceeds the local cache size limit")
    with Image.open(content) as original:
        if original.width * original.height > 31_000_000:
            raise ValueError("Media dimensions exceed the local cache limit")
        image = ImageOps.exif_transpose(original).convert("RGBA" if kind == "team" else "RGB")
        if kind == "player":
            image = ImageOps.fit(image, (size, size), Image.Resampling.LANCZOS, centering=(.5, .24))
        else:
            image.thumbnail((size, size), Image.Resampling.LANCZOS)
        result = BytesIO()
        image.save(result, format="WEBP", quality=86, method=5)
    return result.getvalue()


def refresh_media(settings, *, session, entries=None, now=None, force=False):
    """Cache successful downloads and negative results with separate expiration times."""
    entries = manifest() if entries is None else entries
    now = timestamp(utc_now() if now is None else now)
    root = Path(settings.media_cache)
    results = {}
    for key, source in entries.items():
        kind, separator, identity = key.partition("-")
        if not separator or kind not in {"player", "team"} or not identity.isalnum():
            raise ValueError("Media key must be an NBA player ID or team abbreviation")
        image, state = root / f"{key}.webp", root / f"{key}.json"
        previous = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {}
        due = previous.get("next_check_at")
        ready = previous.get("status") == "cached" and image.is_file()
        negative = previous.get("status") == "unavailable"
        if not force and due and timestamp(due) > now and (ready or negative):
            results[key] = "cache_hit" if ready else "negative_cache_hit"
            continue
        size = settings.headshot_size if kind == "player" else settings.logo_size
        try:
            atomic_bytes(image, _download(source, size, kind, session))
            status, duration = "cached", timedelta(days=settings.media_recheck_days)
        except (OSError, ValueError, requests.RequestException, Image.DecompressionBombError):
            status, duration = "unavailable", timedelta(hours=settings.media_failure_hours)
        atomic_bytes(state, json.dumps({"status": status, "next_check_at": (now + duration).isoformat()}).encode())
        results[key] = status
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sync"])
    parser.add_argument("--only", action="append", help="Refresh a listed identity, such as team-ATL")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    sources = manifest()
    if args.only and set(args.only) - sources.keys():
        parser.error("Select player or team identities from the attributed media manifest")
    with requests.Session() as session:
        result = refresh_media(DashboardSettings.load(), session=session, force=args.force,
                               entries={key: sources[key] for key in args.only} if args.only else sources)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
