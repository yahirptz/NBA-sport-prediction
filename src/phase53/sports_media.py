"""Cache raster portraits and logos discovered by the public results adapter."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import time
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError
import requests

from src.phase1.storage import atomic_bytes


HOSTS = {"a.espncdn.com", "a1.espncdn.com", "a2.espncdn.com", "a3.espncdn.com"}
BITMAP_PATHS = ("/i/headshots/", "/i/teamlogos/", "/i/espn/networks/")
MAX_BYTES = 900_000
RETRY_SECONDS = 86_400


def _asset_key(url):
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.hostname not in HOSTS or parsed.port is not None
                or parsed.username or parsed.password or not parsed.path.startswith(BITMAP_PATHS)
                or ".." in parsed.path.split("/") or "%" in parsed.path or len(url) > 450):
            return None
    except (TypeError, ValueError):
        return None
    return sha256(url.encode()).hexdigest()


def cached_media_path(root, url):
    return Path(root) / (key + ".webp") if url and (key := _asset_key(url)) else None


def _raster(response):
    if response.status_code != 200 or response.headers.get("Content-Type", "").split(";")[0] not in {
        "image/png", "image/jpeg", "image/webp"
    }:
        raise ValueError("The provider did not return a raster image")
    payload = bytearray()
    for chunk in response.iter_content(chunk_size=32_768):
        payload.extend(chunk)
        if len(payload) > MAX_BYTES:
            raise ValueError("Image exceeds cache limit")
    with Image.open(BytesIO(payload)) as image:
        if image.width * image.height > 3_000_000:
            raise ValueError("Image exceeds size limit")
        image = image.convert("RGBA")
        image.thumbnail((120, 120))
        output = BytesIO()
        image.save(output, format="WEBP", quality=86)
        return output.getvalue()


def cache_media(root, addresses, *, max_requests=3, session=None):
    """Read a few missing provider assets, then reuse them for every browser view."""
    pending = []
    for url in dict.fromkeys(url for url in addresses if url):
        path = cached_media_path(root, url)
        if not path or path.is_file():
            continue
        missed = path.with_suffix(".miss")
        if missed.is_file() and time() - missed.stat().st_mtime < RETRY_SECONDS:
            continue
        pending.append((url, path, missed))
        if len(pending) >= max_requests:
            break
    if not pending:
        return 0
    pending[0][1].parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    requests_sent = 0
    client = session or requests.Session()
    try:
        for url, path, missed in pending:
            requests_sent += 1
            try:
                with client.get(url, stream=True, timeout=(2, 3), allow_redirects=False) as response:
                    payload = _raster(response)
                atomic_bytes(path, payload)
            except (requests.RequestException, UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                missed.touch()
    finally:
        if session is None:
            client.close()
    return requests_sent
