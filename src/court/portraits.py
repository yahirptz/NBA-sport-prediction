"""Optional roster-wide discovery of openly licensed, NBA-ID verified photos."""
from collections import Counter, defaultdict
from datetime import timedelta
from html import unescape
from itertools import batched
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import requests

from src.court.media import HOSTS, manifest, rate_limit_end, refresh_media
from src.phase1.pipeline import current_rosters
from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now

AGENT = "CourtPredict/4.2 (opt-in Wikimedia Commons roster portrait cache)"
LICENSE = re.compile(r"CC BY(?:-SA)? (?:2\.[05]|3\.0|4\.0)(?: [A-Za-z ]+)?$")
TAGS = re.compile(r"<[^>]*>")


def _request(session, origin, **params):
    response = session.get(f"https://{origin}/w/api.php", params=params | {"format": "json", "formatversion": 2},
                           timeout=(6, 35), headers={"User-Agent": AGENT}, allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Unexpected Wikimedia metadata response")
    result = response.json()
    if not isinstance(result, dict) or "error" in result:
        raise ValueError("Wikimedia rejected the metadata query")
    return result


def _claims(entity, prop):
    for entry in entity.get("claims", {}).get(prop, ()):
        if entry.get("rank") != "deprecated":
            value = entry.get("mainsnak", {}).get("datavalue", {}).get("value")
            if isinstance(value, str):
                yield value


def _simple(text):
    return unescape(TAGS.sub("", text)).strip()


def _key(title):
    return title.replace(" ", "_").casefold()


def _verified_sources(session, people):
    """Resolve names only to locate entities, then require an exact Wikidata NBA ID."""
    photos = defaultdict(list)
    for group in batched(list(people.values()), 30):
        payload = _request(session, "www.wikidata.org", action="wbgetentities", sites="enwiki", titles="|".join(group),
                           props="claims", redirects="yes")
        for entity in payload.get("entities", {}).values():
            ids = set(_claims(entity, "P3647"))
            if len(ids) != 1:
                continue
            player_id = next(iter(ids))
            files = set(_claims(entity, "P18"))
            if player_id not in people or len(files) != 1:
                continue
            file = next(iter(files))
            photos[player_id].append((file, entity["id"]))
    names = defaultdict(list)
    for player_id, choices in photos.items():
        if len(set(choices)) == 1:
            file, entity = choices[0]
            names[_key(file)].append((player_id, file, entity))
    unique = {name: matches[0] for name, matches in names.items() if len(matches) == 1}
    verified = {}
    for group in batched(list(unique.values()), 30):
        payload = _request(session, "commons.wikimedia.org", action="query", prop="imageinfo", iiurlwidth=480,
                           iiprop="url|size|extmetadata|mime", titles="|".join(f"File:{file}" for _, file, _ in group))
        for page in payload.get("query", {}).get("pages", ()):
            match = unique.get(_key(page.get("title", "").removeprefix("File:")))
            if not match or not page.get("imageinfo"):
                continue
            player_id, _, entity = match
            info = page["imageinfo"][0]
            meta = {key: details["value"] for key, details in info.get("extmetadata", {}).items() if "value" in details}
            license = meta.get("LicenseShortName", "")
            author = _simple(meta.get("Artist", ""))
            restriction = meta.get("Restrictions", "")
            url = urlsplit(info.get("thumburl") or info.get("url", ""))
            source = info.get("descriptionurl", "")
            if (url.scheme != "https" or url.hostname not in HOSTS or restriction not in {"", "personality"}
                    or not source.startswith("https://commons.wikimedia.org/wiki/File:")
                    or info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}
                    or not (LICENSE.fullmatch(license) or license in {"Public domain", "CC0"})
                    or (not author and license not in {"Public domain", "CC0"})):
                continue
            verified[f"player-{player_id}"] = {"name": people[player_id], "nba_id": int(player_id), "entity": entity,
                                               "url": url._replace(query="", fragment="").geturl(), "source": source,
                                               "author": author or "See source file", "license": license,
                                               "license_url": meta.get("LicenseUrl") or source,
                                               "changes": "Contained without cropping and encoded as WebP"}
    return verified


def discover_and_cache(root, settings, session, *, limit=100, force=False, now=None):
    """Process a bounded set of active roster IDs and persist sources and misses."""
    now = timestamp(utc_now() if now is None else now)
    rosters = current_rosters(ParquetStore(root).view().read("rosters"))
    if rosters.empty:
        return {"active_roster_players": 0, "examined": 0, "cached": 0}
    path = Path(settings.media_cache)
    catalog = manifest(path / "licenses.json")
    known = manifest() | catalog
    state_file = path / "discovery.json"
    cooldown_file = path / "discovery-cooldown.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    ids = {str(int(row.player_id)): row.player_name for row in rosters.itertuples() if isinstance(row.player_name, str)}
    coverage = {"active_roster_players": len(ids), "active_players_with_catalog_entry": sum(
        f"player-{key}" in known for key in ids)}
    if cooldown_file.is_file():
        cooldown = json.loads(cooldown_file.read_text(encoding="utf-8"))
        if timestamp(cooldown["retry_at"]) > now:
            return coverage | {"examined": 0, "cached": 0, "retry_at": cooldown["retry_at"]}
    due = {key: value for key, value in ids.items() if f"player-{key}" not in known and (
        force or key not in state or timestamp(state[key]) <= now)}
    people = dict(list(due.items())[:limit])
    try:
        verified = _verified_sources(session, people) if people else {}
    except requests.HTTPError as error:
        response = error.response
        if response is None or response.status_code != 429:
            raise
        retry = rate_limit_end(response, now)
        atomic_bytes(cooldown_file, json.dumps({"retry_at": retry}).encode())
        return coverage | {"examined": 0, "cached": 0, "retry_at": retry}
    result = refresh_media(settings, session=session, entries=verified, force=force, now=now)
    successes = {key: verified[key] for key, state_name in result.items() if state_name in {"cache_hit", "cached"}}
    if successes:
        atomic_bytes(path / "licenses.json", json.dumps(catalog | successes, indent=2, ensure_ascii=False).encode())
    if people:
        next_check = (now + timedelta(days=settings.media_recheck_days)).isoformat()
        state.update({player: next_check for player in people if f"player-{player}" not in successes
                      and result.get(f"player-{player}") != "rate_limited"})
        atomic_bytes(state_file, json.dumps(state).encode())
    covered = sum(f"player-{key}" in (known | successes) for key in ids)
    throttled = {urlsplit(verified[key]["url"]).hostname for key, status in result.items() if status == "rate_limited"}
    retry = {}
    if throttled:
        hosts = json.loads((path / "download-cooldowns.json").read_text(encoding="utf-8"))
        retry = {"retry_at": min(hosts[host] for host in throttled)}
        atomic_bytes(cooldown_file, json.dumps(retry).encode())
    return {"active_roster_players": len(ids), "examined": len(people), "id_and_license_verified": len(verified),
            "cached": len(successes), "active_players_with_catalog_entry": covered,
            "asset_results": dict(Counter(result.values()))} | retry
