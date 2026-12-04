"""Factories shared by automated and explicit collection commands."""
from src.phase1.http import Collector
from src.phase1.injuries import InjurySource
from src.phase1.pipeline import Pipeline
from src.phase1.sources import NbaSource
from src.phase1.storage import utc_now
from src.phase2.config import ServiceSettings
from src.phase2.usage import USAGE_FILE, UsageManager


def usage_for(settings, now=utc_now):
    return UsageManager(settings.phase1.root / USAGE_FILE, settings.providers, now=now,
                        timezone=settings.phase1.timezone)


def collector_for(settings=None, shutdown=None, *, now=utc_now, http_options=None):
    settings = ServiceSettings.load() if settings is None else settings
    interruptible = {"wait": shutdown.wait, "stop": shutdown.is_set} if shutdown is not None else {}
    return Collector(settings.phase1.root, **(settings.phase1.http | (http_options or {})),
                     usage=usage_for(settings, now), cache_ttl=settings.cache_ttl, now=now, **interruptible)


def pipeline_for(settings, collector, shutdown=None, *, now=utc_now):
    return Pipeline(settings.phase1, NbaSource(collector, now=now), InjurySource(collector, now=now),
                    now=now, stop=shutdown.is_set if shutdown is not None else None)
