"""Fixtures the server tests share: a fake clock and scratch folder, a fake HTTP transport, and sample answers."""

import json
import sys
import tempfile
import unittest
import unittest.mock
from datetime import datetime, timezone
from pathlib import Path

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic.gemini import (  # noqa: E402
    FREE_TIER,  # noqa: E402
    GeminiLimiter,
)


def utc(*fields):
    return datetime(*fields, tzinfo=timezone.utc).timestamp()


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


CAPS = {
    "lite": {"per_minute": 5, "per_day": 100},
    "flash": {"per_minute": 2, "per_day": 3, "thinking": "low"},
}
# The free tier must allow the caps above, or the describers refuse them.
FREE_TIER.update(lite=(15, 500), flash=(5, 20))


class Scratch(unittest.TestCase):
    """A temporary directory and a clock at noon Pacific (PDT) on 2026-09-24."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.usage = self.dir / "gemini_usage.json"
        self.clock = Clock(utc(2026, 9, 24, 19, 0))

    def limiter(self, models=CAPS):
        return GeminiLimiter(self.usage, models, clock=self.clock)


MUG = {"name": "Mug", "caption": "A white ceramic mug.", "label_ok": False, "confidence": 0.9}
QUOTA = b'{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}'


OBJECT = {"labels": {"cup": 3, "mug": 1}}


class Transport:
    """Plays back (status, body) replies, or raises an exception given in their place."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def models(self):
        return [url.rsplit("/", 1)[1].split(":")[0] for url, _, _ in self.calls]
