"""The request limiter: per-minute and per-day budgets, kept across restarts."""

import json
import sys
from pathlib import Path

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic.describers import (  # noqa: E402
    Unavailable,
)
from semantic.gemini import (  # noqa: E402
    FREE_TIER_UNLISTED,
)

from .fakes import Scratch, utc


class LimiterTest(Scratch):
    def test_minute_window(self):
        limiter = self.limiter()
        for _ in range(5):
            limiter.acquire("lite")
        with self.assertRaisesRegex(Unavailable, "a minute"):
            limiter.acquire("lite")
        self.clock.now += 59
        with self.assertRaises(Unavailable):
            limiter.acquire("lite")
        self.clock.now += 2
        limiter.acquire("lite")

    def test_daily_cap(self):
        limiter = self.limiter()
        for _ in range(100):
            limiter.acquire("lite")
            self.clock.now += 13
        with self.assertRaisesRegex(Unavailable, "a day"):
            limiter.acquire("lite")
        self.assertEqual(limiter.usage()["models"]["lite"]["count"], 100)

    def test_models_are_counted_apart(self):
        limiter = self.limiter()
        for _ in range(3):
            limiter.acquire("flash")
            self.clock.now += 31
        with self.assertRaisesRegex(Unavailable, "3 requests a day"):
            limiter.acquire("flash")
        limiter.acquire("lite")

    def test_day_turns_over_at_midnight_pacific(self):
        self.clock.now = utc(2026, 9, 24, 23, 50)
        limiter = self.limiter({"lite": {"per_minute": 5, "per_day": 2}})
        limiter.acquire("lite")
        limiter.acquire("lite")
        self.clock.now = utc(2026, 9, 25, 0, 30)  # past midnight UTC, 17:30 in California
        with self.assertRaisesRegex(Unavailable, "a day"):
            limiter.acquire("lite")
        self.clock.now = utc(2026, 9, 25, 6, 59)  # 23:59 PDT
        with self.assertRaises(Unavailable):
            limiter.acquire("lite")
        self.clock.now = utc(2026, 9, 25, 7, 1)  # 00:01 PDT
        limiter.acquire("lite")
        self.assertEqual(limiter.usage()["day"], "2026-09-25")

    def test_day_follows_standard_time_in_winter(self):
        self.clock.now = utc(2026, 12, 2, 7, 59)  # 23:59 PST
        self.assertEqual(self.limiter().usage()["day"], "2026-12-01")
        self.clock.now = utc(2026, 12, 2, 8, 1)
        self.assertEqual(self.limiter().usage()["day"], "2026-12-02")

    def test_parked_until_the_next_pacific_day(self):
        limiter = self.limiter()
        limiter.park("lite")
        with self.assertRaisesRegex(Unavailable, "parked"):
            limiter.acquire("lite")
        limiter.acquire("flash")
        self.clock.now = utc(2026, 9, 25, 6, 59)
        with self.assertRaises(Unavailable):
            limiter.acquire("lite")
        self.clock.now = utc(2026, 9, 25, 7, 1)
        limiter.acquire("lite")

    def test_parked_for_a_while(self):
        limiter = self.limiter()
        limiter.park("lite", 38)
        with self.assertRaisesRegex(Unavailable, "another 38 s"):
            limiter.acquire("lite")
        self.clock.now += 38
        limiter.acquire("lite")

    def test_state_persists_across_instances(self):
        first, second = self.limiter(), self.limiter()
        for _ in range(3):
            first.acquire("lite")
        second.acquire("lite")
        second.acquire("lite")
        with self.assertRaises(Unavailable):
            first.acquire("lite")
        second.park("lite")
        self.clock.now += 120
        with self.assertRaisesRegex(Unavailable, "parked"):
            self.limiter().acquire("lite")
        self.assertEqual(self.limiter().usage()["models"]["lite"]["count"], 5)

    def test_config_cannot_raise_the_free_tier(self):
        limiter = self.limiter({"flash": {"per_minute": 50, "per_day": 999}})
        for _ in range(5):
            limiter.acquire("flash")
        with self.assertRaisesRegex(Unavailable, "5 requests a minute"):
            limiter.acquire("flash")
        unlisted = self.limiter({"gemini-9-pro": {"per_minute": 50, "per_day": 999}})
        self.assertEqual(unlisted._caps["gemini-9-pro"], FREE_TIER_UNLISTED)

    def test_a_file_from_before_per_model_caps_holds_every_model(self):
        self.usage.write_text(
            json.dumps({"day": "2026-09-24", "count": 20, "exhausted": True, "recent": []})
        )
        with self.assertRaisesRegex(Unavailable, "parked"):
            self.limiter().acquire("flash")
        self.clock.now = utc(2026, 9, 25, 7, 1)
        self.limiter().acquire("flash")

    def test_unreadable_state_fails_closed(self):
        self.usage.write_text("{not json")
        with self.assertRaisesRegex(Unavailable, "unreadable"):
            self.limiter().acquire("lite")
