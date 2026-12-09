"""The Gemini describer: decoding replies, routing between models, quotas and refusals."""

import base64
import contextlib
import io
import json
import pickle
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
from PIL import Image

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic.describers import (  # noqa: E402
    Unavailable,
)
from semantic.gemini import (  # noqa: E402
    GeminiDescriber,
)
from semantic.server import (  # noqa: E402
    _decode,
)

from .fakes import CAPS, MUG, OBJECT, QUOTA, Scratch, Transport, utc

ROUTES = {"object": ["lite", "flash"], "room": ["flash"]}


def gemini_reply(answer, model="lite"):
    return json.dumps(
        {
            "modelVersion": model,
            "candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}}],
        }
    ).encode()


def refusal(quota_id):
    """A 429 as Google sends it: which quota ran out, and how long to wait."""
    return json.dumps(
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "You exceeded your current quota",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id, "quotaValue": "20"}],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "38s"},
                ],
            }
        }
    ).encode()


PER_DAY = refusal("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
PER_MINUTE = refusal("GenerateRequestsPerMinutePerProjectPerModel-FreeTier")
BUSY = b'{"error": {"code": 503, "message": "This model is currently experiencing high demand."}}'


class DecodeTest(unittest.TestCase):
    def test_object_arrays_are_refused_before_they_run(self):
        import msgpack

        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "ran"

            class Payload:
                def __reduce__(self):
                    return (open, (str(marker), "w"))

            array = {b"nd": True, b"type": "|O", b"kind": b"O", b"shape": [1]}
            data = {**array, b"data": pickle.dumps(Payload())}
            message = msgpack.packb({"endpoint": "ping", "data": data})
            with self.assertRaisesRegex(ValueError, "object arrays"):
                msgpack.unpackb(message, object_hook=_decode, raw=False)
            self.assertFalse(marker.exists())

    def test_numeric_arrays_still_decode(self):
        import msgpack
        import msgpack_numpy as mnp

        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        message = msgpack.packb({"image": image}, default=mnp.encode)
        decoded = msgpack.unpackb(message, object_hook=_decode, raw=False)["image"]
        np.testing.assert_array_equal(decoded, image)


class GeminiTest(Scratch):
    def setUp(self):
        super().setUp()
        self.key_file = self.dir / "gemini.env"
        self.key_file.write_text("GEMINI_API_KEY=test-key-123\n")

    def describer(self, transport, routes=ROUTES, limiter=None):
        return GeminiDescriber(
            routes, CAPS, self.key_file, limiter or self.limiter(), transport=transport
        )

    def describe(self, describer, task="object"):
        context = OBJECT if task == "object" else {"objects": {"bed": 2}}
        return describer.describe(task, [np.zeros((900, 600, 3), np.uint8)], context)

    def test_request(self):
        transport = Transport((200, gemini_reply(MUG)))
        answer = self.describe(self.describer(transport))
        self.assertEqual((answer["name"], answer["label_ok"]), ("mug", False))
        self.assertEqual(answer["model"], "lite")

        url, headers, body = transport.calls[0]
        self.assertTrue(url.endswith("/models/lite:generateContent"))
        self.assertNotIn("test-key-123", url)
        self.assertEqual(headers["x-goog-api-key"], "test-key-123")
        config = body["generationConfig"]
        self.assertEqual(config["responseMimeType"], "application/json")
        self.assertEqual(config["mediaResolution"], "MEDIA_RESOLUTION_LOW")
        self.assertEqual(config["responseSchema"]["type"], "OBJECT")
        self.assertEqual(config["responseSchema"]["properties"]["label_ok"]["type"], "BOOLEAN")
        self.assertNotIn("thinkingConfig", config)
        parts = body["contents"][0]["parts"]
        jpeg = base64.b64decode(parts[0]["inlineData"]["data"])
        self.assertEqual(Image.open(io.BytesIO(jpeg)).size, (341, 512))
        self.assertIn('called it "cup"', parts[-1]["text"])

    def test_a_room_goes_to_its_own_models(self):
        room = {"room_type": "bedroom", "name": "bedroom", "caption": "", "label_ok": True}
        transport = Transport((200, gemini_reply({**room, "confidence": 0.9}, "flash")))
        answer = self.describe(self.describer(transport), "room")
        self.assertEqual((answer["room_type"], transport.models), ("bedroom", ["flash"]))
        config = transport.calls[0][2]["generationConfig"]
        self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "low"})

    def test_bare_key(self):
        self.key_file.write_text("bare-key-456")
        transport = Transport((200, gemini_reply(MUG)))
        self.describe(self.describer(transport))
        self.assertEqual(transport.calls[0][1]["x-goog-api-key"], "bare-key-456")

    def test_a_daily_refusal_parks_the_model_until_the_next_day(self):
        flash = (200, gemini_reply(MUG, "flash"))
        transport = Transport((429, PER_DAY), flash, flash, (200, gemini_reply(MUG)))
        describer = self.describer(transport)
        self.assertEqual(self.describe(describer)["model"], "flash")
        self.clock.now += 3600
        self.assertEqual(self.describe(describer)["model"], "flash")
        self.clock.now = utc(2026, 9, 25, 7, 1)
        self.assertEqual(self.describe(describer)["model"], "lite")
        self.assertEqual(transport.models, ["lite", "flash", "flash", "lite"])

    def test_a_minute_refusal_parks_for_the_delay_google_names(self):
        answer = (200, gemini_reply(MUG))
        transport = Transport((429, PER_MINUTE), answer, answer, answer)
        describer = self.describer(transport)
        self.describe(describer)
        self.clock.now += 37
        self.describe(describer)
        self.clock.now += 1
        self.describe(describer)
        self.assertEqual(transport.models, ["lite", "flash", "flash", "lite"])

    def test_a_refusal_that_names_no_minute_quota_parks_for_the_day(self):
        transport = Transport((429, QUOTA), (200, gemini_reply(MUG, "flash")))
        self.describe(self.describer(transport))
        parked = self.limiter().usage()["models"]["lite"]["parked_until"]
        self.assertEqual(parked, utc(2026, 9, 25, 7, 0))

    def test_quota_error_under_another_status(self):
        body = b'{"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "quota for this key"}}'
        transport = Transport((403, body), (200, gemini_reply(MUG, "flash")))
        self.assertEqual(self.describe(self.describer(transport))["model"], "flash")
        self.assertGreater(self.limiter().usage()["models"]["lite"]["parked_until"], self.clock.now)

    def test_a_busy_model_is_asked_again_next_time(self):
        answer = (200, gemini_reply(MUG))
        transport = Transport((503, BUSY), answer, answer)
        describer = self.describer(transport)
        self.describe(describer)
        self.describe(describer)
        self.assertEqual(transport.models, ["lite", "flash", "lite"])
        usage = self.limiter().usage()["models"]["lite"]
        self.assertEqual((usage["count"], usage["parked_until"]), (2, 0.0))

    def test_an_error_that_is_only_text_asks_the_next_model(self):
        transport = Transport((502, b'{"error": "bad gateway"}'), (200, gemini_reply(MUG)))
        self.describe(self.describer(transport))
        self.assertEqual(transport.models, ["lite", "flash"])

    def test_an_unusable_answer_asks_the_next_model(self):
        transport = Transport(
            (200, gemini_reply({"caption": "?"})), (200, gemini_reply(MUG, "flash"))
        )
        self.assertEqual(self.describe(self.describer(transport))["model"], "flash")

    def test_every_model_out_names_each_reason(self):
        transport = Transport((429, PER_DAY), (503, BUSY))
        with self.assertRaisesRegex(
            Unavailable,
            "lite: refused on quota.*until midnight Pacific; flash: answered HTTP 503",
        ):
            self.describe(self.describer(transport))

    def test_a_model_that_failed_is_logged_one_at_its_cap_is_not(self):
        limiter = self.limiter({"lite": {"per_minute": 0, "per_day": 9}, "flash": CAPS["flash"]})
        log = io.StringIO()
        with contextlib.redirect_stderr(log), self.assertRaises(Unavailable):
            self.describe(self.describer(Transport((503, BUSY)), limiter=limiter))
        self.assertNotIn("lite", log.getvalue())
        self.assertIn("flash: answered HTTP 503", log.getvalue())

    def test_one_time_budget_covers_the_whole_route(self):
        waits = []

        def hung(url, headers, body, timeout):
            waits.append(timeout)
            time.sleep(timeout)
            raise Unavailable("timed out")

        describer = GeminiDescriber(
            ROUTES,
            CAPS,
            self.key_file,
            self.limiter(),
            timeout_s=0.05,
            min_attempt_s=0.01,
            transport=hung,
        )
        with self.assertRaisesRegex(Unavailable, "lite: timed out; flash: out of time"):
            self.describe(describer)
        self.assertEqual(len(waits), 1)
        self.assertLessEqual(waits[0], 0.05)

    def test_limiter_refuses_before_any_network_io(self):
        transport = Transport((200, gemini_reply(MUG)))
        limiter = self.limiter({"lite": {"per_minute": 1, "per_day": 9}})
        describer = self.describer(transport, {"object": ["lite"], "room": []}, limiter)
        self.describe(describer)
        with self.assertRaisesRegex(Unavailable, "a minute"):
            self.describe(describer)
        self.assertEqual(len(transport.calls), 1)

    def test_missing_key(self):
        self.key_file.unlink()
        transport = Transport()
        with self.assertRaisesRegex(Unavailable, "no Gemini key"):
            self.describe(self.describer(transport))
        self.assertEqual(transport.calls, [])

    def test_a_model_without_caps_fails_at_start(self):
        with self.assertRaisesRegex(ValueError, "no caps"):
            self.describer(Transport(), {"object": ["lite", "nope"], "room": []})
