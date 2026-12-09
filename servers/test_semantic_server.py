"""Unit tests for the semantic server, servers/semantic/: no GPU, no network, no model weights.

$CANOPY_HOME/.venv/bin/python -m unittest servers/test_semantic_server.py
"""

import argparse
import base64
import contextlib
import importlib.util
import io
import json
import pickle
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

# The path edit comes first so the modules beside this file import; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic.config import load_config  # noqa: E402
from semantic.describers import (  # noqa: E402
    DescriberChain,
    NoDescriber,
    OpenAIDescriber,
    Unavailable,
)
from semantic.detection import YoloeDetector, _box_iou, _suppress_duplicates  # noqa: E402
from semantic.embedding import GREY, masked_crop  # noqa: E402
from semantic.gemini import (  # noqa: E402
    FREE_TIER,
    FREE_TIER_UNLISTED,
    GeminiDescriber,
    GeminiLimiter,
)
from semantic.prompts import parse_answer  # noqa: E402
from semantic.server import (  # noqa: E402
    DESCRIBERS,
    SemanticServer,
    _answer,
    _decode,
    _phrase_list,
    _threshold,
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
ROUTES = {"object": ["lite", "flash"], "room": ["flash"]}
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


MUG = {"name": "Mug", "caption": "A white ceramic mug.", "label_ok": False, "confidence": 0.9}
QUOTA = b'{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}'
PER_DAY = refusal("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
PER_MINUTE = refusal("GenerateRequestsPerMinutePerProjectPerModel-FreeTier")
BUSY = b'{"error": {"code": 503, "message": "This model is currently experiencing high demand."}}'
OBJECT = {"labels": {"cup": 3, "mug": 1}}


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


class FakeDescriber:
    def __init__(self, name, answer=None, error=None):
        self.name = name
        self.answer = answer
        self.error = error
        self.calls = 0

    def describe(self, task, images, context):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return dict(self.answer)


ANSWER = {
    "model": "m",
    "name": "mug",
    "caption": "",
    "label_ok": True,
    "room_type": "",
    "confidence": 0.8,
}


class ChainTest(Scratch):
    def test_falls_through_an_unavailable_describer(self):
        chain = DescriberChain(
            [FakeDescriber("a", error=Unavailable("rate limited")), FakeDescriber("b", ANSWER)]
        )
        self.assertEqual(chain.describe("object", [], OBJECT)["backend"], "b")

    def test_first_answer_wins(self):
        second = FakeDescriber("b", ANSWER)
        chain = DescriberChain([FakeDescriber("a", ANSWER), second])
        self.assertEqual(chain.describe("object", [], OBJECT)["backend"], "a")
        self.assertEqual(second.calls, 0)

    def test_all_failing_names_every_reason(self):
        chain = DescriberChain(
            [
                FakeDescriber("a", error=Unavailable("rate limited")),
                FakeDescriber("b", error=ValueError("no JSON in the answer")),
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "a: rate limited; b: no JSON"):
            chain.describe("object", [], OBJECT)

    def test_gemini_quota_falls_back_to_the_local_vlm(self):
        key_file = self.dir / "gemini.env"
        key_file.write_text("key")
        local = Transport(
            (
                200,
                json.dumps(
                    {"model": "qwen3.5-4b", "choices": [{"message": {"content": json.dumps(MUG)}}]}
                ).encode(),
            )
        )
        chain = DescriberChain(
            [
                GeminiDescriber(
                    {"object": ["lite"], "room": []},
                    CAPS,
                    key_file,
                    self.limiter(),
                    transport=Transport((429, QUOTA)),
                ),
                OpenAIDescriber("http://127.0.0.1:8080/v1", "qwen3.5-4b", transport=local),
            ]
        )
        answer = chain.describe("object", [np.zeros((64, 64, 3), np.uint8)], OBJECT)
        self.assertEqual(
            (answer["backend"], answer["model"], answer["name"]), ("openai", "qwen3.5-4b", "mug")
        )
        url, _, body = local.calls[0]
        self.assertEqual(url, "http://127.0.0.1:8080/v1/chat/completions")
        content = body["messages"][0]["content"]
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(body["response_format"]["type"], "json_schema")

    def test_unreachable_local_vlm_is_unavailable(self):
        describer = OpenAIDescriber(
            "http://127.0.0.1:8080/v1", "m", transport=Transport(Unavailable("refused"))
        )
        with self.assertRaises(Unavailable):
            describer.describe("room", [], {"objects": ["bed"]})

    def test_none_echoes_the_detector(self):
        answer = NoDescriber().describe("object", [], OBJECT)
        self.assertEqual((answer["name"], answer["confidence"]), ("cup", 0.0))
        room = NoDescriber().describe("room", [], {"objects": [], "room_type": "Kitchen"})
        self.assertEqual(room["room_type"], "kitchen")
        # No guess, no type: never 'other', which the world model would take as an answer.
        self.assertEqual(NoDescriber().describe("room", [], {"objects": {}})["room_type"], "")


class ParseAnswerTest(unittest.TestCase):
    def test_json_inside_prose_and_fences(self):
        text = 'Sure!\n```json\n{"name": "Mug", "caption": " A  mug. ", "label_ok": true}\n```'
        answer = parse_answer(text, "object")
        self.assertEqual(
            (answer["name"], answer["caption"], answer["label_ok"]), ("mug", "A mug.", True)
        )

    def test_loose_types(self):
        def parse(**fields):
            return parse_answer(json.dumps({"name": "mug", **fields}), "object")

        self.assertTrue(parse(label_ok="yes")["label_ok"])
        self.assertFalse(parse(label_ok="no")["label_ok"])
        self.assertFalse(parse()["label_ok"])
        self.assertAlmostEqual(parse(confidence="85%")["confidence"], 0.85)
        self.assertAlmostEqual(parse(confidence=85)["confidence"], 0.85)
        self.assertEqual(parse(confidence="high")["confidence"], 0.5)
        self.assertEqual(parse(confidence=-1)["confidence"], 0.0)
        self.assertEqual(
            parse_answer('{"Name": "mug", "Confidence": NaN}', "object")["confidence"], 0.5
        )

    def test_name_is_a_short_noun(self):
        answer = parse_answer('{"name": "A large red office chair."}', "object")
        self.assertEqual(answer["name"], "red office chair")

    def test_room_type_is_one_of_the_list(self):
        def room(value):
            return parse_answer(json.dumps({"room_type": value}), "room")["room_type"]

        self.assertEqual(room("Living_Room"), "living room")
        self.assertEqual(room("master bedroom"), "bedroom")
        self.assertEqual(room("Lounge"), "living room")
        self.assertEqual(room("walk-in closet"), "storage room")
        self.assertEqual(room("spaceship"), "other")
        answer = parse_answer('{"room_type": "kitchen"}', "room")
        self.assertEqual((answer["name"], answer["room_type"]), ("kitchen", "kitchen"))

    def test_unusable_answers(self):
        for text in ("no json here", "[1, 2]", '{"name": ""}', '{"caption": "a thing"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_answer(text, "object")


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def bool(self):
        return FakeTensor(self.array.astype(bool))

    def cpu(self):
        return self

    def numpy(self):
        return self.array

    def tolist(self):
        return self.array.tolist()


class FakeYoloe:
    """Records set_classes and predict; answers with fixed masks labelled by class index."""

    def __init__(self, masks=None, scores=(), classes=(), names=None):
        self.names = names or {}
        self.vocabularies = []
        self.predictions = []
        self._masks, self._scores, self._classes = masks, scores, classes

    def set_classes(self, classes):
        self.vocabularies.append(list(classes))
        self.names = dict(enumerate(classes))

    def predict(self, image, **kwargs):
        self.predictions.append((image, kwargs))
        masks = None if self._masks is None else SimpleNamespace(data=FakeTensor(self._masks))
        boxes = SimpleNamespace(conf=FakeTensor(self._scores), cls=FakeTensor(self._classes))
        return [SimpleNamespace(masks=masks, boxes=boxes, names=self.names)]


class YoloeTest(Scratch):
    def detector(self, model, prompt_free=False):
        return YoloeDetector(model, "cpu", self.dir, prompt_free=prompt_free)

    def test_vocabulary_is_set_only_when_it_changes(self):
        model = FakeYoloe()
        detector = self.detector(model)
        image = np.zeros((4, 6, 3), np.uint8)
        detector.segment(image, ["chair", "table"], 0.3, 0.25)
        detector.segment(image, ["chair", "table"], 0.3, 0.25)
        self.assertEqual(model.vocabularies, [["chair", "table"]])
        detector.segment(image, ["table", "chair"], 0.3, 0.25)
        self.assertEqual(len(model.vocabularies), 2)
        self.assertEqual(len(model.predictions), 3)  # one pass per request, whatever the list

    def test_prompt_free_ignores_phrases(self):
        model = FakeYoloe(names={0: "armchair"})
        self.detector(model, prompt_free=True).segment(np.zeros((4, 6, 3), np.uint8), [], 0.3, 0.2)
        self.assertEqual(model.vocabularies, [])

    def test_text_prompted_needs_phrases(self):
        with self.assertRaisesRegex(ValueError, "yoloe-pf"):
            self.detector(FakeYoloe()).segment(np.zeros((4, 6, 3), np.uint8), [], 0.3, 0.25)

    def test_instances(self):
        masks = np.zeros((2, 4, 6), bool)
        masks[0, 1:3, 2:5] = True
        model = FakeYoloe(masks, scores=[0.9, 0.5], classes=[1, 0])
        image = np.zeros((4, 6, 3), np.uint8)
        image[..., 0] = 255  # red in RGB
        instances = self.detector(model).segment(image, ["chair", "mug"], 0.3, 0.25)
        self.assertEqual(len(instances), 1)  # the empty mask is dropped
        self.assertEqual((instances[0]["label"], instances[0]["roi"]), ("mug", [2, 1, 3, 2]))
        self.assertEqual(instances[0]["mask"].tolist(), [[255] * 3] * 2)
        sent, kwargs = model.predictions[0]
        self.assertEqual(sent[0, 0].tolist(), [0, 0, 255])  # BGR for ultralytics
        self.assertTrue(kwargs["retina_masks"] and kwargs["agnostic_nms"])
        self.assertEqual(kwargs["conf"], 0.3)

    def test_one_instance_per_region(self):
        masks = np.zeros((3, 20, 20), bool)
        masks[0, 0:10, 0:10] = True
        masks[1, 0:10, 0:9] = True  # the same object from a neighbouring anchor
        masks[2, 4:8, 4:8] = True  # something on top of it
        model = FakeYoloe(masks, scores=[0.4, 0.8, 0.5], classes=[0, 1, 1])
        instances = self.detector(model).segment(
            np.zeros((20, 20, 3), np.uint8), ["table", "desk"], 0.3, 0.25
        )
        self.assertEqual(
            [(i["label"], i["score"]) for i in instances], [("desk", 0.8), ("desk", 0.5)]
        )


class FakeDetector:
    name = "fake"

    def __init__(self, instances):
        self.instances = instances
        self.phrases = None

    def segment(self, image, phrases, box_threshold, text_threshold):
        self.phrases = phrases
        return [dict(instance) for instance in self.instances]


class FakeEmbedder:
    name = "fake-embedder"

    def __init__(self):
        self.images = None

    def embed_images(self, images):
        self.images = images
        return np.eye(len(images), 4, dtype=np.float32)

    def embed_text(self, texts):
        return np.ones((len(texts), 4), np.float32) / 2.0


class ServerTest(unittest.TestCase):
    def setUp(self):
        mask = np.array([[255, 0], [255, 255]], np.uint8)
        self.detector = FakeDetector(
            [{"label": "mug", "score": 0.8, "roi": [1, 1, 2, 2], "mask": mask}]
        )
        self.embedder = FakeEmbedder()
        chain = DescriberChain([NoDescriber()])
        self.server = SemanticServer(self.detector, self.embedder, chain)
        self.image = np.full((4, 4, 3), 200, np.uint8)

    def test_segment_with_embeddings(self):
        reply = self.server.handle(
            {
                "endpoint": "segment",
                "data": {
                    "image": self.image,
                    "phrases": ["mug", " mug ", "", "bowl"],
                    "embed": True,
                },
            }
        )
        self.assertEqual(self.detector.phrases, ["mug", "bowl"])
        self.assertEqual(reply["instances"][0]["embedding"].tolist(), [1.0, 0.0, 0.0, 0.0])
        crop = self.embedder.images[0]
        self.assertEqual(crop.shape, (2, 2, 3))
        self.assertEqual(crop[0, 1].tolist(), [GREY] * 3)  # outside the mask
        self.assertEqual(crop[1, 1].tolist(), [200] * 3)

    def test_segment_without_embed_matches_the_vision_server(self):
        reply = self.server.handle(
            {"endpoint": "segment", "data": {"image": self.image, "phrases": ["mug"]}}
        )
        self.assertEqual(set(reply), {"model", "elapsed_ms", "instances"})
        self.assertEqual(set(reply["instances"][0]), {"label", "score", "roi", "mask"})

    def test_masked_crop_is_a_padded_grey_square(self):
        image = np.full((20, 20, 3), 50, np.uint8)
        crop = masked_crop(image, [0, 0, 10, 5], np.full((5, 10), 255, np.uint8))
        self.assertEqual(crop.shape, (12, 12, 3))
        self.assertEqual(crop[0, 0].tolist(), [GREY] * 3)
        self.assertEqual(crop[6, 6].tolist(), [50] * 3)

    def test_embed_text(self):
        reply = self.server.handle({"endpoint": "embed_text", "data": {"texts": ["a mug"]}})
        self.assertEqual((reply["model"], reply["embeddings"].shape), ("fake-embedder", (1, 4)))

    def test_describe(self):
        reply = self.server.handle(
            {
                "endpoint": "describe",
                "data": {"task": "object", "images": [self.image], "context": OBJECT},
            }
        )
        self.assertEqual((reply["backend"], reply["name"]), ("none", "cup"))
        self.assertIn("elapsed_ms", reply)

    def test_failures_are_replies(self):
        for request in (
            {"endpoint": "nope"},
            "not a map",
            {"endpoint": "segment", "data": {"image": np.zeros((4, 4), np.uint8)}},
            {"endpoint": "describe", "data": {"task": "object", "images": []}},
            {"endpoint": "describe", "data": {"task": "garage"}},
            {"endpoint": "embed_text", "data": {"texts": [""]}},
        ):
            with self.subTest(request=request):
                self.assertIn("error", self.server.handle(request))

    def test_without_an_embedder_embed_is_ignored(self):
        self.server.embedder = None
        reply = self.server.handle(
            {
                "endpoint": "segment",
                "data": {"image": self.image, "phrases": ["mug"], "embed": True},
            }
        )
        self.assertNotIn("error", reply)
        self.assertTrue(all("embedding" not in instance for instance in reply["instances"]))

    def test_each_port_answers_only_its_endpoints(self):
        request = {"endpoint": "embed_text", "data": {"texts": ["a mug"]}}
        self.assertIn("other port", self.server.handle(request, {"ping", "describe"})["error"])
        self.assertNotIn("error", self.server.handle(request, {"ping", "embed_text"}))


def _load_instances():
    """canopy_perception's instances.py, loaded by path: it imports nothing from ROS."""
    path = (
        Path(__file__).resolve().parent.parent / "canopy_perception/canopy_perception/instances.py"
    )
    spec = importlib.util.spec_from_file_location("canopy_perception_instances", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InstancesParityTest(unittest.TestCase):
    """The detector node treats a segmentation service's instances as the server treats its own."""

    def setUp(self):
        self.instances = _load_instances()

    def test_the_grey_and_the_crop_match(self):
        self.assertEqual(self.instances.GREY, GREY)
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        for roi in ([3, 5, 20, 11], [0, 0, 64, 48], [40, 30, 1, 17]):
            mask = rng.integers(0, 2, (roi[3], roi[2]), dtype=np.uint8)
            for pad in (0.0, 0.1, 0.35):
                np.testing.assert_array_equal(
                    self.instances.masked_crop(image, roi, mask, pad),
                    masked_crop(image, roi, mask, pad),
                )

    def test_overlap_and_duplicates_match(self):
        boxes = ([0, 0, 10, 10], [5, 5, 10, 10], [20, 20, 4, 4], [0, 0, 10, 10], [9, 9, 1, 1])
        for a in boxes:
            for b in boxes:
                self.assertEqual(self.instances.box_iou(a, b), _box_iou(a, b))
        candidates = [
            {"label": label, "score": score, "roi": roi}
            for label, score, roi in (
                ("chair", 0.9, [0, 0, 10, 10]),
                ("armchair", 0.8, [1, 0, 10, 10]),
                ("table", 0.7, [30, 30, 12, 8]),
                ("desk", 0.95, [31, 30, 12, 8]),
            )
        ]
        for threshold in (0.5, 0.7, 0.95):
            self.assertEqual(
                self.instances.suppress_duplicates(candidates, threshold),
                _suppress_duplicates(candidates, threshold),
            )


class RequestValidationTest(unittest.TestCase):
    def test_phrases_are_a_list(self):
        self.assertEqual(_phrase_list([" mug ", "mug", "", "tray"]), ["mug", "tray"])
        self.assertEqual(_phrase_list(None), [])
        with self.assertRaises(ValueError):
            _phrase_list("mug")

    def test_thresholds_are_from_zero_to_one(self):
        self.assertEqual(_threshold({}, "box_threshold", 0.3), 0.3)
        self.assertEqual(_threshold({"box_threshold": "0.5"}, "box_threshold", 0.3), 0.5)
        for value in (float("nan"), -0.1, 1.5, None, "high"):
            with self.assertRaises(ValueError):
                _threshold({"box_threshold": value}, "box_threshold", 0.3)


class SocketTest(unittest.TestCase):
    """The loop on a real socket, with a stand-in for the models."""

    def test_the_fewest_phrases_are_answered_first(self):
        import msgpack
        import zmq

        handled, release = [], threading.Event()

        class Server:
            def handle(self, request, endpoints):
                handled.append(request["tag"])
                if request["tag"] == "first":
                    release.wait(5)  # the others queue up behind it meanwhile
                return {"tag": request["tag"]}

        context = zmq.Context()
        router = context.socket(zmq.ROUTER)
        port = router.bind_to_random_port("tcp://127.0.0.1")
        threading.Thread(target=_answer, args=(router, Server(), set()), daemon=True).start()
        clients = {}
        for tag, phrases in (("first", 1), ("map", 30), ("pick", 1), ("bad", None), ("few", 5)):
            client = context.socket(zmq.REQ)
            client.connect(f"tcp://127.0.0.1:{port}")
            if phrases is None:
                client.send(b"\xc1")  # never valid msgpack
            else:
                client.send(msgpack.packb({"tag": tag, "data": {"phrases": ["x"] * phrases}}))
            clients[tag] = client
            time.sleep(0.2)
        release.set()
        try:
            for tag, client in clients.items():
                self.assertTrue(client.poll(5000), f"{tag} got no answer")
                reply = msgpack.unpackb(client.recv())
                self.assertEqual(reply.get("tag"), None if tag == "bad" else tag)
            self.assertEqual(handled, ["first", "pick", "few", "map"])
        finally:
            for client in clients.values():
                client.close(linger=0)
            context.term()

    def test_a_reply_that_cannot_be_packed_is_answered_and_the_loop_goes_on(self):
        import msgpack
        import zmq

        class Server:
            def handle(self, request, endpoints):
                return {"value": object()} if request["tag"] == "broken" else {"tag": "ok"}

        context = zmq.Context()
        router = context.socket(zmq.ROUTER)
        port = router.bind_to_random_port("tcp://127.0.0.1")
        threading.Thread(target=_answer, args=(router, Server(), set()), daemon=True).start()
        client = context.socket(zmq.REQ)
        client.connect(f"tcp://127.0.0.1:{port}")
        try:
            for tag in ("broken", "after"):
                client.send(msgpack.packb({"tag": tag}))
                self.assertTrue(client.poll(5000), f"{tag} got no answer")
                reply = msgpack.unpackb(client.recv())
                if tag == "broken":
                    self.assertIn("reply not packed", reply["error"])
                else:
                    self.assertEqual(reply, {"tag": "ok"})
        finally:
            client.close(linger=0)
            context.term()


class ConfigTest(Scratch):
    def test_flags_and_overrides(self):
        args = argparse.Namespace(
            config=None,
            host=None,
            port=None,
            device=None,
            detector="yoloe-pf",
            embedder=None,
            describer="openai",
            set=[
                "gemini.object=[gemma-4-26b-a4b-it]",
                "yoloe.imgsz=800",
                "yoloe-pf.max_det=50",
                f"gemini.key_file={self.dir}/none",
                f"gemini.usage_file={self.usage}",
            ],
        )
        config = load_config(args)
        self.assertEqual((config["detector"], config["describer"]), ("yoloe-pf", "openai"))
        self.assertEqual((config["yoloe"]["imgsz"], config["yoloe"]["half"]), (800, True))
        # A section named with a hyphen takes its own keys, not its prefix's.
        self.assertEqual(config["yoloe-pf"]["max_det"], 50)
        self.assertEqual(config["yoloe"]["max_det"], 100)
        self.assertEqual(DESCRIBERS["gemini"](config)._routes["object"], ["gemma-4-26b-a4b-it"])


if __name__ == "__main__":
    unittest.main()
