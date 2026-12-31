"""The describer chain and the parsing of a describer's answer."""

import json
import sys
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic.describers import (  # noqa: E402
    DescriberChain,
    NoDescriber,
    OpenAIDescriber,
    Unavailable,
)
from semantic.gemini import (  # noqa: E402
    GeminiDescriber,
)
from semantic.prompts import parse_answer  # noqa: E402

from .fakes import CAPS, MUG, OBJECT, QUOTA, Scratch, Transport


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

    def test_other_names_are_a_few_nouns_besides_the_name(self):
        def others(value):
            answer = parse_answer(json.dumps({"name": "sofa", "other_names": value}), "object")
            return answer["other_names"]

        self.assertEqual(others(["A couch.", "Sofa", "settee", "couch"]), ["couch", "settee"])
        self.assertEqual(others(["a", "b", "c", "d", "e"]), ["b", "c", "d"])
        self.assertEqual(others("couch"), [])
        self.assertEqual(parse_answer('{"name": "sofa"}', "object")["other_names"], [])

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
