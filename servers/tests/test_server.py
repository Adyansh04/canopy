"""The server's requests and replies: detection, embedding, validation and the socket."""

import importlib.util
import sys
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic.describers import (  # noqa: E402
    DescriberChain,
    NoDescriber,
)
from semantic.detection import _box_iou, _suppress_duplicates  # noqa: E402
from semantic.embedding import GREY, masked_crop  # noqa: E402
from semantic.server import (  # noqa: E402
    SemanticServer,
    _answer,
    _phrase_list,
    _threshold,
)

from .fakes import OBJECT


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
    path = Path(__file__).resolve().parents[2] / "canopy_perception/canopy_perception/instances.py"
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
