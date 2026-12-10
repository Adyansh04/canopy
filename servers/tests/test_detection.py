"""The YOLOE detector with a fake model: boxes, masks and duplicate suppression."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic.detection import YoloeDetector  # noqa: E402

from .fakes import Scratch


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
