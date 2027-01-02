#!/usr/bin/env python3
"""What a camera sees through and a 3D detector measures stays on the map; no simulator.

canopy works at the routine pace with the scene's camera (camera_scene.py) and a 3D detector that
this test plays. The detector measures a glass case; the camera sees the wall behind it, look after
look. Then the detector no longer measures it either, and it goes.
"""

from __future__ import annotations

import os
import sys
import unittest

import pytest
import rclpy

from canopy_msgs.msg import ObjectEvent, Observation3D, Observation3DArray
from canopy_msgs.srv import FindObjects

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

CASE = scene.Box("glass case", (3.9, 3.0, 0.5), (0.6, 0.6, 1.0))
LOOKS = 3  # Of the camera, each with its rechecks.
VIEW_PERIOD_S = 5.0


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(
        **{
            "world_dir": "",
            "sources": ["head", "boxes"],
            "source.boxes.type": "observations_3d",
            "source.boxes.topic": "/boxes",
            "pace.mode": "routine",
            "pace.routine.frame_gap_s": 1.0,
            "pace.routine.view_period_s": VIEW_PERIOD_S,
        }
    )


class TestSecondOpinion(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage("canopy_second_opinion_probe", [], ["chair"])
        cls.boxes = cls.stage.node.create_publisher(Observation3DArray, "/boxes", 5)
        cls.find = cls.stage.node.create_client(FindObjects, "/canopy/find_objects")
        cls.measured = [CASE]
        cls.stage.node.create_timer(0.25, cls.measure)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    @classmethod
    def measure(cls) -> None:
        message = Observation3DArray()
        message.header.frame_id = "map"
        message.header.stamp = cls.stage.node.get_clock().now().to_msg()
        for box in cls.measured:
            seen = Observation3D(label=box.label, score=0.9, has_box=True)
            centre, size = seen.box_pose, seen.box_size
            centre.position.x, centre.position.y, centre.position.z = box.centre
            centre.orientation.w = 1.0
            size.x, size.y, size.z = box.size
            message.observations.append(seen)
        cls.boxes.publish(message)

    def told(self, *kinds: str) -> list[ObjectEvent]:
        return [e for e in self.stage.events if e.label == CASE.label and e.kind in kinds]

    def test_what_the_detector_still_measures_outlasts_the_cameras_looks(self) -> None:
        self.assertTrue(self.stage.until(lambda: self.told("appeared")), "the case is not mapped")
        before = len(self.stage.requests)
        self.stage.play(LOOKS * VIEW_PERIOD_S)
        self.assertGreater(len(self.stage.requests), before + LOOKS, "the camera looked too little")
        self.assertEqual(self.told("missing", "removed"), [])
        reply = self.stage.call(self.find, FindObjects.Request(query=CASE.label))
        self.assertTrue(reply.found, reply.message)
        self.assertGreater(reply.objects[0].existence, 0.9)
        self.measured.clear()
        gone = self.stage.until(lambda: self.told("missing", "removed"))
        self.assertTrue(gone, "nothing measures it any more, and the camera sees past it")
