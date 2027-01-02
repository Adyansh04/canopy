#!/usr/bin/env python3
"""A shadow on a wall is nobody, neither passing nor tracked; no simulator.

The detector (camera_scene.py) takes the shadow on the wall for a person. Somebody who stands before
that wall is one.
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import pytest
import rclpy
from geometry_msgs.msg import PoseStamped

from canopy_msgs.msg import PasserArray
from canopy_msgs.srv import Track

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

SHADOW = scene.Box("person", (scene.WALL_X - 0.005, 3.0, 0.6), (0.01, 0.6, 1.0))
SOMEBODY = scene.Box("person", (4.5, 3.0, 0.6), (0.3, 0.6, 1.2))


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(**{"keyframe.period_s": 0.5, "passing.forget_s": 2.0})


class TestShadow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage("canopy_shadow_probe", [scene.TABLE], ["table"])
        node = cls.stage.node
        cls.track = node.create_client(Track, "/canopy/track")
        cls.passing: list[PasserArray] = []
        cls.tracked: list[PoseStamped] = []
        node.create_subscription(PasserArray, "/canopy/passing", cls.passing.append, 10)
        node.create_subscription(PoseStamped, "/canopy/tracked", cls.tracked.append, 10)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    def test_1_a_shadow_is_nobody(self) -> None:
        appeared = lambda: any(e.label == "table" for e in self.stage.events)  # noqa: E731
        self.assertTrue(self.stage.until(appeared), "the table is not mapped")
        self.stage.show(SHADOW)
        answer = self.stage.call(self.track, Track.Request(target="person", for_s=30.0))
        self.assertTrue(answer.success, answer.message)
        self.stage.requests.clear()
        self.stage.play(3.0)
        self.assertTrue(any(request.only_also for request in self.stage.requests))
        self.assertEqual([(t.pose.position.x, t.pose.position.y) for t in self.tracked], [])
        self.assertTrue(self.stage.call(self.track, Track.Request()).success)
        self.stage.play(3.0)
        self.assertEqual([p for said in self.passing for p in said.passers], [])

    def test_2_who_stands_before_the_wall_is_somebody(self) -> None:
        self.stage.show(SOMEBODY)
        self.assertTrue(self.stage.until(lambda: self.passing and self.passing[-1].passers))
        request = Track.Request(target="person", for_s=30.0)
        self.assertTrue(self.stage.call(self.track, request).success)
        self.assertTrue(self.stage.until(lambda: self.tracked, 5.0))
        at = self.tracked[-1].pose.position
        self.assertLess(math.hypot(at.x - 4.35, at.y - 3.0), 0.3)
