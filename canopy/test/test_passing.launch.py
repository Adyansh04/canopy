#!/usr/bin/env python3
"""Somebody walks through canopy's view and leaves nothing behind; no simulator.

The node gets a room's map and a camera standing at a table (camera_scene.py), whose detector this
test is. Somebody stands beside the table, then between the camera and the mug on it, and goes.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import launch_testing
import numpy as np
import pytest
import rclpy
from std_srvs.srv import Trigger

from canopy_msgs.msg import PasserArray, WorldObject
from canopy_msgs.srv import FindObjects, SetPace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

WORLD_DIR = tempfile.mkdtemp(prefix="canopy_passing_")
VIEWS = Path(WORLD_DIR) / "views"
MUG = scene.on_table("mug", 2.4, 2.7, (0.10, 0.10, 0.12))
SIZE = (0.3, 0.5, 1.7)
BESIDE = scene.Box("person", (2.2, 4.1, 0.85), SIZE)
IN_FRONT = scene.Box("person", (1.9, 2.75, 0.85), SIZE)
FORGET_S = 2.0


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(
        **{"world_dir": WORLD_DIR, "keyframe.period_s": 0.5, "passing.forget_s": FORGET_S}
    )


class TestPassing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        # Nobody named people to the detector: canopy asks for them itself.
        cls.stage = scene.Stage(
            "canopy_passing_probe", [scene.TABLE, MUG, BESIDE], ["table", "mug"]
        )
        # A chequered picture: what is blurred in it has no squares left.
        rows, columns = np.indices((scene.HEIGHT, scene.WIDTH)) // 4
        cls.stage.grey = np.where((rows + columns) % 2 == 0, 30, 220)
        node = cls.stage.node
        cls.passing: list[PasserArray] = []
        node.create_subscription(PasserArray, "/canopy/passing", cls.passing.append, 10)
        cls.find = node.create_client(FindObjects, "/canopy/find_objects")
        cls.save = node.create_client(Trigger, "/canopy/save")
        cls.set_pace = node.create_client(SetPace, "/canopy/set_pace")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    def mug(self) -> WorldObject:
        (mug,) = self.stage.call(self.find, FindObjects.Request(query="mug")).objects
        return mug

    def test_1_somebody_is_a_place_not_a_thing(self) -> None:
        self.assertTrue(self.stage.until(lambda: "mug" in [e.label for e in self.stage.events]))
        self.assertTrue(self.stage.until(lambda: self.passing and self.passing[-1].passers))
        self.assertIn("person", self.stage.requests[-1].also)
        (somebody,) = self.passing[-1].passers
        self.assertEqual(somebody.label, "person")
        # The camera sees the near side of them.
        off = math.hypot(somebody.position.x - 2.05, somebody.position.y - 4.1)
        self.assertLess(off, 0.3)
        answer = self.stage.call(self.find, FindObjects.Request(query="person"))
        self.assertEqual((answer.found, list(answer.objects)), (False, []))
        self.assertIn("on no map; seen: one at (2.", answer.message)

    def test_1_who_stands_there_stays_in_sight_at_the_routine_pace(self) -> None:
        routine = SetPace.Request(pace=SetPace.Request.ROUTINE, for_s=60.0)
        self.assertTrue(self.stage.call(self.set_pace, routine).success)
        self.passing.clear()
        self.stage.play(3.0 * FORGET_S)
        self.assertGreater(len(self.passing), 3)
        self.assertTrue(all(said.passers for said in self.passing))
        auto = SetPace.Request(pace=SetPace.Request.AUTO)
        self.assertTrue(self.stage.call(self.set_pace, auto).success)

    def test_2_the_picture_kept_of_the_room_shows_nobody(self) -> None:
        self.assertTrue(self.stage.until(lambda: any(VIEWS.glob("*.jpg"))))
        (path, *_) = VIEWS.glob("*.jpg")
        picture = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(float)
        _, shown = scene.render([scene.TABLE, MUG, BESIDE])
        steps = np.abs(np.diff(picture, axis=1))
        somebody = shown[:, 1:] == 2
        self.assertGreater(somebody.sum(), 500)
        self.assertLess(steps[somebody].mean(), 5.0)
        self.assertGreater(steps[~somebody].mean(), 20.0)
        depth = cv2.imread(str(path.with_suffix(".png")), cv2.IMREAD_UNCHANGED)
        self.assertEqual(int(depth[shown == 2].max()), 0)

    def test_3_what_somebody_hides_is_not_gone(self) -> None:
        known = self.mug()
        self.stage.show(IN_FRONT)
        self.stage.take_away(BESIDE)
        self.stage.requests.clear()
        self.assertTrue(self.stage.until(lambda: len(self.stage.requests) > 8))
        mug = self.mug()
        self.assertEqual((mug.id, mug.state), (known.id, WorldObject.STATE_ACTIVE))

    def test_4_they_go_and_leave_nothing_behind(self) -> None:
        self.stage.take_away(IN_FRONT)
        self.assertTrue(self.stage.until(lambda: not self.passing[-1].passers, FORGET_S + 3.0))
        self.assertNotIn("person", [event.label for event in self.stage.events])
        answer = self.stage.call(self.find, FindObjects.Request(query="person"))
        self.assertRegex(answer.message, r"none was in sight when a camera last looked, \d s ago")
        self.assertTrue(self.stage.call(self.save, Trigger.Request()).success)
        written = [path for path in Path(WORLD_DIR).rglob("*") if path.is_file()]
        self.assertGreater(len(written), 3)
        for path in written:
            self.assertNotIn(b"person", path.read_bytes(), path.name)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_canopy_exits_cleanly(self, proc_info) -> None:
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15], process="world_model"
        )
