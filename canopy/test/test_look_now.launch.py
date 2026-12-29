#!/usr/bin/env python3
"""canopy at the routine pace and on request; no simulator.

The node gets a room's map and a camera standing at a table (camera_scene.py), and this test is its
detector: it answers each keyframe asked for. At the routine pace a table nothing changes on is
left alone, a mug put on it is confirmed within one look at it, and ~/look_now takes in at once what
a task asks for, words of its own included, on disk too, or says why it could not.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest

import launch_testing
import pytest
import rclpy
import yaml

from canopy_msgs.msg import ObjectEvent
from canopy_msgs.srv import LookNow, SetPace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

WORLD_DIR = tempfile.mkdtemp(prefix="canopy_look_now_")
VIEW_PERIOD_S = 6.0
MUG = scene.on_table("mug", 2.5, 2.8, (0.10, 0.10, 0.12))
ROBOT_TOY = scene.on_table("toy robot", 2.5, 3.3, (0.10, 0.10, 0.16))


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(
        **{
            "world_dir": WORLD_DIR,
            "pace.routine.frame_gap_s": 3.0,
            "pace.routine.view_period_s": VIEW_PERIOD_S,
        }
    )


class TestLookNow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage("canopy_look_now_probe", [scene.TABLE], ["table", "mug"])
        cls.look = cls.stage.node.create_client(LookNow, "/canopy/look_now")
        cls.pace = cls.stage.node.create_client(SetPace, "/canopy/set_pace")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    def appeared(self, label: str) -> list[ObjectEvent]:
        return [e for e in self.stage.events if e.kind == "appeared" and e.label == label]

    def test_1_at_the_routine_pace_a_table_nothing_changes_on_is_left_alone(self) -> None:
        self.assertTrue(self.stage.until(lambda: self.appeared("table")))
        answer = self.stage.call(self.pace, SetPace.Request(pace="routine"))
        self.assertTrue(answer.success, answer.message)
        self.assertIn("routine", answer.message)
        self.stage.play(1.5)
        self.stage.requests.clear()
        self.stage.looked.clear()
        self.stage.play(2 * VIEW_PERIOD_S)
        # A frame a period, where exploring takes one each 5 s and a second look costs more.
        self.assertLessEqual(len(self.stage.requests), 2)
        self.assertGreaterEqual(len(self.stage.requests), 1)
        self.assertFalse(any(request.urgent for request in self.stage.requests))
        # Whoever turns the robot to look hears of each view as it is kept.
        kept = [request.image.header.stamp for request in self.stage.requests]
        looked = [header.stamp for header in self.stage.looked]
        self.assertEqual(len(looked), len(kept))
        for heard, stamp in zip(looked, kept, strict=True):
            self.assertEqual(
                (heard.sec, heard.nanosec // 10**6), (stamp.sec, stamp.nanosec // 10**6)
            )

    def test_2_what_is_new_is_confirmed_in_the_look_that_finds_it(self) -> None:
        self.stage.requests.clear()
        self.stage.show(MUG)
        self.assertTrue(self.stage.until(lambda: self.appeared("mug"), 2 * VIEW_PERIOD_S))
        # Two sightings confirm it, and the second does not wait for the view to be due again.
        self.assertLessEqual(len(self.stage.requests), 4)
        stamps = [
            r.image.header.stamp.sec + 1e-9 * r.image.header.stamp.nanosec
            for r in self.stage.requests
        ]
        self.assertLess(stamps[-1] - stamps[-2], 3.0, stamps)

    def test_3_a_look_asked_for_finds_a_tasks_words_and_writes_them_to_disk(self) -> None:
        self.stage.show(ROBOT_TOY)
        self.stage.requests.clear()
        started = time.monotonic()
        answer = self.stage.call(self.look, LookNow.Request(also=["toy robot"]))
        self.assertTrue(answer.success, answer.message)
        self.assertLess(time.monotonic() - started, 6.0)
        self.assertTrue(all(request.urgent for request in self.stage.requests[-2:]))
        self.assertIn("toy robot", self.stage.requests[-1].also)

        seen = {thing.label: thing for thing in answer.objects}
        self.assertEqual(set(seen), {"table", "mug", "toy robot"})
        self.assertEqual(seen["toy robot"].support_id, seen["table"].id)
        self.assertEqual([e.label for e in answer.events if e.kind == "appeared"], ["toy robot"])

        with open(os.path.join(WORLD_DIR, "world.yaml")) as stream:
            world = yaml.safe_load(stream)
        self.assertIn("toy robot", [thing["label"] for thing in world["objects"]])
        self.assertEqual(world["words"], ["toy robot"])
        with open(os.path.join(WORLD_DIR, "scene_graph.json")) as stream:
            graph = {thing["label"]: thing for thing in json.load(stream)["objects"]}
        self.assertEqual(
            graph["toy robot"]["relations"], [{"relation": "on", "object": seen["table"].id}]
        )

    def test_4_the_words_that_found_something_are_looked_for_from_then_on(self) -> None:
        self.stage.requests.clear()
        answer = self.stage.call(self.look, LookNow.Request(cameras=["head"], save=False))
        self.assertTrue(answer.success, answer.message)
        self.assertIn("toy robot", self.stage.requests[-1].also)
        self.assertEqual(list(answer.events), [])

    def test_5_what_is_gone_is_looked_at_until_it_is_settled(self) -> None:
        self.stage.take_away(MUG)
        self.stage.requests.clear()
        answer = self.stage.call(self.look, LookNow.Request(save=False))
        self.assertTrue(answer.success, answer.message)
        self.assertNotIn("mug", [thing.label for thing in answer.objects])
        # Seen a moment ago, it takes more looks than two to be given up.
        self.assertIn("removed", [event.kind for event in answer.events if event.label == "mug"])
        self.assertGreater(len(self.stage.requests), 2)

    def test_6_a_look_that_cannot_be_had_says_why(self) -> None:
        answer = self.stage.call(self.look, LookNow.Request(cameras=["wrist"]))
        self.assertFalse(answer.success)
        self.assertIn("head", answer.message)

        self.stage.speed = 0.5
        self.stage.play(1.0)
        answer = self.stage.call(self.look, LookNow.Request(timeout_s=3.0))
        self.assertFalse(answer.success)
        self.assertIn("stand still", answer.message)
        self.stage.speed = 0.0

    def test_7_an_unknown_pace_is_refused_and_auto_lets_canopy_pick(self) -> None:
        self.assertFalse(self.stage.call(self.pace, SetPace.Request(pace="fast")).success)
        answer = self.stage.call(self.pace, SetPace.Request(pace=SetPace.Request.AUTO))
        self.assertTrue(answer.success)
        # Nobody has explored this world: until someone has, it is watched closely.
        self.assertIn("explore", answer.message)

    def test_8_a_detector_that_reads_the_camera_itself_answers_a_look_as_soon(self) -> None:
        self.assertTrue(self.stage.call(self.pace, SetPace.Request(pace="routine")).success)
        self.stage.streams = True
        self.stage.play(1.5)  # The view is taken once, and not due again for a while.
        answer = self.stage.call(self.look, LookNow.Request(save=False, timeout_s=3.0))
        self.assertTrue(answer.success, answer.message)
        self.assertNotIn("time ran out", answer.message)
        self.assertIn("table", [thing.label for thing in answer.objects])


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_canopy_exits_cleanly(self, proc_info) -> None:
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15], process="world_model"
        )
