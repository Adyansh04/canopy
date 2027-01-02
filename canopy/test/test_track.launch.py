#!/usr/bin/env python3
"""canopy keeps a moving thing in sight on request; no simulator.

The node gets a room's map and a standing camera (camera_scene.py), and this test is its detector. A
cart rolls through the view while a task tracks it: canopy asks for the cart alone, frame after frame,
says where it is on ~/tracked, and maps nothing of it. A visitor half hidden, whose mask covers more
of the wall behind, stays where it is.
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import launch_testing
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped

from canopy_msgs.msg import InstanceMaskArray
from canopy_msgs.srv import Track

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy()


class TestTrack(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage("canopy_track_probe", [scene.TABLE], ["table"])
        cls.track = cls.stage.node.create_client(Track, "/canopy/track")
        cls.seen: list[PoseStamped] = []
        cls.stage.node.create_subscription(PoseStamped, "/canopy/tracked", cls.seen.append, 10)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    def roll(self, label: str, xs: list[float], y: float) -> list[float]:
        """Rolls a box of ``label`` through ``xs``, m; how far off it was tracked at each, m."""
        off = []
        for x in xs:
            box = scene.on_table(label, x, y, (0.2, 0.2, 0.2))
            self.stage.show(box)
            self.seen.clear()
            self.stage.play(0.6)
            if self.seen:
                at = self.seen[-1].pose.position
                off.append(math.hypot(at.x - x, at.y - y))
            self.stage.take_away(box)
        return off

    def test_1_a_moving_thing_is_followed_and_stays_off_the_map(self) -> None:
        self.assertTrue(
            self.stage.until(lambda: any(e.label == "table" for e in self.stage.events))
        )
        self.stage.requests.clear()
        answer = self.stage.call(self.track, Track.Request(target="cart", for_s=30.0))
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.label, "cart")
        off = self.roll("cart", [2.3, 2.4, 2.5, 2.6, 2.7], 3.0)
        self.assertGreaterEqual(len(off), 4)
        self.assertLess(max(off), 0.3, off)
        asked = [request for request in self.stage.requests if request.only_also]
        self.assertGreater(len(asked), 5)
        self.assertTrue(all(list(r.also) == ["cart"] and r.urgent for r in asked))
        self.assertNotIn("cart", [event.label for event in self.stage.events])

    def test_2_it_ends_when_told_or_when_its_time_is_over(self) -> None:
        self.assertTrue(self.stage.call(self.track, Track.Request()).success)
        self.assertEqual(self.roll("cart", [2.5], 3.0), [])
        self.assertTrue(
            self.stage.call(self.track, Track.Request(target="cart", for_s=0.5)).success
        )
        self.stage.play(1.0)
        self.assertEqual(self.roll("cart", [2.5], 3.0), [])

    def test_3_an_answer_that_comes_too_late_is_no_frame_for_the_map(self) -> None:
        cart = scene.on_table("cart", 2.5, 3.0, (0.2, 0.2, 0.2))
        self.assertTrue(
            self.stage.call(self.track, Track.Request(target="cart", for_s=30.0)).success
        )
        self.stage.held = []
        self.stage.show(cart)
        self.stage.play(3.5)  # One request each track.answer_s, 1 s.
        late, self.stage.held = self.stage.held, None
        self.assertTrue(self.stage.call(self.track, Track.Request()).success)
        self.assertGreaterEqual(
            sum(any(mask.label == "cart" for mask in one.instances) for one in late), 2
        )
        for masks in late:
            self.stage.answer(masks)
        self.stage.play(1.5)
        self.stage.take_away(cart)
        self.assertNotIn("cart", [event.label for event in self.stage.events])

    def test_4_a_mask_mostly_over_the_wall_behind_moves_it_nowhere(self) -> None:
        walker = scene.Box("visitor", (2.4, 3.0, 0.85), (0.3, 0.3, 1.7))
        self.stage.show(walker)
        self.assertTrue(
            self.stage.call(self.track, Track.Request(target="visitor", for_s=30.0)).success
        )
        self.seen.clear()
        self.assertTrue(self.stage.until(lambda: len(self.seen) > 2), "it is not followed")
        # A door frame hides most of it: its mask keeps its left edge, and takes in the wall there.
        whole = self.stage.answer

        def half_hidden(masks: InstanceMaskArray) -> None:
            for mask in masks.instances:
                wider = np.full((mask.roi.height, 28), 255, np.uint8)
                mask.roi.x_offset -= 18
                mask.roi.width = wider.shape[1]
                mask.data = wider.tobytes()
            whole(masks)

        self.stage.answer = half_hidden
        self.stage.play(0.5)
        self.seen.clear()
        self.stage.play(3.0)
        self.stage.answer = whole
        self.stage.take_away(walker)
        self.assertGreater(len(self.seen), 3)
        off = [math.hypot(at.pose.position.x - 2.4, at.pose.position.y - 3.0) for at in self.seen]
        self.assertLess(max(off), 0.4, off)

    def test_5_what_it_cannot_do_it_says(self) -> None:
        answer = self.stage.call(self.track, Track.Request(target="cart", robot="tiago"))
        self.assertFalse(answer.success)
        self.assertIn("tiago", answer.message)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_canopy_exits_cleanly(self, proc_info) -> None:
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15], process="world_model"
        )
