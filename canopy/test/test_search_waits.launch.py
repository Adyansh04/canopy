#!/usr/bin/env python3
"""A search plans by what the last look found, however long its detector takes; no simulator.

The scene's detector (camera_scene.py) keeps its answers back. A request for the next viewpoint of a
search for a mug waits for them and then goes for the mug they show; one of an exploration, which
plans by the map alone, does not. A detector that stays silent is waited for once.
"""

from __future__ import annotations

import os
import sys
import time
import unittest

import pytest
import rclpy

from canopy_msgs.srv import NextViewpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

MUG = scene.on_table("mug", 2.5, 2.8, (0.10, 0.10, 0.12))
TIMEOUT_S = 4.0


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(
        **{"world_dir": "", "look.timeout_s": TIMEOUT_S, "keyframe.period_s": 1.0}
    )


class TestSearchWaits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage("canopy_search_waits_probe", [scene.TABLE], ["table", "mug"])
        cls.next = cls.stage.node.create_client(NextViewpoint, "/canopy/next_viewpoint")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    def ask(self, strategy: str, target: str = "") -> rclpy.task.Future:
        return self.next.call_async(NextViewpoint.Request(strategy=strategy, target=target))

    def keep_back(self) -> None:
        """From here on the detector keeps its answers; returns once a frame waits for its own."""
        self.stage.held = []
        self.assertTrue(self.stage.until(lambda: self.stage.held), "no frame was asked for")

    def release(self) -> None:
        held, self.stage.held = self.stage.held or [], None
        for masks in held:
            self.stage.answer(masks)

    def test_a_search_waits_for_what_the_last_look_shows(self) -> None:
        self.assertTrue(self.next.wait_for_service(scene.TIMEOUT_S))
        appeared = lambda: any(e.label == "table" for e in self.stage.events)  # noqa: E731
        self.assertTrue(self.stage.until(appeared), "the table is not mapped")

        self.stage.show(MUG)
        self.keep_back()
        search = self.ask("target_search", "mug")
        self.stage.play(0.5 * TIMEOUT_S)
        self.assertFalse(search.done(), "it planned before the detector had answered")
        explore = self.ask("coverage")
        self.assertTrue(self.stage.until(explore.done, 5.0), "an exploration waited, too")
        self.release()
        self.assertTrue(self.stage.until(search.done, 5.0), "the answer set it free")
        plan = search.result()
        self.assertEqual(plan.kind, NextViewpoint.Response.KIND_VERIFY, plan.message)
        self.assertNotEqual(plan.target_id, "", plan.message)

        # The detector falls silent: one wait, then none.
        self.keep_back()
        for least_s, most_s in ((TIMEOUT_S - 0.5, TIMEOUT_S + 3.0), (0.0, 2.0)):
            asked = time.monotonic()
            search = self.ask("target_search", "mug")
            self.assertTrue(self.stage.until(search.done, most_s), f"no plan in {most_s} s")
            self.assertGreaterEqual(time.monotonic() - asked, least_s)
        self.release()

    def test_who_asks_again_gets_the_answer(self) -> None:
        self.assertTrue(self.next.wait_for_service(scene.TIMEOUT_S))
        self.stage.play(2.0)
        self.keep_back()
        first = self.ask("target_search", "mug")
        self.stage.play(0.5)
        second = self.ask("target_search", "mug")
        self.assertTrue(self.stage.until(first.done, 2.0))
        self.assertEqual(first.result().status, NextViewpoint.Response.STATUS_UNAVAILABLE)
        self.assertFalse(second.done())
        self.release()
        self.assertTrue(self.stage.until(second.done, 5.0))
        self.assertNotEqual(second.result().status, NextViewpoint.Response.STATUS_UNAVAILABLE)
