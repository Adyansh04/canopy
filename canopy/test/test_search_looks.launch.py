#!/usr/bin/env python3
"""A look that decides something takes new pictures, however lately the camera gave that view: a
search as many as it needs, however short the robot waits before it asks on, and a second look of
the camera pass one; no simulator.

The robot never moves and its camera gives a view once (`keyframe.period_s` outlasts the test): a mug
seen once stays a glimpse unless the search's look at it takes pictures of its own.
"""

from __future__ import annotations

import os
import sys
import unittest

import pytest
import rclpy
from rclpy.time import Time

from canopy_msgs.srv import FindObjects, NextViewpoint, ReportViewpoint, TellPlace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

MUG = scene.on_table("mug", 2.5, 2.8, (0.10, 0.10, 0.12))
VASE = scene.on_table("vase", 2.5, 3.3, (0.12, 0.12, 0.25))
SIGHTINGS = 7
Response = NextViewpoint.Response


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(
        **{"world_dir": "", "keyframe.period_s": 300.0, "objects.min_observations": SIGHTINGS}
    )


class TestSearchLooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        words = ["table", "mug", "vase"]
        cls.stage = scene.Stage("canopy_search_looks_probe", [scene.TABLE, MUG, VASE], words)
        cls.next = cls.stage.node.create_client(NextViewpoint, "/canopy/next_viewpoint")
        cls.report = cls.stage.node.create_client(ReportViewpoint, "/canopy/report_viewpoint")
        cls.find = cls.stage.node.create_client(FindObjects, "/canopy/find_objects")
        cls.tell = cls.stage.node.create_client(TellPlace, "/canopy/tell_place")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    def search(self, target: str) -> Response:
        request = NextViewpoint.Request(strategy="target_search", target=target)
        return self.stage.call(self.next, request)

    def test_0_a_second_look_takes_a_picture(self) -> None:
        self.assertTrue(self.stage.until(lambda: self.stage.requests), "no first picture")
        self.stage.play(3.0)
        self.assertEqual(len(self.stage.requests), 1)
        look = self.stage.call(self.next, NextViewpoint.Request(strategy="coverage"))
        self.assertEqual(look.kind, Response.KIND_VERIFY, look.message)
        self.stage.play(3.0)
        self.assertEqual(len(self.stage.requests), 2)

    def test_1_two_pictures_without_it_end_a_look(self) -> None:
        given = len(self.stage.requests)
        self.assertEqual(self.stage.events, [], "glimpses, all of them")
        self.stage.take_away(VASE)
        look = self.search("vase")
        self.assertEqual(look.kind, Response.KIND_VERIFY, look.message)
        on = self.search("vase")
        self.assertNotEqual(on.status, Response.STATUS_DONE, on.message)
        self.assertNotIn("glimpse", on.message)
        self.assertEqual(len(self.stage.requests) - given, 2)

    def test_2_a_glimpse_is_looked_at_until_it_is_settled(self) -> None:
        # Pictures of before the look come in after it is planned: they do not count for it.
        given = len(self.stage.requests)
        self.stage.late_s = 0.5
        self.stage.play(1.0)
        asked = self.stage.node.get_clock().now()
        look = self.search("mug")
        self.assertEqual(look.kind, Response.KIND_VERIFY, look.message)
        found = self.search("mug")
        self.assertEqual(found.status, Response.STATUS_DONE, found.message)
        self.assertIn("found mug", found.message)
        taken = self.stage.requests[given:]
        self.assertEqual(given + len(taken), SIGHTINGS, "as many as it takes, and no more")
        for request in taken:
            self.assertGreater(Time.from_msg(request.image.header.stamp), asked)
            self.assertTrue(request.urgent, "the search waits for it")

    def test_3_finding_the_mug_leaves_the_word_of_another(self) -> None:
        table = self.stage.call(self.find, FindObjects.Request(query="table")).objects[0]
        word = TellPlace.Request(words="mug", support_id=table.id, another=True)
        self.assertTrue(self.stage.call(self.tell, word).success)
        # The robot gets to none of the viewpoints: with nowhere left, the mug it knows is the find.
        found = self.search("mug")
        for _ in range(20):
            if found.status == Response.STATUS_DONE:
                break
            missed = ReportViewpoint.Request(viewpoint_id=found.viewpoint_id, reached=False)
            self.stage.call(self.report, missed)
            found = self.search("mug")
        self.assertIn("found mug", found.message)
        answer = self.stage.call(self.find, FindObjects.Request(query="mug"))
        self.assertEqual([place.support_id for place in answer.told], [table.id])
