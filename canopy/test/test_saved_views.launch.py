#!/usr/bin/env python3
"""The pictures a running canopy keeps: searched, shown and forgotten; no simulator.

The node gets a room's map and a camera standing at a table (camera_scene.py), whose detector this
test is, and a segmenter that reads old pictures, which it is too. A can on the table is on no
detector's list: only the picture has it, until the live detector is asked for it.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import launch_testing
import pytest
import rclpy

from canopy_msgs.srv import FindObjects, ForgetViews, GetView, LookNow, SearchViews, Segment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

WORLD_DIR = tempfile.mkdtemp(prefix="canopy_views_")
VIEWS = Path(WORLD_DIR) / "views"
MUG = scene.on_table("mug", 2.4, 2.8, (0.10, 0.10, 0.12))
CAN = scene.on_table("paint can", 2.5, 3.3, (0.12, 0.12, 0.14))


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(
        **{"world_dir": WORLD_DIR, "views.segmenter": "/old_pictures/segment"}
    )


class TestSavedViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage("canopy_views_probe", [scene.TABLE, MUG, CAN], ["table", "mug"])
        node = cls.stage.node
        # What stood there when the picture was taken, which is not what stands there later.
        cls.then = [scene.TABLE, MUG, CAN]
        node.create_service(Segment, "/old_pictures/segment", cls.segment)
        cls.search = node.create_client(SearchViews, "/canopy/search_views")
        cls.view = node.create_client(GetView, "/canopy/get_view")
        cls.forget = node.create_client(ForgetViews, "/canopy/forget_views")
        cls.find = node.create_client(FindObjects, "/canopy/find_objects")
        cls.look = node.create_client(LookNow, "/canopy/look_now")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    @classmethod
    def segment(cls, request: Segment.Request, response: Segment.Response) -> Segment.Response:
        _, shown = scene.render(cls.then)
        response.success = request.image.height > 0
        response.masks = scene.masks_of(cls.then, shown, [request.prompt], request.image)
        return response

    def searched(self, query: str) -> SearchViews.Response:
        return self.stage.call(self.search, SearchViews.Request(query=query))

    def test_1_a_look_from_standstill_is_kept(self) -> None:
        self.assertTrue(self.stage.until(lambda: "mug" in [e.label for e in self.stage.events]))
        self.assertTrue(self.stage.until(lambda: any(VIEWS.glob("*.jpg"))))
        self.assertEqual(len(list(VIEWS.glob("*.jpg"))), len(list(VIEWS.glob("*.png"))))

    def test_2_what_no_detector_was_asked_for_is_found_in_it(self) -> None:
        answer = self.searched("paint can")
        self.assertTrue(answer.success, answer.message)
        self.assertGreaterEqual(answer.views_searched, 1)
        (can,) = answer.finds
        self.assertAlmostEqual(can.position.x, 2.5, delta=0.1)
        self.assertAlmostEqual(can.position.y, 3.3, delta=0.1)
        self.assertEqual(can.object_id, "")
        (table,) = self.stage.call(self.find, FindObjects.Request(query="table")).objects
        self.assertEqual(can.support_id, table.id)
        self.assertGreater(can.roi.width, 5)
        # On no list of objects, but a place to look at.
        found = self.stage.call(self.find, FindObjects.Request(query="paint can"))
        self.assertFalse(found.found)
        (place,) = found.told
        self.assertEqual((place.why, place.detail), ("seen_then", can.view.id))
        self.assertEqual(place.support_id, table.id)

    def test_3_what_the_map_has_is_named_and_what_none_shows_is_said(self) -> None:
        (mug,) = self.stage.call(self.find, FindObjects.Request(query="mug")).objects
        (seen,) = self.searched("mug").finds
        self.assertEqual(seen.object_id, mug.id)
        nothing = self.searched("unicorn")
        self.assertTrue(nothing.success)
        self.assertEqual(nothing.finds, [])
        self.assertIn("no 'unicorn'", nothing.message)
        refused = self.stage.call(self.search, SearchViews.Request(query="mug", room="attic"))
        self.assertFalse(refused.success)

    def test_4_a_picture_can_be_shown(self) -> None:
        (mug,) = self.stage.call(self.find, FindObjects.Request(query="mug")).objects
        shown = self.stage.call(self.view, GetView.Request(object_id=mug.id))
        self.assertTrue(shown.success, shown.message)
        self.assertEqual(bytes(shown.image.data[:2]), b"\xff\xd8")
        self.assertGreater(shown.roi.width, 5)
        again = self.stage.call(self.view, GetView.Request(view_id=shown.view.id))
        self.assertEqual(again.image.data, shown.image.data)
        self.assertFalse(self.stage.call(self.view, GetView.Request(view_id="../map")).success)

    def test_5_a_close_look_confirms_it(self) -> None:
        self.stage.requests.clear()
        self.stage.call(self.look, LookNow.Request())
        asked = {word for request in self.stage.requests for word in request.also}
        self.assertIn("paint can", asked)
        found = self.stage.call(self.find, FindObjects.Request(query="paint can"))
        self.assertTrue(found.found)
        self.assertEqual(found.told, [])

    def test_6_forgotten_nothing_is_left(self) -> None:
        refused = self.stage.call(self.forget, ForgetViews.Request())
        self.assertFalse(refused.success)
        (mug,) = self.stage.call(self.find, FindObjects.Request(query="mug")).objects
        answer = self.stage.call(self.forget, ForgetViews.Request(room=mug.room_id))
        self.assertTrue(answer.success, answer.message)
        self.assertGreaterEqual(answer.views, 1)
        self.assertEqual([path.name for path in VIEWS.iterdir()], ["views.csv"])
        self.assertEqual(list(Path(WORLD_DIR).glob("crops/*.jpg")), [])
        self.assertFalse(self.stage.call(self.view, GetView.Request(object_id=mug.id)).success)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_canopy_exits_cleanly(self, proc_info) -> None:
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15], process="world_model"
        )
