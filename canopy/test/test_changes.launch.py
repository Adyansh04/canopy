#!/usr/bin/env python3
"""What a running canopy reports as changed, with pictures, and what a person's word does; no
simulator.

The node gets a room's map and a camera standing at a table (camera_scene.py), whose detector this
test is.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import launch_testing
import pytest
import rclpy

from canopy_msgs.srv import ChangeReport, FindObjects, GetView, JudgeChange

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

MUG = scene.on_table("mug", 2.4, 2.8, (0.10, 0.10, 0.12))
BOWL = scene.on_table("bowl", 2.5, 3.3, (0.16, 0.16, 0.10))
VASE = scene.on_table("vase", 2.4, 3.05, (0.10, 0.10, 0.25))


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(
        **{
            "world_dir": tempfile.mkdtemp(prefix="canopy_changes_"),
            # Every look is a picture: the test takes seconds.
            "views.period_s": 0.5,
        }
    )


class TestChanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage(
            "canopy_changes_probe", [scene.TABLE, MUG, BOWL], ["table", "mug", "bowl", "vase"]
        )
        node = cls.stage.node
        cls.report = node.create_client(ChangeReport, "/canopy/change_report")
        cls.judge = node.create_client(JudgeChange, "/canopy/judge_change")
        cls.view = node.create_client(GetView, "/canopy/get_view")
        cls.find = node.create_client(FindObjects, "/canopy/find_objects")
        cls.before = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    def changes(self, **asked) -> dict[str, object]:
        """The changes since the mug was taken away, by the object's label."""
        answer = self.stage.call(self.report, ChangeReport.Request(since=self.before, **asked))
        self.assertTrue(answer.success, answer.message)
        return {change.object.label: change for change in answer.changes}

    def test_1_what_was_taken_away_and_put_there_is_told_with_pictures(self) -> None:
        self.assertTrue(
            self.stage.until(lambda: {"mug", "bowl"} <= {e.label for e in self.stage.events})
        )
        self.stage.play(2.0)
        type(self).before = self.stage.node.get_clock().now().to_msg()
        self.stage.take_away(MUG)
        self.stage.show(VASE)
        self.assertTrue(self.stage.until(lambda: {"mug", "vase"} <= set(self.changes())))
        self.assertTrue(self.stage.until(lambda: self.changes()["mug"].kind == "missing"))
        told = self.changes(pictures=True)
        self.assertEqual(set(told), {"mug", "vase"})
        self.assertEqual(told["vase"].kind, "new")
        gone = told["mug"]
        self.assertGreater(gone.belief, 0.5)
        self.assertNotEqual(gone.before.id, gone.after.id)
        self.assertLess(gone.before.stamp.sec, gone.after.stamp.sec + 1)
        for view, roi in ((gone.before, gone.before_roi), (gone.after, gone.after_roi)):
            self.assertGreater(roi.width, 5)
            shown = self.stage.call(self.view, GetView.Request(view_id=view.id))
            self.assertEqual(bytes(shown.image.data[:2]), b"\xff\xd8")

    def test_2_a_room_is_counted_and_another_refused(self) -> None:
        answer = self.stage.call(self.report, ChangeReport.Request(since=self.before))
        self.assertEqual((list(answer.things), list(answer.checked)), ([4], [4]))
        self.assertEqual(answer.message, "1 missing, 1 new")
        room = answer.room_ids[0]
        self.assertEqual(len(self.changes(room=room)), 2)
        refused = self.stage.call(self.report, ChangeReport.Request(room="attic"))
        self.assertFalse(refused.success)

    def test_3_a_persons_word_counts(self) -> None:
        mug, vase = (self.changes()[label].object.id for label in ("mug", "vase"))
        word = JudgeChange.Request(object_id=mug, kind="missing", right=False, said_by="Ana")
        answer = self.stage.call(self.judge, word)
        self.assertTrue(answer.success, answer.message)
        self.assertIn(mug, [event.id for event in self.stage.events if event.detail == "Ana"])
        for wrong in (
            JudgeChange.Request(object_id=mug, kind="stolen"),
            JudgeChange.Request(object_id="O999", kind="missing"),
            JudgeChange.Request(object_id=mug, kind="moved", right=False),
            JudgeChange.Request(object_id=mug, kind="moved", right=True),
            JudgeChange.Request(object_id=vase, kind="new", right=False, same_as="O999"),
        ):
            refused = self.stage.call(self.judge, wrong)
            self.assertFalse(refused.success)
            self.assertNotEqual(refused.message, "")
        # The new thing is the missing one, moved; then there is no such thing at all.
        word = JudgeChange.Request(object_id=vase, kind="new", same_as=mug, said_by="Ana")
        answer = self.stage.call(self.judge, word)
        self.assertTrue(answer.success, answer.message)
        found = self.stage.call(self.find, FindObjects.Request(query=mug))
        self.assertEqual([item.id for item in found.objects], [mug])
        word = JudgeChange.Request(object_id=mug, kind="new", right=False, said_by="Ana")
        self.assertTrue(self.stage.call(self.judge, word).success)
        found = self.stage.call(self.find, FindObjects.Request(query="vase"))
        self.assertEqual(list(found.objects), [])


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_canopy_exits_cleanly(self, proc_info) -> None:
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15], process="world_model"
        )
