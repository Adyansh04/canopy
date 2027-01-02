#!/usr/bin/env python3
"""What a robot reports it did to objects, told to a running canopy; no simulator.

The node gets a room's map and a camera standing at a table (camera_scene.py), whose detector and
whose robot's hand this test is. A mug that is picked leaves the map and goes with the hand, whose
picture in the camera is neither a new object nor, as an arm, one at all. Put down elsewhere it is
the same mug, and a thing canopy never knew joins the world where it is put down. A person's word for
where something is names a place to look, until the next sighting.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import launch_testing
import pytest
import rclpy

from canopy_msgs.msg import WorldObject
from canopy_msgs.srv import FindObjects, GetApproachPose, LookNow, ReportHandling, TellPlace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_scene as scene  # noqa: E402

WORLD_DIR = tempfile.mkdtemp(prefix="canopy_handling_")
HAND, WRIST = "left_palm", "left_wrist"
MUG_SIZE = (0.10, 0.10, 0.12)
MUG = scene.on_table("mug", 2.4, 2.8, MUG_SIZE)
AT_REST = (1.2, 2.2, 0.9)  # Beside the robot, out of the camera's view.


@pytest.mark.launch_test
def generate_test_description():
    return scene.launch_canopy(**{"world_dir": WORLD_DIR, "self_frames": [WRIST]})


class TestHandling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.stage = scene.Stage("canopy_handling_probe", [scene.TABLE, MUG], ["table", "mug"])
        cls.move_hand(AT_REST)
        node = cls.stage.node
        cls.look = node.create_client(LookNow, "/canopy/look_now")
        cls.report = node.create_client(ReportHandling, "/canopy/report_handling")
        cls.find = node.create_client(FindObjects, "/canopy/find_objects")
        cls.approach = node.create_client(GetApproachPose, "/canopy/get_approach_pose")
        cls.tell = node.create_client(TellPlace, "/canopy/tell_place")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stage.node.destroy_node()
        rclpy.shutdown()

    @classmethod
    def move_hand(cls, at: tuple[float, float, float]) -> None:
        cls.stage.body = {HAND: at, WRIST: (at[0] - 0.15, at[1], at[2])}
        cls.stage.play(0.5)

    def found(self, query: str) -> list[WorldObject]:
        return list(self.stage.call(self.find, FindObjects.Request(query=query)).objects)

    def kinds(self, object_id: str) -> list[str]:
        return [event.kind for event in self.stage.events if event.id == object_id]

    def test_1_what_a_hand_takes_leaves_the_map_and_goes_with_it(self) -> None:
        self.assertTrue(self.stage.until(lambda: "mug" in [e.label for e in self.stage.events]))
        (mug,) = self.found("mug")
        type(self).mug_id = mug.id
        self.stage.take_away(MUG)
        self.move_hand((2.4, 2.8, 0.95))
        # The task has a name of its own for it, and no id of canopy's.
        answer = self.stage.call(
            self.report,
            ReportHandling.Request(
                action="picked", hand_frame=HAND, object_id="mug_4", words="red mug"
            ),
        )
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.object_id, mug.id)
        (held,) = self.found("mug")
        self.assertEqual((held.id, held.held_by, held.label), (mug.id, "robot", "mug"))
        self.assertEqual(held.support_id, "")
        walk = self.stage.call(self.approach, GetApproachPose.Request(target="mug"))
        self.assertFalse(walk.success)
        self.assertIn("hand", walk.message)

    def test_2_neither_the_hand_nor_the_arm_in_view_is_an_object(self) -> None:
        self.move_hand((2.3, 3.0, 1.0))
        in_hand = scene.Box("mug", (2.3, 3.0, 1.0), MUG_SIZE)
        # The wrist is in the arm's mask, and 15 cm off those of its outer parts.
        arm = scene.Box("toy robot", (2.16, 3.0, 1.0), (0.04, 0.6, 0.08), ("stick",) * 4)
        self.stage.show(in_hand, arm)
        answer = self.stage.call(self.look, LookNow.Request(also=["toy robot", "stick"]))
        self.assertTrue(answer.success, answer.message)
        self.assertEqual([thing.label for thing in answer.objects], ["table"])
        self.assertEqual(len(self.found("mug")), 1)
        for label in ("toy robot", "stick"):
            self.assertEqual([t for t in self.found(label) if t.label == label], [])
        self.stage.take_away(in_hand, arm)

    def test_3_put_down_it_is_the_same_mug_at_its_new_place(self) -> None:
        self.move_hand((2.6, 3.3, 0.95))
        answer = self.stage.call(
            self.report, ReportHandling.Request(action="placed", hand_frame=HAND)
        )
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.object_id, self.mug_id)
        (placed,) = self.found("mug")
        self.assertEqual(placed.held_by, "")
        self.assertAlmostEqual(placed.existence, 0.6, delta=0.05)
        self.move_hand(AT_REST)
        self.stage.show(scene.on_table("mug", 2.5, 3.2, MUG_SIZE))
        answer = self.stage.call(self.look, LookNow.Request())
        self.assertTrue(answer.success, answer.message)
        (seen,) = self.found("mug")
        self.assertEqual(seen.id, self.mug_id)
        self.assertAlmostEqual(seen.pose.position.x, 2.5, delta=0.06)
        self.assertGreater(seen.existence, 0.9)
        (table,) = self.found("table")
        self.assertEqual(seen.support_id, table.id)
        self.assertEqual(self.kinds(self.mug_id), ["appeared", "picked", "placed"])
        with open(os.path.join(WORLD_DIR, "scene_graph.json")) as stream:
            mugs = [t for t in json.load(stream)["objects"] if t["label"] == "mug"]
        self.assertEqual([thing["id"] for thing in mugs], [self.mug_id])
        self.assertEqual(mugs[0]["relations"], [{"relation": "on", "object": table.id}])

    def test_4_a_thing_canopy_never_knew_joins_the_world_where_it_is_put_down(self) -> None:
        self.move_hand((2.4, 2.7, 0.95))
        picked = self.stage.call(
            self.report,
            ReportHandling.Request(action="picked", hand_frame=HAND, words="tea tin"),
        )
        self.assertTrue(picked.success, picked.message)
        self.stage.call(self.report, ReportHandling.Request(action="placed", hand_frame=HAND))
        self.move_hand(AT_REST)
        self.stage.show(scene.on_table("tea tin", 2.45, 2.75, (0.08, 0.08, 0.10)))
        # Nobody names it to the look: canopy asks for what was put down and not seen since.
        answer = self.stage.call(self.look, LookNow.Request())
        self.assertIn(picked.object_id, [thing.id for thing in answer.objects])
        (tin,) = self.found("tea tin")
        self.assertEqual(tin.id, picked.object_id)
        self.assertAlmostEqual(tin.pose.position.x, 2.45, delta=0.06)

    def test_5_a_report_canopy_cannot_take_says_why(self) -> None:
        refused = [
            (ReportHandling.Request(action="placed", hand_frame=HAND), "holds nothing"),
            (ReportHandling.Request(action="picked", hand_frame=HAND), "which object"),
            (ReportHandling.Request(action="picked", hand_frame="tail", words="mug"), "tail"),
            (ReportHandling.Request(action="dropped", hand_frame=HAND), "dropped"),
        ]
        for request, why in refused:
            answer = self.stage.call(self.report, request)
            self.assertFalse(answer.success)
            self.assertIn(why, answer.message)

    def test_6_of_two_the_words_fit_the_hand_has_the_nearer(self) -> None:
        other = scene.on_table("cup", 2.8, 2.45, MUG_SIZE)
        taken = scene.on_table("cup", 2.4, 2.45, MUG_SIZE)
        # The farther one is known first, so that it is not the order canopy met them in.
        for cup in (other, taken):
            self.stage.show(cup)
            self.stage.call(self.look, LookNow.Request(also=["cup"]))
        cups = {
            thing.pose.position.x: thing.id for thing in self.found("cup") if thing.label == "cup"
        }
        self.assertEqual(len(cups), 2, cups)
        self.stage.take_away(taken)
        self.move_hand((2.4, 2.45, 0.95))
        answer = self.stage.call(
            self.report, ReportHandling.Request(action="picked", hand_frame=HAND, words="cup")
        )
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.object_id, cups[min(cups)])
        type(self).cup_id = answer.object_id

    def test_7_picked_by_its_id_alone_it_keeps_its_name(self) -> None:
        put_down = ReportHandling.Request(action="placed", hand_frame=HAND)
        self.stage.call(self.report, put_down)
        answer = self.stage.call(
            self.report,
            ReportHandling.Request(action="picked", hand_frame=HAND, object_id=self.cup_id),
        )
        self.assertEqual(answer.object_id, self.cup_id)
        self.stage.call(self.report, put_down)
        self.move_hand(AT_REST)
        self.stage.show(scene.on_table("cup", 2.4, 2.45, MUG_SIZE))
        self.stage.requests.clear()
        self.stage.call(self.look, LookNow.Request())
        asked = {word for request in self.stage.requests for word in request.also}
        self.assertNotIn(self.cup_id, asked)
        (cup,) = [thing for thing in self.found("cup") if thing.id == self.cup_id]
        self.assertEqual((cup.label, cup.held_by), ("cup", ""))

    def test_8_what_is_right_at_the_hand_is_in_it_whatever_it_is_called(self) -> None:
        stage = self.stage
        pot = scene.on_table("pot", 2.7, 2.45, MUG_SIZE)
        blue_pot = scene.on_table("blue pot", 2.85, 2.85, MUG_SIZE)
        stage.show(pot, blue_pot)
        stage.call(self.look, LookNow.Request(also=["pot", "blue pot"]))
        pots = {thing.label: thing.id for thing in self.found("pot") if "pot" in thing.label}
        self.assertEqual(set(pots), {"pot", "blue pot"})
        stage.take_away(pot)
        self.move_hand((2.7, 2.45, 0.85))
        # The words fit the one beside it better, then nothing at all.
        for words in ("blue pot", "stoneware jar"):
            request = ReportHandling.Request(action="picked", hand_frame=HAND, words=words)
            answer = stage.call(self.report, request)
            self.assertTrue(answer.success, answer.message)
            self.assertEqual(answer.object_id, pots["pot"], words)
            stage.call(self.report, ReportHandling.Request(action="placed", hand_frame=HAND))

    def test_9a_a_persons_word_names_a_place_until_the_next_look(self) -> None:
        (tin,) = self.found("tea tin")
        told = TellPlace.Request(words="the tea tin", said_by="Ana")
        told.position.header.frame_id = "map"
        told.position.point.x, told.position.point.y = 1.5, 3.5
        answer = self.stage.call(self.tell, told)
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.object_id, tin.id)
        (tin,) = self.found("tea tin")
        self.assertAlmostEqual(tin.existence, 0.1, places=3)
        self.assertAlmostEqual(tin.pose.position.x, 2.45, delta=0.06)  # Where it was last seen.
        (place,) = tin.expected
        self.assertEqual((place.why, place.detail, place.support_id), ("told", "Ana", ""))
        self.assertAlmostEqual(place.pose.position.y, 3.5, delta=0.01)
        self.assertGreater(place.share, 0.5)
        self.assertEqual(self.kinds(tin.id)[-1], "told")
        self.stage.call(self.look, LookNow.Request(also=["tea tin"]))
        (tin,) = self.found("tea tin")
        self.assertEqual(tin.expected, [])
        self.assertGreater(tin.existence, 0.5)

    def test_9b_a_word_of_a_thing_nobody_mapped_is_kept_and_an_unclear_one_refused(self) -> None:
        (table,) = self.found("table")
        keys = TellPlace.Request(words="keys", support_id=table.id)
        answer = self.stage.call(self.tell, keys)
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.object_id, "")
        answer = self.stage.call(self.find, FindObjects.Request(query="my keys"))
        self.assertFalse(answer.found)
        self.assertEqual([place.support_id for place in answer.told], [table.id])
        answer = self.stage.call(self.tell, TellPlace.Request(words="cup", support_id=table.id))
        self.assertFalse(answer.success)
        cups = [thing for thing in self.found("cup") if thing.label == "cup"]
        for cup in cups:
            self.assertRegex(answer.message, rf"{cup.id} in R1 \w+", "the room by its word too")
        self.assertIn("another", answer.message)
        # Of none of them, the word is kept for a search.
        new = TellPlace.Request(words="cup", support_id=table.id, another=True)
        answer = self.stage.call(self.tell, new)
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.object_id, "")
        self.assertIn("another 'cup'", answer.message)
        answer = self.stage.call(self.find, FindObjects.Request(query="cup"))
        self.assertEqual([place.support_id for place in answer.told], [table.id])
        # Of many it names a handful.
        size = (0.05, 0.05, 0.05)
        blocks = [scene.on_table("block", 2.25, 2.35 + 0.14 * n, size) for n in range(10)]
        self.stage.show(*blocks)
        self.stage.call(self.look, LookNow.Request(also=["block"]))
        known = [thing.id for thing in self.found("block") if thing.label == "block"]
        self.assertGreater(len(known), 7)
        answer = self.stage.call(self.tell, TellPlace.Request(words="block", room="R1"))
        named = [word.strip(",") for word in answer.message.split()]
        self.assertEqual(sum(block in named for block in known), 6, answer.message)
        self.assertIn(f"and {len(known) - 6} more", answer.message)
        for request, why in [
            (
                TellPlace.Request(object_id=cups[0].id, support_id=table.id, another=True),
                "no other",
            ),
            (TellPlace.Request(words="keys"), "where"),
            (TellPlace.Request(words="keys", room="attic"), "attic"),
            (TellPlace.Request(support_id=table.id), "which object"),
        ]:
            answer = self.stage.call(self.tell, request)
            self.assertFalse(answer.success)
            self.assertIn(why, answer.message)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_canopy_exits_cleanly(self, proc_info) -> None:
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15], process="world_model"
        )
