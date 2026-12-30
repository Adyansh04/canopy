#!/usr/bin/env python3
"""A world edited by hand after a run, taken by a running world model; no simulator.

The node resumes canopy's example world on its own map. The map editor then relabels an object,
deletes another and retypes a room on disk: the node must refuse to save over that, take it with
~/reload, publish it, and keep it through its own next save. So must it a plan's rooms.
"""

import json
import os
import shutil
import sys
import tempfile
import time
import unittest

import launch_testing
import pytest
import rclpy
import yaml
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode
from nav2_msgs.srv import SetRouteGraph
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node as RclpyNode
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger

from canopy_msgs.msg import RoomArray, WorldObjectArray
from canopy_msgs.srv import FindObjects, ForgetViews

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
EXAMPLE = os.path.join(PACKAGE, "doc", "apartment")
# The path edit comes first so the editor module imports; hence E402 below.
sys.path.insert(0, os.path.join(os.path.dirname(PACKAGE), "editor"))
import world_edits as edits  # noqa: E402

sys.path.insert(0, HERE)
from saved_map import occupancy_grid  # noqa: E402

WORLD_DIR = tempfile.mkdtemp(prefix="canopy_world_edit_")
for name in ("world.yaml", "objects.bin", "coverage.bin", "map.pgm", "map.yaml"):
    shutil.copy(os.path.join(EXAMPLE, name), WORLD_DIR)
# A picture of an earlier session, from before views were switched off.
VIEWS = os.path.join(WORLD_DIR, "views")
os.mkdir(VIEWS)
for name, content in (
    (
        "views.csv",
        "id,stamp_s,camera,robot,shows,width,height,fx,fy,cx,cy,x,y,z,qx,qy,qz,qw\n"
        "1000_head,1.0,head,,0:0:9,8,8,8,8,4,4,0,0,1,0,0,0,1\n",
    ),
    ("1000_head.jpg", "jpeg"),
    ("1000_head.png", "png"),
):
    with open(os.path.join(VIEWS, name), "w") as stream:
        stream.write(content)
LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)


@pytest.mark.launch_test
def generate_test_description():
    world_model = LifecycleNode(
        package="canopy",
        executable="world_model",
        name="canopy",
        namespace="",
        autostart=True,
        output="screen",
        parameters=[
            os.path.join(PACKAGE, "config", "canopy.yaml"),
            # Only the saves the test asks for.
            {
                "world_dir": WORLD_DIR,
                "autosave_period_s": 0.0,
                "route_graph.server": "/route_server",
                "views.enabled": False,
            },
        ],
    )
    return LaunchDescription([world_model, launch_testing.actions.ReadyToTest()])


class WorldEditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = RclpyNode("world_edit_test")
        cls.objects = None
        cls.rooms = None
        cls.node.create_subscription(WorldObjectArray, "/canopy/objects", cls._objects, LATCHED)
        cls.node.create_subscription(RoomArray, "/canopy/rooms", cls._rooms, LATCHED)
        cls.map_pub = cls.node.create_publisher(OccupancyGrid, "/map", LATCHED)
        cls.map_pub.publish(occupancy_grid(WORLD_DIR))
        cls.routes = []
        cls.route_server = cls.node.create_service(
            SetRouteGraph, "/route_server/set_route_graph", cls._routes
        )
        cls.save = cls.node.create_client(Trigger, "/canopy/save")
        cls.reload = cls.node.create_client(Trigger, "/canopy/reload")

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()
        shutil.rmtree(WORLD_DIR, ignore_errors=True)

    @classmethod
    def _objects(cls, msg):
        cls.objects = msg

    @classmethod
    def _rooms(cls, msg):
        cls.rooms = msg

    @classmethod
    def _routes(cls, request, response):
        cls.routes.append(request.graph_filepath)
        response.success = True
        return response

    def spin_until(self, condition, timeout_s):
        deadline = time.time() + timeout_s
        while time.time() < deadline and not condition():
            rclpy.spin_once(self.node, timeout_sec=0.1)
        return condition()

    def call(self, client, request=None):
        self.assertTrue(client.wait_for_service(timeout_sec=20.0), client.srv_name)
        future = client.call_async(request or Trigger.Request())
        self.assertTrue(self.spin_until(future.done, 20.0), client.srv_name)
        return future.result()

    def test_an_empty_query_lists_a_rooms_objects_and_counts_them(self):
        self.assertTrue(
            self.spin_until(lambda: self.objects is not None and self.objects.objects, 60.0),
            "the world model never resumed the example world",
        )
        room = self.objects.objects[0].room_id
        inside = [o for o in self.objects.objects if o.room_id == room]
        find = self.node.create_client(FindObjects, "/canopy/find_objects")
        self.assertTrue(find.wait_for_service(timeout_sec=20.0))
        for query in ("", "All the objects?"):
            future = find.call_async(FindObjects.Request(query=query, room=room, max_results=1))
            self.assertTrue(self.spin_until(future.done, 20.0))
            answer = future.result()
            self.assertTrue(answer.found, query)
            self.assertEqual([o.room_id for o in answer.objects], [room])
            self.assertTrue(
                answer.message.startswith(f"{len(inside)} objects in {room}"), answer.message
            )

    def test_the_pictures_of_earlier_sessions_can_go_with_views_switched_off(self):
        self.assertTrue(self.spin_until(lambda: self.rooms is not None, 60.0))
        forget = self.node.create_client(ForgetViews, "/canopy/forget_views")
        answer = self.call(forget, ForgetViews.Request(everything=True))
        self.assertTrue(answer.success, answer.message)
        self.assertEqual(answer.views, 1)
        self.assertEqual(os.listdir(VIEWS), ["views.csv"])

    def test_a_route_server_gets_the_saved_worlds_lanes_and_again_when_it_restarts(self):
        self.assertTrue(
            self.spin_until(lambda: self.objects is not None and self.objects.objects, 60.0),
            "the world model never resumed the example world",
        )
        self.assertTrue(self.call(self.save).success)
        self.assertTrue(self.spin_until(lambda: self.routes, 10.0), "no graph offered")
        graph = os.path.join(WORLD_DIR, "route_graph.geojson")
        self.assertEqual(self.routes, [graph])
        with open(graph) as handle:
            self.assertGreater(len(json.load(handle)["features"]), 100)

        self.node.destroy_service(self.route_server)
        self.spin_until(lambda: False, 3.0)
        type(self).route_server = self.node.create_service(
            SetRouteGraph, "/route_server/set_route_graph", self._routes
        )
        self.assertTrue(self.spin_until(lambda: len(self.routes) > 1, 10.0), "not offered again")
        self.assertEqual(self.routes, [graph, graph])

    def test_saves_asked_together_all_succeed(self):
        self.assertTrue(
            self.spin_until(lambda: self.objects is not None and self.objects.objects, 60.0),
            "the world model never resumed the example world",
        )
        self.assertTrue(self.save.wait_for_service(timeout_sec=20.0))
        # Both queued before the first is written: the second must expect the stamp it leaves.
        first = self.save.call_async(Trigger.Request())
        second = self.save.call_async(Trigger.Request())
        self.assertTrue(self.spin_until(lambda: first.done() and second.done(), 30.0))
        self.assertTrue(first.result().success, first.result().message)
        self.assertTrue(second.result().success, second.result().message)
        # And the node still knows its own world, so the next save is not refused either.
        third = self.call(self.save)
        self.assertTrue(third.success, third.message)

    def test_takes_rooms_from_a_plan_and_keeps_them(self):
        self.assertTrue(
            self.spin_until(lambda: self.rooms is not None and self.rooms.rooms, 60.0),
            "the world model never resumed the example world",
        )
        world = edits.World(WORLD_DIR)
        # The plan parts the largest room, where no wall does, down its middle.
        whole = max(self.rooms.rooms, key=lambda room: room.area)
        xs, ys = zip(*((p.x, p.y) for p in whole.outline.points), strict=True)
        low, high, middle = min(ys), max(ys), (min(ys) + max(ys)) / 2.0
        halves = [
            [[min(xs), a], [max(xs), a], [max(xs), b], [min(xs), b]]
            for a, b in ((low, middle), (middle, high))
        ]
        named = [
            {"name": name, "outline": outline}
            for name, outline in zip(("the south end", "the north end"), halves, strict=True)
        ]
        world.apply({"op": "plan", "rooms": named})
        world.save()

        self.assertTrue(self.call(self.reload).success)
        names = {"the south end", "the north end"}
        self.assertTrue(
            self.spin_until(lambda: names <= {r.name for r in self.rooms.rooms}, 30.0),
            f"the plan's rooms never came: {[r.name for r in self.rooms.rooms]}",
        )
        ends = [r for r in self.rooms.rooms if r.name in names]
        self.assertEqual(len(ends), 2)
        self.assertIn(whole.id, {r.id for r in ends})
        self.assertEqual(len({r.id for r in self.rooms.rooms}), len(self.rooms.rooms))
        for end in ends:
            # Neither goes over the line, nor beyond the walls it had before.
            self.assertAlmostEqual(end.area, whole.area / 2.0, delta=0.2 * whole.area)

        # They stay so in what the node saves itself.
        self.assertTrue(self.call(self.save).success)
        with open(os.path.join(WORLD_DIR, "world.yaml")) as stream:
            saved = {r["name"]: r for r in yaml.safe_load(stream)["rooms"]}
        for room in named:
            self.assertEqual(saved[room["name"]]["drawn"], room["outline"])

    def test_takes_an_edited_world_and_keeps_it(self):
        self.assertTrue(
            self.spin_until(lambda: self.objects is not None and self.objects.objects, 60.0),
            "the world model never resumed the example world",
        )
        world = edits.World(WORLD_DIR)
        shown = [
            o for o in world.objects.values() if o["state"] == "active" and o["observations"] >= 2
        ]
        relabelled, deleted = shown[0]["id"], shown[1]["id"]
        room = next(iter(world.rooms))
        world.apply({"op": "label", "id": relabelled, "label": "hand checked"})
        world.apply({"op": "delete", "id": deleted})
        world.apply({"op": "room_type", "room": room, "type": "study"})
        world.save()

        refused = self.call(self.save)
        self.assertFalse(refused.success, "the node saved over an edited world")
        self.assertIn("changed on disk", refused.message)

        self.assertTrue(self.call(self.reload).success)
        self.assertTrue(
            self.spin_until(
                lambda: (
                    any(o.label == "hand checked" for o in self.objects.objects)
                    and self.rooms is not None
                    and any(r.id == room and r.type == "study" for r in self.rooms.rooms)
                ),
                30.0,
            ),
            "the reloaded world was never published",
        )
        self.assertNotIn(f"O{deleted}", {o.id for o in self.objects.objects})

        self.assertTrue(self.call(self.save).success)
        with open(os.path.join(WORLD_DIR, "world.yaml")) as stream:
            saved = yaml.safe_load(stream)
        objects = {o["id"]: o for o in saved["objects"]}
        self.assertEqual(objects[relabelled]["operator_label"], "hand checked")
        self.assertNotIn(deleted, objects)
        rooms = {r["id"]: r for r in saved["rooms"]}
        self.assertEqual(rooms[room]["type_source"], "operator")
        self.assertTrue(rooms[room]["outline"])
