#!/usr/bin/env python3
"""Plans answered from canopy's planner thread; no simulator.

The node gets the example world's map and a robot standing in one of its rooms, and no cameras.
A frontier request goes to the planner's thread and its reply comes back later; a camera-pass
request is refused at once, as there is no camera mount; a report of the viewpoint is taken; and
the node keeps answering find_objects meanwhile.
"""

from __future__ import annotations

import os
import sys
import time
import unittest

import launch_testing
import pytest
import rclpy
import yaml
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode, Node
from nav_msgs.msg import OccupancyGrid
from rclpy.client import Client
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from canopy_msgs.srv import FindObjects, NextViewpoint, ReportViewpoint

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
EXAMPLE = os.path.join(PACKAGE, "doc", "apartment")
sys.path.insert(0, HERE)
from saved_map import occupancy_grid  # noqa: E402

LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)
TIMEOUT_S = 30.0
with open(os.path.join(EXAMPLE, "world.yaml")) as stream:
    ROOM = yaml.safe_load(stream)["rooms"][0]


@pytest.mark.launch_test
def generate_test_description() -> LaunchDescription:
    world_model = LifecycleNode(
        package="canopy",
        executable="world_model",
        name="canopy",
        namespace="",
        autostart=True,
        output="screen",
        parameters=[
            os.path.join(PACKAGE, "config", "canopy.yaml"),
            {"world_dir": "", "autosave_period_s": 0.0},
        ],
    )
    # The robot stands at the room's centre, facing +x.
    robot = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=[
            "--x",
            str(ROOM["x"]),
            "--y",
            str(ROOM["y"]),
            "--frame-id",
            "map",
            "--child-frame-id",
            "base_footprint",
        ],
    )
    return LaunchDescription([world_model, robot, launch_testing.actions.ReadyToTest()])


class TestDeferredPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_plan_probe")
        cls.map_pub = cls.node.create_publisher(OccupancyGrid, "/map", LATCHED)
        cls.map_pub.publish(occupancy_grid(EXAMPLE))
        cls.next = cls.node.create_client(NextViewpoint, "/canopy/next_viewpoint")
        cls.report = cls.node.create_client(ReportViewpoint, "/canopy/report_viewpoint")
        cls.find = cls.node.create_client(FindObjects, "/canopy/find_objects")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    def call(self, client: Client, request: object) -> object:
        self.assertTrue(client.wait_for_service(timeout_sec=TIMEOUT_S), client.srv_name)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=TIMEOUT_S)
        self.assertTrue(future.done(), f"{client.srv_name} did not answer")
        return future.result()

    def plan(self, mode: str) -> NextViewpoint.Response:
        # The map reaches the node a moment after it starts: until then it says so.
        deadline = time.monotonic() + TIMEOUT_S
        while True:
            reply = self.call(self.next, NextViewpoint.Request(mode=mode))
            if reply.message not in ("no map yet", "no robot pose on TF yet"):
                return reply
            self.assertLess(time.monotonic(), deadline, reply.message)
            time.sleep(0.5)

    def test_plans_come_back_from_the_planner_thread(self) -> None:
        reply = self.plan(NextViewpoint.Request.MODE_FRONTIER)
        self.assertIn(
            reply.status,
            (
                NextViewpoint.Response.STATUS_VIEWPOINT,
                NextViewpoint.Response.STATUS_DONE,
                NextViewpoint.Response.STATUS_STUCK,
            ),
            reply.message,
        )

        # The camera pass needs a camera mount, so it is refused without waiting on the planner.
        refused = self.plan(NextViewpoint.Request.MODE_COVERAGE)
        self.assertEqual(refused.status, NextViewpoint.Response.STATUS_UNAVAILABLE)
        self.assertIn("camera", refused.message)

        if reply.status == NextViewpoint.Response.STATUS_VIEWPOINT:
            self.call(
                self.report,
                ReportViewpoint.Request(viewpoint_id=reply.viewpoint_id, reached=False),
            )
        # A second plan after the report also comes back.
        again = self.plan(NextViewpoint.Request.MODE_FRONTIER)
        self.assertNotEqual(again.status, NextViewpoint.Response.STATUS_UNAVAILABLE, again.message)
        self.assertNotIn("not active", self.call(self.find, FindObjects.Request(query="")).message)
