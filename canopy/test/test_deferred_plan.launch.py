#!/usr/bin/env python3
"""Plans answered from canopy's planner thread while fusion goes on; no simulator.

The node gets the example world's map, a robot standing in one of its rooms and a depth camera
on it that sees nothing. A frontier request is answered from the planner's thread. While a camera
pass, the longest plan, runs there, a report of a viewpoint, answered by the fusing thread, and
find_objects, answered from a snapshot, both come back before the plan does.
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
from rclpy.task import Future
from sensor_msgs.msg import CameraInfo, Image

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
CAMERA_FRAME = "camera_depth_optical_frame"
WIDTH, HEIGHT = 64, 48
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
            *("--x", str(ROOM["x"]), "--y", str(ROOM["y"])),
            *("--frame-id", "map", "--child-frame-id", "base_footprint"),
        ],
    )
    # A head camera 1.2 m up looking ahead: an optical frame's z is the view.
    camera = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=[
            *("--z", "1.2", "--roll", "-1.5708", "--yaw", "-1.5708"),
            *("--frame-id", "base_footprint", "--child-frame-id", CAMERA_FRAME),
        ],
    )
    return LaunchDescription([world_model, robot, camera, launch_testing.actions.ReadyToTest()])


class TestDeferredPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_plan_probe")
        cls.map_pub = cls.node.create_publisher(OccupancyGrid, "/map", LATCHED)
        cls.map_pub.publish(occupancy_grid(EXAMPLE))
        cls.info_pub = cls.node.create_publisher(CameraInfo, "/camera/depth/camera_info", 5)
        cls.depth_pub = cls.node.create_publisher(Image, "/camera/depth/image_raw", 5)
        cls.camera_timer = cls.node.create_timer(0.2, cls.publish_camera)
        cls.next = cls.node.create_client(NextViewpoint, "/canopy/next_viewpoint")
        cls.report = cls.node.create_client(ReportViewpoint, "/canopy/report_viewpoint")
        cls.find = cls.node.create_client(FindObjects, "/canopy/find_objects")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    @classmethod
    def publish_camera(cls) -> None:
        """A depth frame that sees nothing, with its intrinsics: enough for a camera mount."""
        stamp = cls.node.get_clock().now().to_msg()
        info = CameraInfo(width=WIDTH, height=HEIGHT)
        info.header.stamp, info.header.frame_id = stamp, CAMERA_FRAME
        info.k = [50.0, 0.0, WIDTH / 2, 0.0, 50.0, HEIGHT / 2, 0.0, 0.0, 1.0]
        depth = Image(width=WIDTH, height=HEIGHT, encoding="16UC1", step=2 * WIDTH)
        depth.header = info.header
        depth.data = bytes(2 * WIDTH * HEIGHT)
        cls.info_pub.publish(info)
        cls.depth_pub.publish(depth)

    def call(self, client: Client, request: object) -> object:
        self.assertTrue(client.wait_for_service(timeout_sec=TIMEOUT_S), client.srv_name)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=TIMEOUT_S)
        self.assertTrue(future.done(), f"{client.srv_name} did not answer")
        return future.result()

    def plan(self, strategy: str) -> NextViewpoint.Response:
        # The node activates, and the map, the robot and the camera reach it, a moment after it
        # starts: until then it says so.
        deadline = time.monotonic() + TIMEOUT_S
        while True:
            reply = self.call(self.next, NextViewpoint.Request(strategy=strategy))
            waiting = reply.status == NextViewpoint.Response.STATUS_UNAVAILABLE and (
                reply.message in ("no map yet", "no robot pose on TF yet")
                or "camera mount" in reply.message
                or "not active" in reply.message
            )
            if not waiting:
                return reply
            self.assertLess(time.monotonic(), deadline, reply.message)
            rclpy.spin_once(self.node, timeout_sec=0.5)

    def test_refuses_what_asking_again_cannot_fix(self) -> None:
        unknown = self.plan("room_hopping")
        self.assertEqual(unknown.status, NextViewpoint.Response.STATUS_REFUSED, unknown.message)
        self.assertIn("known:", unknown.message)
        aimless = self.plan("target_search")
        self.assertEqual(aimless.status, NextViewpoint.Response.STATUS_REFUSED, aimless.message)
        self.assertIn("needs a target", aimless.message)

    def test_plans_come_back_while_fusion_goes_on(self) -> None:
        answered = (
            NextViewpoint.Response.STATUS_VIEWPOINT,
            NextViewpoint.Response.STATUS_DONE,
            NextViewpoint.Response.STATUS_STUCK,
        )
        frontier = self.plan("frontier")
        self.assertIn(frontier.status, answered, frontier.message)
        # Waits for the camera mount, so the plan asked below is not turned away for want of it.
        first = self.plan("coverage")
        self.assertIn(first.status, answered, first.message)

        # Asked together: the fusing thread's and the snapshot's answers come back first.
        pending: dict[str, Future] = {
            "plan": self.next.call_async(NextViewpoint.Request(strategy="coverage")),
            "report": self.report.call_async(
                ReportViewpoint.Request(viewpoint_id=first.viewpoint_id, reached=False)
            ),
            "find": self.find.call_async(FindObjects.Request(query="")),
        }
        results: dict[str, object] = {}
        order: list[str] = []
        deadline = time.monotonic() + TIMEOUT_S
        while pending:
            self.assertLess(time.monotonic(), deadline, f"answered only {order}")
            rclpy.spin_once(self.node, timeout_sec=0.05)
            for name, future in list(pending.items()):
                if future.done():
                    order.append(name)
                    results[name] = future.result()
                    del pending[name]
        self.assertEqual(order[-1], "plan", order)
        self.assertIn(results["plan"].status, answered, results["plan"].message)
        self.assertNotIn("not active", results["find"].message)
