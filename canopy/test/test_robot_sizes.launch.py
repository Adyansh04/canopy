#!/usr/bin/env python3
"""Two robots of different size on one map, each planned for by its own body; no simulator.

A flat of two rooms with a door 0.9 m wide between them: the narrow robot fits through it, the wide
one does not. Both start in the first room, by a cabinet; the narrow one's source has seen a chair in
the second. Each is told where to stand by its own size and standoff, sent only where it can go, and
shown on the markers as wide as it is.
"""

from __future__ import annotations

import math
import os
import time
import unittest

import launch_testing
import pytest
import rclpy
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode, Node
from nav_msgs.msg import OccupancyGrid
from rclpy.client import Client
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from canopy_msgs.srv import FindObjects, GetApproachPose, NextViewpoint, ReportViewpoint

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 30.0
LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)
RESOLUTION = 0.05
WIDTH, HEIGHT = 240, 100  # Cells: 12 x 5 m from the origin.
WALL_X = 5.0
DOOR_Y = (2.0, 2.9)
# Where each robot stands, map frame, m, and its radius and standoff.
ROBOTS = {"narrow": (3.5, 2.5), "wide": (1.0, 1.5)}
RADIUS = {"narrow": 0.25, "wide": 0.55}
STANDOFF = {"narrow": 0.45, "wide": 0.80}
CABINET = (3.0, 0.45, 1.2, 0.5)  # Centre and size, m.
CHAIR = (7.0, 2.5, 0.5, 0.5)


def robot_parameters() -> dict[str, object]:
    """Each robot's own values, over canopy.yaml's."""
    out: dict[str, object] = {"robots": list(ROBOTS), "sources": ["boxes"]}
    for name in ROBOTS:
        out[f"robot.{name}.base_frame"] = f"{name}/base_footprint"
        out[f"robot.{name}.planner.robot_radius"] = RADIUS[name]
        out[f"robot.{name}.planner.clearance_margin"] = 0.05
        out[f"robot.{name}.planner.frontier_clearance"] = 0.05
        out[f"robot.{name}.approach.standoff"] = STANDOFF[name]
    return out


@pytest.mark.launch_test
def generate_test_description() -> LaunchDescription:
    canopy = LifecycleNode(
        package="canopy",
        executable="world_model",
        name="canopy",
        namespace="",
        autostart=True,
        output="screen",
        parameters=[
            os.path.join(PACKAGE, "config", "canopy.yaml"),
            {
                "autosave_period_s": 0.0,
                "source.boxes.type": "detections_3d",
                "source.boxes.topic": "/boxes",
                "source.boxes.robot": "narrow",
                **robot_parameters(),
            },
        ],
    )
    bases = [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            arguments=["--x", str(x), "--y", str(y), "--frame-id", "map"]
            + ["--child-frame-id", f"{name}/base_footprint"],
        )
        for name, (x, y) in ROBOTS.items()
    ]
    return LaunchDescription([canopy, *bases, launch_testing.actions.ReadyToTest()])


def flat() -> OccupancyGrid:
    """The two rooms, the far end of the second not seen yet."""
    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.resolution = RESOLUTION
    grid.info.width, grid.info.height = WIDTH, HEIGHT
    grid.info.origin.orientation.w = 1.0

    def cell(x: float, y: float) -> int:
        if x > 9.0:
            return -1
        for cx, cy, w, d in (CABINET, CHAIR):
            if abs(x - cx) < w / 2 and abs(y - cy) < d / 2:
                return 100
        wall = abs(x - WALL_X) < 0.06 and not DOOR_Y[0] < y < DOOR_Y[1]
        return 100 if wall or min(x, y, 5.0 - y) < 0.05 else 0

    grid.data = [
        cell((column + 0.5) * RESOLUTION, (row + 0.5) * RESOLUTION)
        for row in range(HEIGHT)
        for column in range(WIDTH)
    ]
    return grid


def sightings() -> Detection3DArray:
    """The two things as a detector on the narrow robot has them."""
    boxes = Detection3DArray()
    boxes.header.frame_id = "narrow/base_footprint"
    here = ROBOTS["narrow"]
    for label, (x, y, w, d) in (("cabinet", CABINET), ("chair", CHAIR)):
        detection = Detection3D()
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id, result.hypothesis.score = label, 0.9
        detection.results.append(result)
        at, size = detection.bbox.center, detection.bbox.size
        at.position.x, at.position.y, at.position.z = x - here[0], y - here[1], 0.45
        at.orientation.w = 1.0
        size.x, size.y, size.z = w, d, 0.9
        boxes.detections.append(detection)
    return boxes


class TestRobotSizes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_robot_sizes_probe")
        cls.map = cls.node.create_publisher(OccupancyGrid, "/map", LATCHED)
        cls.map.publish(flat())
        cls.seen = cls.node.create_publisher(Detection3DArray, "/boxes", 5)
        cls.markers: list[Marker] = []
        cls.node.create_subscription(MarkerArray, "/canopy/markers", cls._on_markers, 1)
        cls.find = cls.node.create_client(FindObjects, "/canopy/find_objects")
        cls.approach = cls.node.create_client(GetApproachPose, "/canopy/get_approach_pose")
        cls.next = cls.node.create_client(NextViewpoint, "/canopy/next_viewpoint")
        cls.report = cls.node.create_client(ReportViewpoint, "/canopy/report_viewpoint")

    @classmethod
    def _on_markers(cls, message: MarkerArray) -> None:
        cls.markers = message.markers

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    def call(self, client: Client, request: object) -> object:
        self.assertTrue(client.wait_for_service(timeout_sec=TIMEOUT_S), client.srv_name)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
        self.assertTrue(future.done(), f"{client.srv_name} did not answer")
        return future.result()

    def stand(self, target: str, robot: str) -> GetApproachPose.Response:
        """Where canopy has a robot stand before a thing, once the thing is on the map."""
        deadline = time.monotonic() + TIMEOUT_S
        while not self.call(self.find, FindObjects.Request(query=target)).found:
            message = sightings()
            message.header.stamp = self.node.get_clock().now().to_msg()
            self.seen.publish(message)
            self.assertLess(time.monotonic(), deadline, f"no {target} on the map")
            time.sleep(0.2)
        return self.call(self.approach, GetApproachPose.Request(target=target, robot=robot))

    def test_each_stands_off_by_its_own_size(self) -> None:
        for name in ROBOTS:
            reply = self.stand("cabinet", name)
            self.assertTrue(reply.success, f"{name}: {reply.message}")
            at = reply.pose.pose.position
            x, y, w, d = CABINET
            gap = math.hypot(max(abs(at.x - x) - w / 2, 0.0), max(abs(at.y - y) - d / 2, 0.0))
            self.assertAlmostEqual(gap, STANDOFF[name], delta=0.15, msg=name)
            for edge in (at.x, at.y, WALL_X - at.x, 5.0 - at.y):
                self.assertGreater(edge, RADIUS[name], f"{name} at {at.x:.2f} {at.y:.2f}")

    def test_only_the_narrow_one_is_sent_through_the_door(self) -> None:
        reply = self.stand("chair", "narrow")
        self.assertTrue(reply.success, reply.message)
        self.assertGreater(reply.pose.pose.position.x, WALL_X)
        reply = self.stand("chair", "wide")
        self.assertFalse(reply.success, "the wide robot was sent through a door it does not fit")
        self.assertIn("no reachable spot", reply.message)
        reply = self.stand("chair", "tall")
        self.assertEqual(reply.message, "no robot 'tall'; known: narrow, wide")

    def test_each_explores_where_it_can_go(self) -> None:
        plans = {}
        for name in ROBOTS:
            deadline = time.monotonic() + TIMEOUT_S
            while True:
                request = NextViewpoint.Request(strategy="frontier", robot=name)
                plans[name] = self.call(self.next, request)
                if plans[name].status != NextViewpoint.Response.STATUS_UNAVAILABLE:
                    break
                self.assertLess(time.monotonic(), deadline, plans[name].message)
                rclpy.spin_once(self.node, timeout_sec=0.5)
        # All that is not mapped lies beyond the door.
        self.assertEqual(plans["wide"].status, NextViewpoint.Response.STATUS_DONE)
        narrow = plans["narrow"]
        self.assertEqual(narrow.status, NextViewpoint.Response.STATUS_VIEWPOINT, narrow.message)
        self.assertGreater(narrow.pose.pose.position.x, WALL_X)

        def spots() -> dict[str, float]:
            shown = [m for m in self.markers if m.ns == "viewpoint"]
            names = [m.text for m in shown if m.type == Marker.TEXT_VIEW_FACING]
            widths = [m.scale.x for m in shown if m.type == Marker.CYLINDER]
            return dict(zip(names, widths, strict=True))

        deadline = time.monotonic() + TIMEOUT_S
        while "narrow" not in spots() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.5)
        self.assertAlmostEqual(spots()["narrow"], 2.0 * RADIUS["narrow"], places=3)
        report = ReportViewpoint.Request(viewpoint_id=narrow.viewpoint_id, reached=True)
        self.call(self.report, report)
        topics = {name for name, _ in self.node.get_topic_names_and_types()}
        self.assertLessEqual({"/canopy/narrow/trail", "/canopy/wide/trail"}, topics)
