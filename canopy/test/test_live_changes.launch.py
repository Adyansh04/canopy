#!/usr/bin/env python3
"""A cabinet moved while canopy watches keeps its id, and ~/object_events says so; no simulator.

canopy runs with an observations_3d source fed by the stand-in 3D detector from ground-truth
boxes, and its LiDAR source fed by this test. The cabinet appears at A; the LiDAR then sees
through A to a wall behind it, and the cabinet turns up 2.5 m along at B. The events are
`appeared` then `moved` under one id, and find_objects finds one cabinet, at B.
"""

from __future__ import annotations

import os
import re
import time
import unittest

import launch_testing
import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode, Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from canopy_msgs.msg import ObjectEvent
from canopy_msgs.srv import FindObjects

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 30.0
A = (2.0, 1.0)
B = (4.5, 1.0)
LIDAR = (2.0, -1.0, 0.45)  # In the map; its rays to the wall pass through A, not B.
# A wall 4 m ahead of the LiDAR (map y = 3), 2 cm apart: its returns pass through A's box.
_ACROSS, _UP = np.meshgrid(np.linspace(-1.0, 1.0, 101), np.linspace(-0.45, 0.89, 68))
WALL = np.column_stack([_ACROSS.ravel(), np.full(_ACROSS.size, 4.0), _UP.ravel()]).astype(
    np.float32
)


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
                "world_dir": "",
                "autosave_period_s": 0.0,
                "sources": ["camera", "lidar", "boxes"],
                "source.lidar.topic": "/live_cloud",
                "source.boxes.type": "observations_3d",
                "source.boxes.topic": "/observations_3d",
            },
        ],
    )
    mock = Node(
        package="canopy_perception",
        executable="mock_observation_source",
        output="screen",
        parameters=[
            os.path.join(
                get_package_share_directory("canopy_perception"),
                "config",
                "mock_observation_source.yaml",
            ),
            {"dropout": 0.0, "noise_m": 0.01, "rate_hz": 4.0},
        ],
    )
    robot = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["--frame-id", "map", "--child-frame-id", "base_footprint"],
    )
    lidar = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=[
            "--x",
            str(LIDAR[0]),
            "--y",
            str(LIDAR[1]),
            "--z",
            str(LIDAR[2]),
            "--frame-id",
            "map",
            "--child-frame-id",
            "lidar_link",
        ],
    )
    return LaunchDescription([canopy, mock, robot, lidar, launch_testing.actions.ReadyToTest()])


def cabinet(at: tuple[float, float] | None) -> Detection3DArray:
    boxes = Detection3DArray()
    boxes.header.frame_id = "map"
    if at is None:
        return boxes
    detection = Detection3D()
    result = ObjectHypothesisWithPose()
    result.hypothesis.class_id = "cabinet"
    result.hypothesis.score = 0.9
    detection.results.append(result)
    detection.bbox.center.position.x = at[0]
    detection.bbox.center.position.y = at[1]
    detection.bbox.center.position.z = 0.45
    detection.bbox.center.orientation.w = 1.0
    detection.bbox.size.x = 0.6
    detection.bbox.size.y = 0.45
    detection.bbox.size.z = 0.9
    boxes.detections.append(detection)
    return boxes


def wall_scan(stamp: Time) -> PointCloud2:
    return point_cloud2.create_cloud_xyz32(Header(frame_id="lidar_link", stamp=stamp), WALL)


class TestLiveChanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_live_changes_probe")
        cls.truth = cls.node.create_publisher(Detection3DArray, "/truth", 1)
        cls.cloud = cls.node.create_publisher(PointCloud2, "/live_cloud", 1)
        cls.find = cls.node.create_client(FindObjects, "/canopy/find_objects")
        cls.events: list[ObjectEvent] = []
        cls.node.create_subscription(ObjectEvent, "/canopy/object_events", cls.events.append, 200)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    def run_for(self, seconds: float, at: tuple[float, float] | None, scan: bool) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.truth.publish(cabinet(at))
            if scan:
                self.cloud.publish(wall_scan(self.node.get_clock().now().to_msg()))
            rclpy.spin_once(self.node, timeout_sec=0.2)

    def wait_for(self, kind: str, at: tuple[float, float] | None, scan: bool) -> ObjectEvent:
        deadline = time.monotonic() + TIMEOUT_S
        while True:
            found = [e for e in self.events if e.kind == kind and e.label == "cabinet"]
            if found:
                return found[0]
            self.assertLess(
                time.monotonic(),
                deadline,
                f"no '{kind}' event; got {[e.kind for e in self.events]}",
            )
            self.run_for(0.5, at, scan)

    def test_a_moved_cabinet_keeps_its_id(self) -> None:
        appeared = self.wait_for("appeared", A, scan=False)
        self.assertAlmostEqual(appeared.position.x, A[0], delta=0.2)
        # Gone from A, as the LiDAR sees through it; then found at B.
        self.run_for(3.0, None, scan=True)
        moved = self.wait_for("moved", B, scan=True)
        self.assertEqual(moved.id, appeared.id)
        self.assertAlmostEqual(moved.position.x, B[0], delta=0.2)
        # The detail names where it moved from, "from x, y": the old place, give or take the box.
        origin = re.search(r"from (-?[0-9.]+), (-?[0-9.]+)", moved.detail)
        self.assertIsNotNone(origin, moved.detail)
        self.assertAlmostEqual(float(origin.group(1)), A[0], delta=0.2)
        self.assertTrue(self.find.wait_for_service(timeout_sec=TIMEOUT_S))
        future = self.find.call_async(FindObjects.Request(query="cabinet"))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
        reply = future.result()
        cabinets = [o for o in reply.objects if o.label == "cabinet"]
        self.assertEqual(len(cabinets), 1, reply.message)
        self.assertEqual(cabinets[0].id, appeared.id)
        self.assertAlmostEqual(cabinets[0].pose.position.x, B[0], delta=0.2)
