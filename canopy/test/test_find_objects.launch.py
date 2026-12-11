#!/usr/bin/env python3
"""find_objects answers "the mug on the table" and "near", and ~/detections_3d shows the objects.

canopy runs with an observations_3d source fed by the stand-in 3D detector from ground-truth
boxes: a table with a mug on it, and a second mug on the floor 3 m away. No simulator.
"""

from __future__ import annotations

import os
import time
import unittest

import launch_testing
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode, Node
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from canopy_msgs.srv import FindObjects

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 30.0
# label, centre (x, y, z), size (x, y, z), m
TRUTH = [
    ("table", (2.0, 1.0, 0.375), (1.2, 0.8, 0.75)),
    ("mug", (2.1, 1.0, 0.8), (0.1, 0.1, 0.1)),
    ("mug", (5.0, 1.0, 0.05), (0.1, 0.1, 0.1)),
]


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
            {"dropout": 0.0, "noise_m": 0.005, "rate_hz": 4.0},
        ],
    )
    robot = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["--frame-id", "map", "--child-frame-id", "base_footprint"],
    )
    return LaunchDescription([canopy, mock, robot, launch_testing.actions.ReadyToTest()])


def truth() -> Detection3DArray:
    boxes = Detection3DArray()
    boxes.header.frame_id = "map"
    for label, centre, size in TRUTH:
        detection = Detection3D()
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id = label
        result.hypothesis.score = 0.9
        detection.results.append(result)
        (
            detection.bbox.center.position.x,
            detection.bbox.center.position.y,
            detection.bbox.center.position.z,
        ) = centre
        detection.bbox.center.orientation.w = 1.0
        detection.bbox.size.x, detection.bbox.size.y, detection.bbox.size.z = size
        boxes.detections.append(detection)
    return boxes


class TestFindObjects(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_find_objects_probe")
        cls.truth = cls.node.create_publisher(Detection3DArray, "/truth", 1)
        cls.find = cls.node.create_client(FindObjects, "/canopy/find_objects")
        cls.boxes: list[Detection3DArray] = []
        latched = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        # The objects are published with the rooms, which need a map: 8 x 4 m of open floor.
        cls.map = cls.node.create_publisher(OccupancyGrid, "/map", latched)
        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.info.resolution = 0.05
        grid.info.width, grid.info.height = 160, 80
        grid.info.origin.position.x, grid.info.origin.position.y = -1.0, -1.0
        grid.info.origin.orientation.w = 1.0
        grid.data = [0] * (160 * 80)
        cls.map.publish(grid)
        cls.node.create_subscription(
            Detection3DArray, "/canopy/detections_3d", cls.boxes.append, latched
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    def ask(self, request: FindObjects.Request) -> FindObjects.Response:
        self.assertTrue(self.find.wait_for_service(timeout_sec=TIMEOUT_S))
        future = self.find.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
        self.assertTrue(future.done(), "find_objects did not answer")
        return future.result()

    def wait_for_both_mugs(self) -> None:
        deadline = time.monotonic() + TIMEOUT_S
        while True:
            self.truth.publish(truth())
            reply = self.ask(FindObjects.Request(query="mug"))
            if len([o for o in reply.objects if o.label == "mug"]) == 2:
                return
            self.assertLess(time.monotonic(), deadline, reply.message)
            rclpy.spin_once(self.node, timeout_sec=0.5)

    def test_the_mug_on_the_table(self) -> None:
        self.wait_for_both_mugs()
        table = self.ask(FindObjects.Request(query="table")).objects[0]
        reply = self.ask(
            FindObjects.Request(query="mug", relation="on", relation_object_id=table.id)
        )
        self.assertEqual([o.label for o in reply.objects], ["mug"], reply.message)
        self.assertAlmostEqual(reply.objects[0].pose.position.x, 2.1, delta=0.1)
        self.assertEqual(reply.objects[0].support_id, table.id)
        self.assertGreater(reply.objects[0].existence, 0.9)
        self.assertEqual(list(reply.objects[0].sources), ["boxes"])
        near = FindObjects.Request(query="mug", near_radius=1.0)
        near.near.x, near.near.y = 5.0, 1.5
        near_mugs = self.ask(near).objects
        self.assertEqual(len(near_mugs), 1)
        self.assertAlmostEqual(near_mugs[0].pose.position.x, 5.0, delta=0.1)
        wrong = self.ask(
            FindObjects.Request(query="mug", relation="beside", relation_object_id=table.id)
        )
        self.assertEqual(len(wrong.objects), 0)
        self.assertIn("beside", wrong.message)

    def test_the_objects_as_vision_boxes(self) -> None:
        self.wait_for_both_mugs()
        deadline = time.monotonic() + TIMEOUT_S
        while not any(len(boxes.detections) >= 3 for boxes in self.boxes):
            self.assertLess(time.monotonic(), deadline, "no ~/detections_3d with three objects")
            rclpy.spin_once(self.node, timeout_sec=0.5)
        latest = [boxes for boxes in self.boxes if len(boxes.detections) >= 3][-1]
        labels = sorted(d.results[0].hypothesis.class_id for d in latest.detections)
        self.assertEqual(labels, ["mug", "mug", "table"])
        self.assertTrue(all(d.id.startswith("O") for d in latest.detections))
