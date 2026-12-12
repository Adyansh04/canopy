#!/usr/bin/env python3
"""The stand-in 3D detector reports the ground-truth boxes in reach; no simulator.

Three boxes stand 2 m, 4 m and 8 m from a sensor with a 6 m reach, noise and dropout off: the
two in reach come back as observations at their true places, the far one does not.
"""

from __future__ import annotations

import os
import time
import unittest

import launch_testing
import pytest
import rclpy
from launch import LaunchDescription
from launch_ros.actions import Node
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from canopy_msgs.msg import Observation3DArray

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 20.0


@pytest.mark.launch_test
def generate_test_description() -> LaunchDescription:
    source = Node(
        package="canopy_perception",
        executable="mock_observation_source",
        output="screen",
        parameters=[
            os.path.join(PACKAGE, "config", "mock_observation_source.yaml"),
            {"noise_m": 0.0, "dropout": 0.0, "rate_hz": 5.0},
        ],
    )
    sensor = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["--frame-id", "world", "--child-frame-id", "base_footprint"],
    )
    return LaunchDescription([source, sensor, launch_testing.actions.ReadyToTest()])


def box(label: str, x: float) -> Detection3D:
    detection = Detection3D()
    result = ObjectHypothesisWithPose()
    result.hypothesis.class_id = label
    result.hypothesis.score = 1.0
    detection.results.append(result)
    detection.bbox.center.position.x = x
    detection.bbox.center.position.z = 0.4
    detection.bbox.center.orientation.w = 1.0
    detection.bbox.size.x = detection.bbox.size.y = detection.bbox.size.z = 0.8
    return detection


class TestMockObservationSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("mock_observation_probe")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    def test_reports_the_boxes_in_reach(self) -> None:
        received: list[Observation3DArray] = []
        self.node.create_subscription(Observation3DArray, "observations_3d", received.append, 10)
        truth = self.node.create_publisher(Detection3DArray, "truth", 1)
        boxes = Detection3DArray()
        boxes.header.frame_id = "world"
        boxes.detections = [box("chair", 2.0), box("table", 4.0), box("lamp", 8.0)]
        deadline = time.monotonic() + TIMEOUT_S
        while not any(array.observations for array in received):
            self.assertLess(time.monotonic(), deadline, "no observations arrived")
            truth.publish(boxes)
            rclpy.spin_once(self.node, timeout_sec=0.2)
        array = next(array for array in received if array.observations)
        self.assertEqual(array.header.frame_id, "world")
        seen = {o.label: o for o in array.observations}
        self.assertEqual(sorted(seen), ["chair", "table"])
        self.assertAlmostEqual(seen["table"].box_pose.position.x, 4.0, places=6)
        self.assertTrue(seen["chair"].has_box)
        self.assertAlmostEqual(seen["chair"].box_size.z, 0.8, places=6)
