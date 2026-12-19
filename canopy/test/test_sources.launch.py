#!/usr/bin/env python3
"""A 3D source beside the camera adds objects no camera saw, and a misspelt key fails; no simulator.

canopy runs with its camera source, which gets no frames, and an observations_3d source fed by
the stand-in 3D detector from ground-truth boxes. The cabinet the boxes hold is confirmed and
found, also at the routine pace on a robot whose LiDAR must never show that something is gone. A
second canopy, whose 3D source has a key no source reads, refuses to configure.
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
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from rclpy.client import Client
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from canopy_msgs.srv import FindObjects

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 30.0
BOXES = {
    "sources": ["camera", "lidar", "boxes"],
    "source.boxes.type": "observations_3d",
    "source.boxes.topic": "/observations_3d",
}
AT_WORK = {"pace.mode": "routine", "objects.scan_absence_gap_s": 1.0e6}


def canopy(name: str, extra: dict[str, object]) -> LifecycleNode:
    return LifecycleNode(
        package="canopy",
        executable="world_model",
        name=name,
        namespace="",
        autostart=True,
        output="screen",
        parameters=[
            os.path.join(PACKAGE, "config", "canopy.yaml"),
            {"world_dir": "", "autosave_period_s": 0.0, **BOXES, **extra},
        ],
    )


@pytest.mark.launch_test
def generate_test_description() -> LaunchDescription:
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
    return LaunchDescription(
        [
            canopy("canopy", AT_WORK),
            canopy("canopy_typo", {"source.boxes.topik": "/observations_3d"}),
            mock,
            robot,
            launch_testing.actions.ReadyToTest(),
        ]
    )


def cabinet() -> Detection3DArray:
    boxes = Detection3DArray()
    boxes.header.frame_id = "map"
    detection = Detection3D()
    result = ObjectHypothesisWithPose()
    result.hypothesis.class_id = "cabinet"
    result.hypothesis.score = 0.9
    detection.results.append(result)
    detection.bbox.center.position.x = 2.0
    detection.bbox.center.position.y = 1.0
    detection.bbox.center.position.z = 0.45
    detection.bbox.center.orientation.w = 1.0
    detection.bbox.size.x = 0.6
    detection.bbox.size.y = 0.45
    detection.bbox.size.z = 0.9
    boxes.detections.append(detection)
    return boxes


class TestSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_sources_probe")
        cls.truth = cls.node.create_publisher(Detection3DArray, "/truth", 1)
        cls.find = cls.node.create_client(FindObjects, "/canopy/find_objects")
        cls.typo_state = cls.node.create_client(GetState, "/canopy_typo/get_state")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    def call(self, client: Client, request: object) -> object:
        self.assertTrue(client.wait_for_service(timeout_sec=TIMEOUT_S), client.srv_name)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
        self.assertTrue(future.done(), f"{client.srv_name} did not answer")
        return future.result()

    def test_a_source_with_no_camera_adds_objects(self) -> None:
        deadline = time.monotonic() + TIMEOUT_S
        while True:
            self.truth.publish(cabinet())
            reply = self.call(self.find, FindObjects.Request(query="cabinet"))
            if reply.found:
                break
            self.assertLess(time.monotonic(), deadline, reply.message)
            rclpy.spin_once(self.node, timeout_sec=0.5)
        found = reply.objects[0]
        self.assertEqual(found.label, "cabinet")
        self.assertAlmostEqual(found.pose.position.x, 2.0, delta=0.1)
        self.assertAlmostEqual(found.pose.position.y, 1.0, delta=0.1)

    def test_a_misspelt_source_key_fails_configure(self) -> None:
        # The launch asks it to configure at start; give that time to fail.
        time.sleep(3.0)
        state = self.call(self.typo_state, GetState.Request()).current_state
        self.assertEqual(state.id, State.PRIMARY_STATE_UNCONFIGURED, state.label)
