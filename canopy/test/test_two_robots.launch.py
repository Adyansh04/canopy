#!/usr/bin/env python3
"""Two robots share one canopy, each with a mock 3D source of its own; no simulator.

Robot a stands by a cabinet and robot b by a chair, each source sees only what is near its robot,
and every object canopy confirms names the robot that saw it. next_viewpoint answers for the robot
a request names and refuses one canopy does not serve. The scene graph exported on request holds
both objects.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

import launch_testing
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode, Node
from rclpy.client import Client
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from canopy_msgs.srv import FindObjects, NextViewpoint

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 30.0
WORLD_DIR = tempfile.mkdtemp(prefix="canopy_two_robots_")
# Where each robot stands, map frame, m.
ROBOTS = {"a": (2.0, 1.0), "b": (12.0, 1.0)}


def mock_source(robot: str) -> Node:
    """A mock 3D detector on the base of robot ``robot`` that sees 3 m around it."""
    return Node(
        package="canopy_perception",
        executable="mock_observation_source",
        name=f"mock_{robot}",
        output="screen",
        parameters=[
            os.path.join(
                get_package_share_directory("canopy_perception"),
                "config",
                "mock_observation_source.yaml",
            ),
            {
                "dropout": 0.0,
                "noise_m": 0.01,
                "rate_hz": 4.0,
                "range_m": 3.0,
                "sensor_frame": f"{robot}/base_footprint",
                "source": f"boxes_{robot}",
            },
        ],
        remappings=[("observations_3d", f"/observations_{robot}")],
    )


def base(robot: str) -> Node:
    x, y = ROBOTS[robot]
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=[
            "--x",
            str(x),
            "--y",
            str(y),
            "--frame-id",
            "map",
            "--child-frame-id",
            f"{robot}/base_footprint",
        ],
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
                "world_dir": WORLD_DIR,
                "autosave_period_s": 0.0,
                "robots": ["a", "b"],
                "robot.a.base_frame": "a/base_footprint",
                "robot.b.base_frame": "b/base_footprint",
                "sources": ["boxes_a", "boxes_b"],
                "source.boxes_a.type": "observations_3d",
                "source.boxes_a.topic": "/observations_a",
                "source.boxes_a.robot": "a",
                "source.boxes_b.type": "observations_3d",
                "source.boxes_b.topic": "/observations_b",
                "source.boxes_b.robot": "b",
            },
        ],
    )
    return LaunchDescription(
        [
            canopy,
            mock_source("a"),
            mock_source("b"),
            base("a"),
            base("b"),
            launch_testing.actions.ReadyToTest(),
        ]
    )


def box(label: str, x: float, y: float) -> Detection3D:
    detection = Detection3D()
    result = ObjectHypothesisWithPose()
    result.hypothesis.class_id = label
    result.hypothesis.score = 0.9
    detection.results.append(result)
    detection.bbox.center.position.x = x
    detection.bbox.center.position.y = y
    detection.bbox.center.position.z = 0.45
    detection.bbox.center.orientation.w = 1.0
    detection.bbox.size.x = 0.6
    detection.bbox.size.y = 0.5
    detection.bbox.size.z = 0.9
    return detection


def truth() -> Detection3DArray:
    """A cabinet by robot a and a chair by robot b, 10 m apart."""
    boxes = Detection3DArray()
    boxes.header.frame_id = "map"
    boxes.detections = [box("cabinet", 2.5, 1.0), box("chair", 12.5, 1.0)]
    return boxes


class TestTwoRobots(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_two_robots_probe")
        # Both mocks read the one truth; each keeps what lies within range_m of its robot.
        cls.truth = cls.node.create_publisher(Detection3DArray, "/truth", 1)
        cls.find = cls.node.create_client(FindObjects, "/canopy/find_objects")
        cls.next = cls.node.create_client(NextViewpoint, "/canopy/next_viewpoint")
        cls.export = cls.node.create_client(Trigger, "/canopy/export_scene_graph")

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

    def found(self, query: str) -> FindObjects.Response:
        deadline = time.monotonic() + TIMEOUT_S
        while True:
            self.truth.publish(truth())
            reply = self.call(self.find, FindObjects.Request(query=query))
            if reply.found:
                return reply
            self.assertLess(time.monotonic(), deadline, reply.message)
            rclpy.spin_once(self.node, timeout_sec=0.5)

    def test_each_object_names_the_robot_that_saw_it(self) -> None:
        cabinet = self.found("cabinet").objects[0]
        chair = self.found("chair").objects[0]
        self.assertEqual(cabinet.robot, "a")
        self.assertEqual(chair.robot, "b")
        self.assertEqual(list(cabinet.sources), ["boxes_a"])
        self.assertEqual(list(chair.sources), ["boxes_b"])

    def test_next_viewpoint_serves_the_robots_it_knows(self) -> None:
        refused = self.call(self.next, NextViewpoint.Request(strategy="frontier", robot="c"))
        self.assertEqual(refused.status, NextViewpoint.Response.STATUS_REFUSED, refused.message)
        self.assertIn("known: a, b", refused.message)
        for robot in ROBOTS:
            reply = self.call(self.next, NextViewpoint.Request(strategy="frontier", robot=robot))
            # No map here: canopy asks to wait, which it would not for a robot it does not serve.
            self.assertEqual(reply.status, NextViewpoint.Response.STATUS_UNAVAILABLE, reply.message)
            self.assertEqual(reply.message, "no map yet")

    def test_the_scene_graph_holds_what_both_robots_saw(self) -> None:
        self.found("cabinet")
        self.found("chair")
        reply = self.call(self.export, Trigger.Request())
        self.assertTrue(reply.success, reply.message)
        self.assertEqual(reply.message, os.path.join(WORLD_DIR, "scene_graph.json"))
        with open(reply.message, encoding="utf-8") as file:
            graph = json.load(file)
        self.assertEqual(graph["schema"], "canopy.scene_graph/1")
        self.assertEqual(sorted(entry["label"] for entry in graph["objects"]), ["cabinet", "chair"])
