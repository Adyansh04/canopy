#!/usr/bin/env python3
"""canopy loaded into a component container configures and activates itself; no simulator.

The launch that loads it has nothing left to run once the node is in the container, so no launch
action is there to drive the lifecycle: the node's own autostart has to.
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
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState

TIMEOUT_S = 30.0


@pytest.mark.launch_test
def generate_test_description() -> LaunchDescription:
    container = Node(
        package="rclcpp_components",
        executable="component_container",
        arguments=["--executor-type", "multi-threaded"],
        name="canopy_container",
        namespace="",
        output="screen",
    )
    canopy = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("canopy"), "launch", "world_model.launch.py")
        ),
        launch_arguments={"container": "/canopy_container", "world_dir": ""}.items(),
    )
    return LaunchDescription([container, canopy, launch_testing.actions.ReadyToTest()])


class TestContainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_container_probe")
        cls.state = cls.node.create_client(GetState, "/canopy/get_state")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.node.destroy_node()
        rclpy.shutdown()

    def test_activates_itself_in_the_container(self) -> None:
        self.assertTrue(self.state.wait_for_service(timeout_sec=TIMEOUT_S), "canopy was not loaded")
        deadline = time.monotonic() + TIMEOUT_S
        label = ""
        while time.monotonic() < deadline:
            future = self.state.call_async(GetState.Request())
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
            if future.done():
                label = future.result().current_state.label
                if future.result().current_state.id == State.PRIMARY_STATE_ACTIVE:
                    return
            time.sleep(0.5)
        self.fail(f"canopy stayed {label}")
