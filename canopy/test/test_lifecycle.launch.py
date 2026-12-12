#!/usr/bin/env python3
"""canopy's lifecycle: nothing is served until it is configured, and only while it is active.

The node starts unconfigured with no world directory. The test drives it through configure,
activate, deactivate, cleanup and a second configure with the lifecycle services, and asks
find_objects at each step: absent before configure, refused while inactive, answered while active.
"""

from __future__ import annotations

import os
import time
import unittest

import launch_testing
import pytest
import rclpy
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.client import Client

from canopy_msgs.srv import FindObjects

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 15.0


@pytest.mark.launch_test
def generate_test_description() -> LaunchDescription:
    world_model = LifecycleNode(
        package="canopy",
        executable="world_model",
        name="canopy",
        namespace="",
        output="screen",
        parameters=[
            os.path.join(PACKAGE, "config", "canopy.yaml"),
            {"world_dir": "", "autosave_period_s": 0.0},
        ],
    )
    return LaunchDescription([world_model, launch_testing.actions.ReadyToTest()])


class TestLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()
        cls.node = rclpy.create_node("canopy_lifecycle_probe")
        cls.change = cls.node.create_client(ChangeState, "/canopy/change_state")
        cls.state = cls.node.create_client(GetState, "/canopy/get_state")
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

    def transition(self, transition_id: int) -> None:
        request = ChangeState.Request()
        request.transition.id = transition_id
        self.assertTrue(self.call(self.change, request).success, f"transition {transition_id}")

    def current_state(self) -> int:
        return self.call(self.state, GetState.Request()).current_state.id

    def find_reply(self) -> FindObjects.Response:
        return self.call(self.find, FindObjects.Request(query="mug"))

    def wait_until_gone(self, client: Client) -> bool:
        deadline = time.monotonic() + TIMEOUT_S
        while time.monotonic() < deadline:
            if not client.service_is_ready():
                return True
            rclpy.spin_once(self.node, timeout_sec=0.2)
        return False

    def test_serves_only_while_active(self) -> None:
        self.assertEqual(self.current_state(), State.PRIMARY_STATE_UNCONFIGURED)
        self.assertFalse(self.find.wait_for_service(timeout_sec=1.0))

        self.transition(Transition.TRANSITION_CONFIGURE)
        self.assertEqual(self.current_state(), State.PRIMARY_STATE_INACTIVE)
        self.assertIn("not active", self.find_reply().message)

        self.transition(Transition.TRANSITION_ACTIVATE)
        self.assertEqual(self.current_state(), State.PRIMARY_STATE_ACTIVE)
        self.assertNotIn("not active", self.find_reply().message)

        self.transition(Transition.TRANSITION_DEACTIVATE)
        self.assertIn("not active", self.find_reply().message)

        self.transition(Transition.TRANSITION_CLEANUP)
        self.assertEqual(self.current_state(), State.PRIMARY_STATE_UNCONFIGURED)
        self.assertTrue(self.wait_until_gone(self.find), "find_objects outlived cleanup")

        # Parameters are declared once, so a second configure works.
        self.transition(Transition.TRANSITION_CONFIGURE)
        self.transition(Transition.TRANSITION_ACTIVATE)
        self.assertNotIn("not active", self.find_reply().message)
