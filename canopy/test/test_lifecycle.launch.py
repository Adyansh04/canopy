#!/usr/bin/env python3
"""canopy's lifecycle: nothing is served until it is configured, and only while it is active.

The node starts unconfigured with no world directory. The test drives it through configure,
activate, deactivate, cleanup and a second configure with the lifecycle services, and asks
find_objects at each step: absent before configure, refused while inactive, answered while active.
Once active it subscribes to the map again when a publisher is there and none came.
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from collections.abc import Callable

import launch_testing
import pytest
import rclpy
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav_msgs.msg import OccupancyGrid
from rclpy.client import Client
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from canopy_msgs.msg import RoomArray
from canopy_msgs.srv import FindObjects

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_scene import room_map  # noqa: E402

TIMEOUT_S = 15.0
LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)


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

    def map_subscription(self) -> tuple[int, ...] | None:
        """The id of canopy's subscription to the map; a new subscription has another."""
        ends = self.node.get_subscriptions_info_by_topic("/map")
        return next((tuple(e.endpoint_gid) for e in ends if e.node_name == "canopy"), None)

    def wait_for(self, done: Callable[[], bool], what: str) -> None:
        deadline = time.monotonic() + 2 * TIMEOUT_S
        while not done():
            self.assertLess(time.monotonic(), deadline, what)
            rclpy.spin_once(self.node, timeout_sec=0.2)

    def test_subscribes_again_when_no_map_came(self) -> None:
        # Runs after the walk through the lifecycle, which leaves canopy active. A publisher that
        # has sent nothing stands for one whose latched message was lost.
        self.wait_for(lambda: self.map_subscription() is not None, "canopy subscribes to no map")
        first = self.map_subscription()
        publisher = self.node.create_publisher(OccupancyGrid, "/map", LATCHED)
        self.wait_for(
            lambda: self.map_subscription() not in (None, first),
            "canopy waits for the map for ever",
        )
        rooms: list[RoomArray] = []
        self.node.create_subscription(RoomArray, "/canopy/rooms", rooms.append, LATCHED)
        publisher.publish(room_map(self.node.get_clock().now().to_msg()))
        self.wait_for(lambda: bool(rooms and rooms[-1].rooms), "the map did not get through")
