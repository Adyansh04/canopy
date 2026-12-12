"""The runner and the explore tree end to end, against a stub canopy and stub Nav2 actions.

The stub hands out two viewpoints and then says done; the tree must walk to each, turn through its
headings, report both reached, clean up and save, and the runner must exit 0.
"""

import os
import sys
import unittest

import launch_testing
import launch_testing.asserts
import pytest
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node

STUB = os.path.join(os.path.dirname(__file__), "stub_canopy_and_nav2.py")


@pytest.mark.launch_test
def generate_test_description():
    share = get_package_share_directory("canopy_behaviors")
    stub = ExecuteProcess(cmd=[sys.executable, STUB], name="stub", output="screen")
    runner = Node(
        package="canopy_behaviors",
        executable="canopy_bt_runner",
        name="canopy_bt_runner",
        output="screen",
        parameters=[
            os.path.join(share, "config", "runner.yaml"),
            {"tree_file": os.path.join(share, "trees", "explore.xml")},
        ],
    )
    return (
        LaunchDescription(
            [
                stub,
                # Nav2's tree nodes wait only a second for their servers when the tree is made.
                TimerAction(period=3.0, actions=[runner]),
                launch_testing.actions.ReadyToTest(),
            ]
        ),
        {"stub": stub, "runner": runner},
    )


class TestExploreTree(unittest.TestCase):
    def test_walks_both_viewpoints_then_saves(self, proc_output, proc_info, stub, runner):
        for line in (
            "walk to 1.0",
            "spin 1.50",
            "report 1 reached=True",
            "walk to 2.0",
            "report 2 reached=True",
            "next_viewpoint 3",
            "clean_up",
            "save",
        ):
            proc_output.assertWaitFor(line, process=stub, timeout=60, stream="stdout")
        # The tree ends with the save: the runner exits by itself, before the launch stops it.
        proc_info.assertWaitForShutdown(process=runner, timeout=30)


@launch_testing.post_shutdown_test()
class TestRunnerExit(unittest.TestCase):
    def test_the_runner_exits_cleanly(self, proc_info, runner):
        launch_testing.asserts.assertExitCodes(proc_info, process=runner)
