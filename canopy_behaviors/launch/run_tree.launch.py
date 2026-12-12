"""Runs one of canopy_behaviors' trees, or a tree file of your own, with canopy_bt_runner.

Needs Nav2 (navigate_to_pose, backup and spin) and canopy running. The runner exits when the tree
ends: 0 when it succeeded.

    ros2 launch canopy_behaviors run_tree.launch.py tree:=explore
    ros2 launch canopy_behaviors run_tree.launch.py tree:=search target:=mug
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

TREES = ("explore", "search", "reverify")


def runner(context):
    """The runner on the tree tree:= names, with target:= on the blackboard when set."""
    share = get_package_share_directory("canopy_behaviors")
    tree = LaunchConfiguration("tree").perform(context)
    path = os.path.join(share, "trees", f"{tree}.xml") if tree in TREES else tree
    target = LaunchConfiguration("target").perform(context)
    overrides = {"tree_file": path}
    if target:
        overrides["blackboard"] = [f"target={target}"]
    return [
        Node(
            package="canopy_behaviors",
            executable="canopy_bt_runner",
            name="canopy_bt_runner",
            output="screen",
            parameters=[LaunchConfiguration("params_file"), overrides],
        )
    ]


def generate_launch_description():
    share = get_package_share_directory("canopy_behaviors")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "tree",
                default_value="explore",
                description="explore, search or reverify (this package's trees), or a tree file.",
            ),
            DeclareLaunchArgument(
                "target",
                default_value="",
                description="What search looks for, such as mug; put on the blackboard as target.",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=os.path.join(share, "config", "runner.yaml"),
                description="The runner's parameters.",
            ),
            OpaqueFunction(function=runner),
        ]
    )
