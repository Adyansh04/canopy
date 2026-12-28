"""The world model node, wired to the cameras, their detectors' masks, the map and odometry.

    ros2 launch canopy world_model.launch.py world_dir:=/data/worlds/home rviz:=true
    ros2 launch canopy world_model.launch.py cameras:=head=/camera,chest=/chest_camera \
        odom_topic:=/odom cloud_topic:=/lidar/points detector:=true describe:=true

world_dir keeps the rooms, objects and camera coverage between runs, with the map they were built
on (map.pgm, map.yaml), its floor plan and a picture of both (semantic_map.png); empty keeps them in
memory.

cameras lists name=namespace pairs, a bare name meaning /<name>. Each camera's driver is read
under its namespace as a RealSense driver names it (color/image_raw,
aligned_depth_to_color/image_raw and its camera_info), and its masks on
/detector_<name>/instance_masks: detector:=true starts that detector, or any node of that name
may publish them. camera_transport:=compressed reads each camera's compressed color and
compressedDepth images instead of the raw ones and decodes them here under /decoded<namespace>,
for a link too slow for raw images, such as WiFi to a robot; camera_info still comes from the
camera.

observation_sources lists name=topic pairs of 3D detectors (canopy_msgs/Observation3DArray), each
an observations_3d source fused beside the cameras: a LiDAR object detector, or canopy_perception's
mock_observation_source in simulation. overrides_file loads a YAML over params_file, for one run's
settings.

canopy is a lifecycle node: autostart:=true (the default) has it configure and activate itself, and
container:=<name> loads it into that component container instead of a process of its own, so
sources composed there hand it their messages without serialization; a multi-threaded container
(component_container --executor-type multi-threaded) answers queries while canopy fuses.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, LoadComposableNodes, Node
from launch_ros.descriptions import ComposableLifecycleNode
from launch_ros.parameter_descriptions import ParameterValue

if TYPE_CHECKING:
    from launch import LaunchContext

SHARE = get_package_share_directory("canopy")
# The transport each image crosses a slow link in: depth stays lossless, so never JPEG.
TRANSPORTS = {
    "color/image_raw": "compressed",
    "aligned_depth_to_color/image_raw": "compressedDepth",
}


def cameras_of(context: LaunchContext) -> list[tuple[str, str]]:
    """(name, namespace) per camera, from name=namespace entries."""
    pairs = []
    for entry in LaunchConfiguration("cameras").perform(context).split(","):
        name, _, namespace = entry.strip().partition("=")
        if name:
            pairs.append((name, namespace or f"/{name}"))
    return pairs


def observation_sources_of(context: LaunchContext) -> list[tuple[str, str]]:
    """(name, topic) per 3D observation source, from name=topic entries."""
    pairs = []
    for entry in LaunchConfiguration("observation_sources").perform(context).split(","):
        name, _, topic = entry.strip().partition("=")
        if name:
            if not topic:
                raise ValueError(f"observation_sources has {entry!r}; each entry is name=topic")
            pairs.append((name, topic))
    return pairs


def decoder(name: str, namespace: str, stream: str) -> Node:
    """Decodes one of a camera's compressed images into the raw image under /decoded<namespace>."""
    transport = TRANSPORTS[stream]
    return Node(
        package="image_transport",
        executable="republish",
        name=f"decode_{name}_{stream.split('/')[0]}",
        output="log",
        parameters=[{"in_transport": transport, "out_transport": "raw"}],
        remappings=[
            (f"in/{transport}", f"{namespace}/{stream}/{transport}"),
            ("out", f"/decoded{namespace}/{stream}"),
        ],
    )


def nodes(context: LaunchContext) -> list[Node]:
    cameras = cameras_of(context)
    compressed = LaunchConfiguration("camera_transport").perform(context) == "compressed"
    sources = {}
    detectors = []
    decoders = []
    detector_parameters = [
        os.path.join(get_package_share_directory("canopy_perception"), "config", "detector.yaml")
    ]
    extra = LaunchConfiguration("detector_params").perform(context)
    if extra:
        detector_parameters.append(extra)
    for name, namespace in cameras:
        masks = f"/detector_{name}/instance_masks"
        images = f"/decoded{namespace}" if compressed else namespace
        if compressed:
            decoders += [decoder(name, namespace, stream) for stream in TRANSPORTS]
        sources |= {
            f"source.{name}.type": "camera_masks",
            f"source.{name}.depth_topic": f"{images}/aligned_depth_to_color/image_raw",
            f"source.{name}.info_topic": f"{namespace}/aligned_depth_to_color/camera_info",
            f"source.{name}.color_topic": f"{images}/color/image_raw",
            f"source.{name}.masks_topic": masks,
        }
        detectors.append(
            Node(
                package="canopy_perception",
                executable="detector",
                name=f"detector_{name}",
                output="log",
                condition=IfCondition(LaunchConfiguration("detector")),
                parameters=detector_parameters,
                remappings=[
                    ("color/image_raw", f"{images}/color/image_raw"),
                    ("still_request", f"/canopy/{name}/still_request"),
                ],
            )
        )
    observation_sources = observation_sources_of(context)
    for name, topic in observation_sources:
        sources |= {f"source.{name}.type": "observations_3d", f"source.{name}.topic": topic}
    parameters = [
        os.path.join(SHARE, "config", "canopy.yaml"),
        {
            "world_dir": LaunchConfiguration("world_dir"),
            "describe": ParameterValue(LaunchConfiguration("describe"), value_type=bool),
            "room_types_file": os.path.join(SHARE, "config", "room_types.yaml"),
            # A source per camera, the LiDAR's, which builds the wall band, and any 3D detectors.
            "sources": [name for name, _ in cameras]
            + ["lidar"]
            + [name for name, _ in observation_sources],
            **sources,
            "source.lidar.type": "scan_view",
            "source.lidar.topic": LaunchConfiguration("cloud_topic"),
            # The node configures and activates itself, which a component container needs: the
            # launch may be gone by the time it is loaded.
            "autostart": ParameterValue(LaunchConfiguration("autostart"), value_type=bool),
        },
    ]
    robot = LaunchConfiguration("params_file").perform(context)
    if robot:
        parameters.append(robot)
    overrides = LaunchConfiguration("overrides_file").perform(context)
    if overrides:
        parameters.append(overrides)
    strategy = LaunchConfiguration("strategy").perform(context)
    if strategy:
        parameters.append({"default_strategy": strategy})
    pace = LaunchConfiguration("pace").perform(context)
    if pace:
        parameters.append({"pace.mode": pace})
    remappings = [
        ("map", LaunchConfiguration("map_topic")),
        ("odom", LaunchConfiguration("odom_topic")),
        ("descriptions", "/object_describer/descriptions"),
    ]
    container = LaunchConfiguration("container").perform(context)
    if container:
        world_model = LoadComposableNodes(
            target_container=container,
            composable_node_descriptions=[
                ComposableLifecycleNode(
                    package="canopy",
                    plugin="canopy::WorldModelNode",
                    name="canopy",
                    namespace="",
                    parameters=parameters,
                    remappings=remappings,
                    extra_arguments=[{"use_intra_process_comms": True}],
                )
            ],
        )
    else:
        world_model = LifecycleNode(
            package="canopy",
            executable="world_model",
            name="canopy",
            namespace="",
            output="both",
            parameters=parameters,
            remappings=remappings,
        )
    return [world_model, *detectors, *decoders]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "autostart",
                default_value="true",
                choices=["true", "false"],
                description="Configure and activate canopy at start; false leaves it unconfigured "
                "for a lifecycle manager or `ros2 lifecycle set /canopy configure`.",
            ),
            DeclareLaunchArgument(
                "container",
                default_value="",
                description="A running component container to load canopy into, with "
                "intra-process communication on; a multi-threaded one answers queries while "
                "canopy fuses. Empty runs it in a process of its own.",
            ),
            DeclareLaunchArgument(
                "world_dir",
                default_value="",
                description="Directory the world is saved to and resumed from; empty for none.",
            ),
            DeclareLaunchArgument(
                "cameras",
                default_value="camera=/camera",
                description="Comma-separated name=namespace cameras; a bare name is /<name>.",
            ),
            DeclareLaunchArgument(
                "camera_transport",
                default_value="raw",
                choices=["raw", "compressed"],
                description="How the cameras' images reach canopy. compressed: their compressed "
                "color and compressedDepth images, decoded here under /decoded<namespace>, for a "
                "link too slow for raw images.",
            ),
            DeclareLaunchArgument(
                "detector",
                default_value="false",
                description="Start canopy_perception's detector per camera, against the host "
                "semantic server.",
            ),
            DeclareLaunchArgument(
                "detector_params",
                default_value="",
                description="A YAML over canopy_perception's config/detector.yaml, such as "
                "config/detector_yoloe.yaml for a server run with --detector yoloe.",
            ),
            DeclareLaunchArgument(
                "describe",
                default_value="false",
                description="Name objects and type rooms through canopy_perception's describer.",
            ),
            DeclareLaunchArgument(
                "odom_topic",
                default_value="/odom",
                description="The robot's nav_msgs/Odometry, to tell when it stands still.",
            ),
            DeclareLaunchArgument(
                "cloud_topic",
                default_value="/points",
                description="A LiDAR's PointCloud2, for the walls above the furniture.",
            ),
            DeclareLaunchArgument(
                "map_topic",
                default_value="/map",
                description="The SLAM occupancy grid the rooms, coverage and viewpoints are built on.",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value="",
                description="The robot's own values, loaded over config/canopy.yaml.",
            ),
            DeclareLaunchArgument(
                "overrides_file",
                default_value="",
                description="A YAML loaded over params_file, for one run's settings; empty loads "
                "none.",
            ),
            DeclareLaunchArgument(
                "observation_sources",
                default_value="",
                description="3D detectors as name=topic pairs, comma-separated: each an "
                "observations_3d source canopy fuses beside the cameras; empty adds none.",
            ),
            DeclareLaunchArgument(
                "strategy",
                default_value="",
                description="The exploration strategy next_viewpoint uses when a request names none "
                "(room_by_room, two_pass, frontier, coverage), over default_strategy in the "
                "parameter files; empty keeps theirs.",
            ),
            DeclareLaunchArgument(
                "pace",
                default_value="",
                description="How often canopy looks: auto (closely while a robot explores, now and "
                "then while it works), explore or routine, over pace.mode in the parameter files; "
                "empty keeps theirs. explore suits mapping a known world further by joystick.",
            ),
            DeclareLaunchArgument(
                "rviz",
                default_value="false",
                description="Open RViz on the map, rooms, objects, camera coverage and the next "
                "viewpoint.",
            ),
            OpaqueFunction(function=nodes),
            Node(
                package="rviz2",
                executable="rviz2",
                name="canopy_rviz",
                arguments=["-d", os.path.join(SHARE, "config", "canopy.rviz")],
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
            # Talks to the host semantic server (servers/semantic_server.py).
            Node(
                package="canopy_perception",
                executable="object_describer",
                name="object_describer",
                output="both",
                condition=IfCondition(LaunchConfiguration("describe")),
                parameters=[
                    os.path.join(
                        get_package_share_directory("canopy_perception"),
                        "config",
                        "object_describer.yaml",
                    )
                ],
                remappings=[("describe_requests", "/canopy/describe_requests")],
            ),
        ]
    )
