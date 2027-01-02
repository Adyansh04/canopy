"""A table-top scene for canopy's node tests: boxes rendered to depth, the masks a detector would cut
from them, and a Stage that plays both to a running canopy. The robot stands at ROBOT facing +x, its
camera CAMERA_HEIGHT up and looking down at the table."""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import launch_testing
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from launch import LaunchDescription
from launch_ros.actions import LifecycleNode, Node
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, RegionOfInterest as Roi
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster

from canopy_msgs.msg import DetectRequest, InstanceMask, InstanceMaskArray, ObjectEvent

if TYPE_CHECKING:
    from collections.abc import Callable

    from rclpy.client import Client

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 30.0
_LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)
_DEEP = QoSProfile(depth=64, reliability=ReliabilityPolicy.RELIABLE)
WIDTH, HEIGHT, FOCAL = 320, 240, 240.0
CAMERA_FRAME = "head_optical_frame"
CAMERA_HEIGHT = 1.2
PITCH = math.radians(25.0)
ROBOT = (1.0, 3.0)
WALL_X = 5.0
# Columns: the optical frame's right, down and forward axes in the map.
_ROTATION = np.array(
    [
        [0.0, -math.sin(PITCH), math.cos(PITCH)],
        [-1.0, 0.0, 0.0],
        [0.0, -math.cos(PITCH), -math.sin(PITCH)],
    ]
)
_ORIGIN = np.array([ROBOT[0], ROBOT[1], CAMERA_HEIGHT])


@dataclass(frozen=True)
class Box:
    """An axis-aligned box of the scene: what it is, its centre and its size, m, and the labels of
    its parts side by side, which a detector gives masks of their own, as a hand's fingers."""

    label: str
    centre: tuple[float, float, float]
    size: tuple[float, float, float]
    parts: tuple[str, ...] = ()


TABLE = Box("table", (2.6, 3.0, 0.375), (0.8, 1.4, 0.75))


def on_table(label: str, x: float, y: float, size: tuple[float, float, float]) -> Box:
    """A box standing on TABLE at (x, y)."""
    return Box(label, (x, y, TABLE.size[2] + size[2] / 2), size)


def camera_quaternion() -> tuple[float, float, float, float]:
    """The camera's orientation in the map as x, y, z, w."""
    m = _ROTATION
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return x, y, z, w


def render(boxes: list[Box]) -> tuple[np.ndarray, np.ndarray]:
    """Depth along the optical axis, m, and per pixel the place of the box it shows in ``boxes``,
    -1 for the floor and the wall."""
    u, v = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    rays = np.stack(
        [(u - WIDTH / 2) / FOCAL, (v - HEIGHT / 2) / FOCAL, np.ones_like(u, dtype=float)], axis=-1
    )
    ways = rays @ _ROTATION.T
    with np.errstate(divide="ignore", invalid="ignore"):
        floor = np.where(ways[..., 2] < 0, -_ORIGIN[2] / ways[..., 2], np.inf)
        wall = np.where(ways[..., 0] > 0, (WALL_X - _ORIGIN[0]) / ways[..., 0], np.inf)
        depth = np.minimum(floor, wall)
        shown = np.full(depth.shape, -1)
        for place, box in enumerate(boxes):
            low = np.array(box.centre) - np.array(box.size) / 2
            high = np.array(box.centre) + np.array(box.size) / 2
            first, second = (low - _ORIGIN) / ways, (high - _ORIGIN) / ways
            near = np.nanmax(np.minimum(first, second), axis=-1)
            far = np.nanmin(np.maximum(first, second), axis=-1)
            hit = (near <= far) & (near > 0) & (near < depth)
            depth = np.where(hit, near, depth)
            shown = np.where(hit, place, shown)
    return depth.astype(np.float32), shown


def depth_image(depth: np.ndarray, stamp: Time) -> Image:
    image = Image(height=HEIGHT, width=WIDTH, encoding="32FC1", step=4 * WIDTH)
    image.header.stamp, image.header.frame_id = stamp, CAMERA_FRAME
    image.data = depth.tobytes()
    return image


def colour_image(stamp: Time, grey: np.ndarray | None = None) -> Image:
    """A picture of one grey, or of ``grey``, HEIGHT x WIDTH."""
    image = Image(height=HEIGHT, width=WIDTH, encoding="rgb8", step=3 * WIDTH)
    image.header.stamp, image.header.frame_id = stamp, CAMERA_FRAME
    if grey is None:
        image.data = bytes([90]) * (HEIGHT * image.step)
    else:
        image.data = np.repeat(grey.astype(np.uint8), 3).tobytes()
    return image


def camera_info(stamp: Time) -> CameraInfo:
    info = CameraInfo(height=HEIGHT, width=WIDTH)
    info.header.stamp, info.header.frame_id = stamp, CAMERA_FRAME
    info.k = [FOCAL, 0.0, WIDTH / 2, 0.0, FOCAL, HEIGHT / 2, 0.0, 0.0, 1.0]
    return info


def masks_of(
    boxes: list[Box], shown: np.ndarray, words: list[str], image: Image
) -> InstanceMaskArray:
    """What a detector asked for ``words`` answers for the frame ``image``."""
    answer = InstanceMaskArray(image_width=WIDTH, image_height=HEIGHT, model="scene")
    answer.header = image.header
    masks = []
    for place, box in enumerate(boxes):
        mask = shown == place
        masks.append((box.label, mask))
        sides = np.array_split(np.where(mask.any(axis=0))[0], len(box.parts) or 1)
        for label, columns in zip(box.parts, sides, strict=False):
            masks.append((label, mask & np.isin(np.arange(WIDTH), columns)))
    for label, mask in masks:
        if label not in words or mask.sum() < 20:
            continue
        rows, columns = np.where(mask)
        top, left = int(rows.min()), int(columns.min())
        height, width = int(rows.max()) - top + 1, int(columns.max()) - left + 1
        crop = mask[top : top + height, left : left + width]
        answer.instances.append(
            InstanceMask(
                label=label,
                score=0.9,
                roi=Roi(x_offset=left, y_offset=top, width=width, height=height),
                data=(crop * 255).astype(np.uint8).tobytes(),
            )
        )
    return answer


def room_map(stamp: Time) -> OccupancyGrid:
    """A 6 x 6 m room, its walls one cell thick."""
    cells = np.zeros((120, 120), np.int8)
    cells[[0, -1], :] = 100
    cells[:, [0, -1]] = 100
    grid = OccupancyGrid()
    grid.header.frame_id, grid.header.stamp = "map", stamp
    grid.info.resolution, grid.info.width, grid.info.height = 0.05, 120, 120
    grid.info.origin.orientation.w = 1.0
    grid.data = cells.ravel().tolist()
    return grid


def launch_canopy(**parameters: Any) -> LaunchDescription:
    """canopy with the scene's camera as its one source, and the transforms to that camera."""
    world_model = LifecycleNode(
        package="canopy",
        executable="world_model",
        name="canopy",
        namespace="",
        autostart=True,
        output="screen",
        parameters=[
            os.path.join(PACKAGE, "config", "canopy.yaml"),
            {"sources": ["head"], "source.head.type": "camera_masks", **parameters},
        ],
    )
    x, y, z, w = (str(value) for value in camera_quaternion())
    base = ["--x", str(ROBOT[0]), "--y", str(ROBOT[1])]
    camera = ["--z", str(CAMERA_HEIGHT), "--qx", x, "--qy", y, "--qz", z, "--qw", w]
    transforms = [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            arguments=[*arguments, "--frame-id", parent, "--child-frame-id", child],
        )
        for parent, child, arguments in (
            ("map", "base_footprint", base),
            ("base_footprint", CAMERA_FRAME, camera),
        )
    ]
    return LaunchDescription([world_model, *transforms, launch_testing.actions.ReadyToTest()])


class Stage:
    """What a running canopy sees and hears in a test: the scene through its camera, the robot's
    odometry, frames of the robot's body, and a detector that answers canopy's keyframes."""

    def __init__(self, name: str, boxes: list[Box], listed: list[str]) -> None:
        self.node = rclpy.create_node(name)
        self.boxes = boxes
        self.listed = listed  # What the detector looks for without being told.
        self.speed = 0.0  # The base's, m/s.
        self.late_s = 0.0  # How old its pictures are when they come, s.
        # The detector reads the camera itself, twice a second, and answers no request.
        self.streams = False
        self._frame_count = 0
        self.held: list[InstanceMaskArray] | None = None  # Answers kept back, while it is a list.
        self.grey: np.ndarray | None = None  # What its colour pictures show, for one grey else.
        self.body: dict[str, tuple[float, float, float]] = {}  # Frames of the robot, in the map.
        self.requests: list[DetectRequest] = []
        self.events: list[ObjectEvent] = []
        self.looked: list[Header] = []  # Since when the camera has kept a still view.
        # The scene of each frame lately streamed, by its stamp: what its masks are cut from.
        self._streamed: deque[tuple[Time, list[Box], np.ndarray]] = deque(maxlen=100)
        self._map = self.node.create_publisher(OccupancyGrid, "/map", _LATCHED)
        self._odometry = self.node.create_publisher(Odometry, "/odom", 10)
        self._depth = self.node.create_publisher(Image, "/head/depth/image_raw", 5)
        self._colour = self.node.create_publisher(Image, "/head/color/image_raw", 5)
        self._info = self.node.create_publisher(CameraInfo, "/head/depth/camera_info", 5)
        self._masks = self.node.create_publisher(InstanceMaskArray, "/head/instance_masks", _DEEP)
        self._frames = TransformBroadcaster(self.node)
        self.node.create_subscription(
            DetectRequest, "/canopy/head/still_request", self._detect, _DEEP
        )
        self.node.create_subscription(ObjectEvent, "/canopy/object_events", self.events.append, 200)
        self.node.create_subscription(Header, "/canopy/looked", self.looked.append, 10)
        self.node.create_timer(0.1, self._stream)
        self._map.publish(room_map(self.node.get_clock().now().to_msg()))

    def _stream(self) -> None:
        stamp = (self.node.get_clock().now() - Duration(seconds=self.late_s)).to_msg()
        odometry = Odometry()
        odometry.header.stamp, odometry.header.frame_id = stamp, "odom"
        odometry.pose.pose.orientation.w = 1.0
        odometry.twist.twist.linear.x = self.speed
        self._odometry.publish(odometry)
        for frame, at in self.body.items():
            transform = TransformStamped()
            transform.header.stamp, transform.header.frame_id = stamp, "map"
            transform.child_frame_id = frame
            place = transform.transform.translation
            place.x, place.y, place.z = at
            transform.transform.rotation.w = 1.0
            self._frames.sendTransform(transform)
        depth, shown = render(self.boxes)
        self._streamed.append((stamp, list(self.boxes), shown))
        self._info.publish(camera_info(stamp))
        self._depth.publish(depth_image(depth, stamp))
        self._colour.publish(colour_image(stamp, self.grey))
        self._frame_count += 1
        if self.streams and self._frame_count % 5 == 0:
            image = depth_image(depth, stamp)
            self._masks.publish(masks_of(self.boxes, shown, self.listed, image))

    def _detect(self, request: DetectRequest) -> None:
        self.requests.append(request)
        if self.streams:
            return
        words = [*self.listed, *request.also]
        for stamp, boxes, shown in self._streamed:
            if stamp == request.image.header.stamp:
                self.answer(masks_of(boxes, shown, words, request.image))

    def answer(self, masks: InstanceMaskArray) -> None:
        """The detector's answer goes out, or is kept back."""
        if self.held is None:
            self._masks.publish(masks)
        else:
            self.held.append(masks)

    def show(self, *boxes: Box) -> None:
        """Puts boxes into the scene, and plays on until all its images show them."""
        self.boxes.extend(boxes)
        self.play(0.4)

    def take_away(self, *boxes: Box) -> None:
        """Takes boxes out of the scene, and plays on until none of its images shows them."""
        for box in boxes:
            self.boxes.remove(box)
        self.play(0.4)

    def until(self, done: Callable[[], Any], timeout_s: float = TIMEOUT_S) -> bool:
        """Plays on until ``done`` holds; whether it did within ``timeout_s``."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not done():
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return bool(done())

    def play(self, seconds: float) -> None:
        """Plays on for a while."""
        self.until(lambda: False, seconds)

    def call(self, client: Client, request: Any) -> Any:
        """A service's answer, the scene playing on meanwhile."""
        if not client.wait_for_service(TIMEOUT_S):
            raise TimeoutError(f"{client.srv_name} is not there")
        future = client.call_async(request)
        if not self.until(future.done):
            raise TimeoutError(f"{client.srv_name} did not answer")
        return future.result()
