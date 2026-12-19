#!/usr/bin/env python3
"""Runs the detector on keyframes against a slow stub segmentation service: a burst of keyframes,
more than the service answers in the time, comes back as one mask array per keyframe, in order,
and the queue drains to zero; one something waits for goes before those queued, and is searched for
its own words too. No model server, simulator or GPU.

Skipped where sam3_inference_msgs is not built, as in a workspace without sam3_inference.
"""

import time
import unittest

import launch_testing
import launch_testing.markers
import pytest
import rclpy
from launch import LaunchDescription
from launch_ros.actions import Node
from rclpy.node import Node as RclpyNode
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import UInt32

from canopy_msgs.msg import DetectRequest, InstanceMaskArray

try:
    from sam3_inference_msgs.msg import Segment
    from sam3_inference_msgs.srv import SegmentObjects
except ImportError:
    SegmentObjects = None

KEYFRAME_TOPIC = "/world_model/front/still_request"
MASK_TOPIC = "/detector/instance_masks"
QUEUE_TOPIC = "/detector/queue"
SERVICE = "/stub/segment_objects"
WIDTH, HEIGHT = 64, 48
#: Each answer takes this long, s: five keyframes arrive in far less.
ANSWER_S = 0.3
BURST = 5


@pytest.mark.launch_test
def generate_test_description():
    actions = []
    if SegmentObjects is not None:
        actions.append(
            Node(
                package="canopy_perception",
                executable="detector",
                name="detector",
                output="screen",
                remappings=[("still_request", KEYFRAME_TOPIC)],
                parameters=[
                    {
                        "segment_service": SERVICE,
                        "still_frames": True,
                        "phrases": ["ladder"],
                        "max_image_age_s": 300.0,
                        "box_threshold": 0.4,
                    }
                ],
            )
        )
    return LaunchDescription([*actions, launch_testing.actions.ReadyToTest()])


if SegmentObjects is None:
    # Nothing is launched: keep the launch up until the skipped tests have reported.
    launch_testing.markers.keep_alive(generate_test_description)


@unittest.skipIf(SegmentObjects is None, "sam3_inference_msgs is not built")
class TestKeyframeQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = RclpyNode("keyframe_queue_probe")
        cls.node.create_service(SegmentObjects, SERVICE, cls._answer)
        cls.keyframes = cls.node.create_publisher(
            DetectRequest,
            KEYFRAME_TOPIC,
            QoSProfile(depth=64, reliability=ReliabilityPolicy.RELIABLE),
        )
        cls.received = []
        cls.prompts = {}
        cls.node.create_subscription(
            InstanceMaskArray, MASK_TOPIC, lambda msg: cls.received.append(msg), 64
        )
        cls.queue = []
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        cls.node.create_subscription(
            UInt32, QUEUE_TOPIC, lambda msg: cls.queue.append(msg.data), latched
        )

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    @classmethod
    def _answer(cls, request, response):
        time.sleep(ANSWER_S)
        cls.prompts[cls._stamp(request.image)] = list(request.prompts)
        segment = Segment(label="ladder", score=0.9)
        segment.roi.x_offset, segment.roi.y_offset, segment.roi.width, segment.roi.height = (
            4,
            4,
            8,
            8,
        )
        segment.mask.height, segment.mask.width, segment.mask.step = 8, 8, 8
        segment.mask.encoding = "mono8"
        segment.mask.data = bytes([255]) * 64
        response.success = True
        response.header = request.image.header
        response.segments = [segment]
        return response

    @staticmethod
    def _stamp(image):
        return image.header.stamp.sec, image.header.stamp.nanosec

    def _keyframe(self, number, **request):
        image = Image(height=HEIGHT, width=WIDTH, encoding="rgb8", step=3 * WIDTH)
        image.header.stamp = self.node.get_clock().now().to_msg()
        image.header.stamp.nanosec = (image.header.stamp.nanosec // 1000) * 1000 + number
        image.header.frame_id = "front_color_optical_frame"
        image.data = bytes(HEIGHT * image.step)
        self.keyframes.publish(DetectRequest(image=image, **request))
        return self._stamp(image)

    def _spin_until(self, done, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not done():
            rclpy.spin_once(self.node, timeout_sec=0.1)
        return done()

    def setUp(self):
        self.received.clear()
        self.queue.clear()
        self.assertTrue(
            self._spin_until(lambda: self.keyframes.get_subscription_count() > 0, 30.0),
            "the detector never subscribed to the keyframes",
        )

    def _answers(self, count):
        self.assertTrue(
            self._spin_until(lambda: len(self.received) >= count, 30.0),
            f"{len(self.received)} of {count} keyframes came back",
        )
        return [self._stamp(masks) for masks in self.received]

    def test_every_keyframe_of_a_burst_is_segmented_in_order(self):
        stamps = [self._keyframe(i) for i in range(BURST)]
        self.assertEqual(self._answers(BURST), stamps)
        self.assertTrue(self._spin_until(lambda: self.queue and self.queue[-1] == 0, 10.0))
        self.assertGreater(max(self.queue), 1, "the burst never queued up")

    def test_an_urgent_keyframe_goes_first_and_is_searched_for_its_own_words(self):
        stamps = [self._keyframe(i) for i in range(BURST)]
        urgent = self._keyframe(BURST, also=["toy robot", "red ladder"], urgent=True)
        answers = self._answers(BURST + 1)
        # The first of the burst may be with the service already.
        self.assertLessEqual(answers.index(urgent), 1, answers)
        self.assertEqual([stamp for stamp in answers if stamp != urgent], stamps)
        self.assertEqual(self.prompts[urgent], ["ladder", "toy robot"])
        self.assertEqual(self.prompts[stamps[-1]], ["ladder"])


@launch_testing.post_shutdown_test()
@unittest.skipIf(SegmentObjects is None, "sam3_inference_msgs is not built")
class TestShutdown(unittest.TestCase):
    def test_processes_exit_cleanly(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
