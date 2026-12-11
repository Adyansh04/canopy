"""Stands in for canopy and Nav2 for test_explore_tree: two viewpoints, then done.

Serves canopy's next_viewpoint, report_viewpoint, clean_up and save, and Nav2's navigate_to_pose,
spin and backup (Nav2's tree nodes refuse to load without their servers), each finishing at once,
and prints one line per call for the test to read.
"""

import rclpy
from nav2_msgs.action import BackUp, NavigateToPose, Spin
from rclpy.action import ActionServer
from rclpy.executors import ExternalShutdownException
from std_srvs.srv import Trigger

from canopy_msgs.srv import NextViewpoint, ReportViewpoint


class Stub:
    """canopy's services and Nav2's actions on one node."""

    def __init__(self, node):
        self.asked = 0
        node.create_service(NextViewpoint, "/canopy/next_viewpoint", self.next_viewpoint)
        node.create_service(ReportViewpoint, "/canopy/report_viewpoint", self.report)
        node.create_service(Trigger, "/canopy/clean_up", self.trigger("clean_up"))
        node.create_service(Trigger, "/canopy/save", self.trigger("save"))
        self.walks = ActionServer(node, NavigateToPose, "navigate_to_pose", self.walk)
        self.spins = ActionServer(node, Spin, "spin", self.spin)
        self.backups = ActionServer(node, BackUp, "backup", self.back_up)

    def next_viewpoint(self, request, response):
        self.asked += 1
        if self.asked <= 2:
            response.status = NextViewpoint.Response.STATUS_VIEWPOINT
            response.viewpoint_id = self.asked
            response.pose.header.frame_id = "map"
            response.pose.pose.position.x = float(self.asked)
            response.pose.pose.orientation.w = 1.0
            response.headings = [0.0, 1.5]
            response.kind = NextViewpoint.Response.KIND_COVERAGE
        else:
            response.status = NextViewpoint.Response.STATUS_DONE
        print(f"next_viewpoint {self.asked} strategy='{request.strategy}'", flush=True)
        return response

    def report(self, request, response):
        print(f"report {request.viewpoint_id} reached={request.reached}", flush=True)
        return response

    def trigger(self, name):
        def answer(_request, response):
            print(name, flush=True)
            response.success = True
            return response

        return answer

    def walk(self, goal):
        x = goal.request.pose.pose.position.x
        print(f"walk to {x:.1f}", flush=True)
        goal.succeed()
        return NavigateToPose.Result()

    def spin(self, goal):
        print(f"spin {goal.request.target_yaw:.2f}", flush=True)
        goal.succeed()
        return Spin.Result()

    def back_up(self, goal):
        print("back up", flush=True)
        goal.succeed()
        return BackUp.Result()


def main():
    rclpy.init()
    node = rclpy.create_node("stub_canopy_and_nav2")
    Stub(node)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.try_shutdown()
        except RuntimeError:
            if rclpy.ok():
                raise


if __name__ == "__main__":
    main()
