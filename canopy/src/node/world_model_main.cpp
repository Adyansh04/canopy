/**
 * @file world_model_main.cpp
 * @brief Runs the world model node on two threads: one fuses, the other answers queries from
 * snapshots. It starts unconfigured: the launch file configures and activates it, or
 * `ros2 lifecycle set /canopy configure`, then `activate`.
 */

#include <memory>
#include <opencv2/core/utility.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <rclcpp/rclcpp.hpp>

#include "canopy/node/world_model_node.hpp"

int main(int argc, char** argv)
{
    // On maps and pictures this small OpenCV's own threads save nothing, and between calls they
    // spin: the same work takes several times the processor time.
    cv::setNumThreads(1);
    rclcpp::init(argc, argv);
    auto node = std::make_shared<canopy::WorldModelNode>();
    {
        // One thread per callback group: fusion, and the queries.
        rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
        executor.add_node(node->get_node_base_interface());
        executor.spin();
    }
    // Destroyed before shutdown so its final save still has a logger.
    node.reset();
    rclcpp::shutdown();
    return 0;
}
