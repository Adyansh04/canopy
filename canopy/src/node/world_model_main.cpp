/**
 * @file world_model_main.cpp
 * @brief Runs the world model node on a single-threaded executor. It starts unconfigured: the
 * launch file configures and activates it, or `ros2 lifecycle set /canopy configure`, then
 * `activate`.
 */

#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "canopy/node/world_model_node.hpp"

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<canopy::WorldModelNode>();
    rclcpp::spin(node->get_node_base_interface());
    // Destroyed before shutdown so its final save still has a logger.
    node.reset();
    rclcpp::shutdown();
    return 0;
}
