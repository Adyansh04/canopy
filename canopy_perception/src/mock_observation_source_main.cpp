/**
 * @file mock_observation_source_main.cpp
 * @brief Entry point for the stand-in 3D detector.
 */
#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "canopy_perception/mock_observation_source_node.hpp"

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<canopy_perception::MockObservationSource>(rclcpp::NodeOptions()));
    rclcpp::shutdown();
    return 0;
}
