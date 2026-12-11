#ifndef CANOPY_PERCEPTION__MOCK_OBSERVATION_SOURCE_NODE_HPP_
#define CANOPY_PERCEPTION__MOCK_OBSERVATION_SOURCE_NODE_HPP_

/**
 * @file mock_observation_source_node.hpp
 * @brief A 3D detector stand-in: ground-truth boxes as canopy observations, with noise and dropout.
 *
 * Publishes canopy_msgs/Observation3DArray from a simulator's ground-truth boxes within range of a
 * sensor frame, so canopy's 3D sources are tested without a model. With field_of_view_rad 0 it
 * sees all around, as a LiDAR does, and needs no camera. SIMULATION ONLY: the robot has no
 * ground truth.
 */

#include <canopy_msgs/msg/observation3_d_array.hpp>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <string>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>

namespace canopy_perception
{

/**
 * @class MockObservationSource
 * @brief Subscribes to `truth` (vision_msgs/Detection3DArray) and publishes `observations_3d`.
 */
class MockObservationSource : public rclcpp::Node
{
public:
    explicit MockObservationSource(const rclcpp::NodeOptions& options);

private:
    void publishObservations();

    rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr truth_sub_;
    rclcpp::Publisher<canopy_msgs::msg::Observation3DArray>::SharedPtr  observations_pub_;
    rclcpp::TimerBase::SharedPtr                                        timer_;
    tf2_ros::Buffer                                                     tf_buffer_;
    tf2_ros::TransformListener                                          tf_listener_;
    vision_msgs::msg::Detection3DArray::ConstSharedPtr                  truth_;
    std::mt19937                                                        random_;
    std::string                                                         sensor_frame_;
    std::string                                                         source_;
    double                                                              range_m_{ 6.0 };
    double                                                              field_of_view_rad_{ 0.0 };
    double                                                              noise_m_{ 0.02 };
    double                                                              dropout_{ 0.1 };
};

}  // namespace canopy_perception

#endif  // CANOPY_PERCEPTION__MOCK_OBSERVATION_SOURCE_NODE_HPP_
