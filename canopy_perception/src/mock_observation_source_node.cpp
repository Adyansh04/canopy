/**
 * @file mock_observation_source_node.cpp
 * @brief Ground-truth boxes within a sensor's reach, published as noisy 3D observations.
 */

#include "canopy_perception/mock_observation_source_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <tf2/exceptions.hpp>
#include <utility>

namespace canopy_perception
{

MockObservationSource::MockObservationSource(const rclcpp::NodeOptions& options)
  : rclcpp::Node("mock_observation_source", options)
  , tf_buffer_(get_clock())
  , tf_listener_(tf_buffer_)
  , random_(static_cast<std::mt19937::result_type>(declare_parameter<int>("seed", 7)))
  , sensor_frame_(declare_parameter<std::string>("sensor_frame", "base_footprint"))
  , source_(declare_parameter<std::string>("source", ""))
  , range_m_(declare_parameter<double>("range_m", 6.0))
  , field_of_view_rad_(declare_parameter<double>("field_of_view_rad", 0.0))
  , noise_m_(declare_parameter<double>("noise_m", 0.02))
  , dropout_(declare_parameter<double>("dropout", 0.1))
{
    const double rate_hz = declare_parameter<double>("rate_hz", 2.0);
    if (!(rate_hz > 0.0) || !(range_m_ > 0.0) || noise_m_ < 0.0 || dropout_ < 0.0 || dropout_ > 1.0)
    {
        throw std::invalid_argument(
            "mock_observation_source: rate_hz and range_m must be positive, noise_m not negative "
            "and dropout within 0..1");
    }
    truth_sub_ = create_subscription<vision_msgs::msg::Detection3DArray>(
        "truth",
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
        [this](vision_msgs::msg::Detection3DArray::ConstSharedPtr truth) {
            truth_ = std::move(truth);
        });
    // Reliable, as canopy's observations_3d source reads them.
    observations_pub_ = create_publisher<canopy_msgs::msg::Observation3DArray>(
        "observations_3d",
        rclcpp::QoS(rclcpp::KeepLast(10)).reliable());
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate_hz), [this] {
        publishObservations();
    });
}

void MockObservationSource::publishObservations()
{
    if (truth_ == nullptr)
    {
        return;
    }
    geometry_msgs::msg::TransformStamped sensor;
    try
    {
        sensor =
            tf_buffer_.lookupTransform(truth_->header.frame_id, sensor_frame_, tf2::TimePointZero);
    }
    catch (const tf2::TransformException&)
    {
        return;  // The sensor is not on TF yet.
    }
    const auto&  at = sensor.transform.translation;
    const auto&  q  = sensor.transform.rotation;
    const double yaw =
        std::atan2(2.0 * ((q.w * q.z) + (q.x * q.y)), 1.0 - (2.0 * ((q.y * q.y) + (q.z * q.z))));
    std::normal_distribution<double>       noise(0.0, std::max(noise_m_, 1e-12));
    std::uniform_real_distribution<double> chance(0.0, 1.0);

    canopy_msgs::msg::Observation3DArray array;
    array.header.stamp    = now();
    array.header.frame_id = truth_->header.frame_id;
    array.source          = source_;
    for (const auto& detection : truth_->detections)
    {
        if (detection.results.empty())
        {
            continue;
        }
        const auto&  centre = detection.bbox.center.position;
        const double dx     = centre.x - at.x;
        const double dy     = centre.y - at.y;
        if (std::hypot(dx, dy) > range_m_)
        {
            continue;
        }
        const double off = std::remainder(std::atan2(dy, dx) - yaw, 2.0 * std::numbers::pi);
        if (field_of_view_rad_ > 0.0 && std::abs(off) > 0.5 * field_of_view_rad_)
        {
            continue;
        }
        if (chance(random_) < dropout_)
        {
            continue;
        }
        canopy_msgs::msg::Observation3D observation;
        observation.label    = detection.results.front().hypothesis.class_id;
        observation.score    = static_cast<float>(detection.results.front().hypothesis.score);
        observation.has_box  = true;
        observation.box_pose = detection.bbox.center;
        if (noise_m_ > 0.0)
        {
            observation.box_pose.position.x += noise(random_);
            observation.box_pose.position.y += noise(random_);
            observation.box_pose.position.z += noise(random_);
        }
        observation.box_size = detection.bbox.size;
        array.observations.push_back(std::move(observation));
    }
    observations_pub_->publish(array);
}

}  // namespace canopy_perception
