/**
 * @file mock_observation_source_node.cpp
 * @brief Ground-truth boxes within a sensor's reach, published as noisy 3D observations.
 */

#include "canopy_perception/mock_observation_source_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <stdexcept>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2/exceptions.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <utility>

#include "canopy_perception/cloud_box.hpp"
#include "canopy_perception/phrase.hpp"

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
  , labels_(declare_parameter<std::vector<std::string>>("labels", std::vector<std::string>{}))
  , min_points_(declare_parameter<std::int64_t>("min_points", 0))
  , box_margin_m_(declare_parameter<double>("box_margin_m", 0.05))
  , floor_clearance_m_(declare_parameter<double>("floor_clearance_m", 0.05))
{
    const double rate_hz = declare_parameter<double>("rate_hz", 2.0);
    if (!(rate_hz > 0.0) || !(range_m_ > 0.0) || noise_m_ < 0.0 || dropout_ < 0.0 ||
        dropout_ > 1.0 || min_points_ < 0 || box_margin_m_ < 0.0 || floor_clearance_m_ < 0.0)
    {
        throw std::invalid_argument(
            "mock_observation_source: rate_hz and range_m must be positive, noise_m, min_points, "
            "box_margin_m and floor_clearance_m not negative, and dropout within 0..1");
    }
    for (const std::string& label : labels_)
    {
        label_slugs_.push_back(slugify(label));
        if (label_slugs_.back().empty())
        {
            throw std::invalid_argument(
                "mock_observation_source: labels has an entry with no letters or digits: '" +
                label + "'");
        }
    }
    truth_sub_ = create_subscription<vision_msgs::msg::Detection3DArray>(
        "truth",
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
        [this](vision_msgs::msg::Detection3DArray::ConstSharedPtr truth) {
            truth_ = std::move(truth);
        });
    if (min_points_ > 0)
    {
        cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "cloud",
            rclcpp::SensorDataQoS().keep_last(1),
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) {
                cloud_ = std::move(cloud);
            });
    }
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
    std::vector<std::array<float, 3>> points;
    if (min_points_ > 0)
    {
        points = cloudIn(truth_->header.frame_id);
        if (points.empty())
        {
            return;  // Nothing is seen before the LiDAR's cloud is.
        }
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
        const std::string label = labelOf(detection.results.front().hypothesis.class_id);
        if (label.empty())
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
        if (min_points_ > 0)
        {
            const auto&       pose = detection.bbox.center;
            const OrientedBox body{
                .centre   = { pose.position.x, pose.position.y, pose.position.z },
                .rotation = { pose.orientation.w,
                              pose.orientation.x,
                              pose.orientation.y,
                              pose.orientation.z },
                .size     = { detection.bbox.size.x, detection.bbox.size.y, detection.bbox.size.z },
            };
            if (countPointsInBox(points, body, box_margin_m_, floor_clearance_m_) < min_points_)
            {
                continue;
            }
        }
        if (chance(random_) < dropout_)
        {
            continue;
        }
        canopy_msgs::msg::Observation3D observation;
        observation.label    = label;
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

std::string MockObservationSource::labelOf(const std::string& class_id) const
{
    if (labels_.empty())
    {
        return class_id;
    }
    for (std::size_t i = 0; i < labels_.size(); ++i)
    {
        if (isInstanceOf(class_id, label_slugs_[i]))
        {
            return labels_[i];
        }
    }
    return {};
}

std::vector<std::array<float, 3>> MockObservationSource::cloudIn(const std::string& frame)
{
    std::vector<std::array<float, 3>> points;
    if (cloud_ == nullptr)
    {
        return points;
    }
    geometry_msgs::msg::TransformStamped to_frame;
    try
    {
        to_frame = tf_buffer_.lookupTransform(frame, cloud_->header.frame_id, tf2::TimePointZero);
    }
    catch (const tf2::TransformException&)
    {
        return points;  // The LiDAR is not on TF yet.
    }
    tf2::Transform transform;
    tf2::fromMsg(to_frame.transform, transform);
    points.reserve(static_cast<std::size_t>(cloud_->width) * cloud_->height);
    sensor_msgs::PointCloud2ConstIterator<float> x(*cloud_, "x");
    sensor_msgs::PointCloud2ConstIterator<float> y(*cloud_, "y");
    sensor_msgs::PointCloud2ConstIterator<float> z(*cloud_, "z");
    for (; x != x.end(); ++x, ++y, ++z)
    {
        if (!std::isfinite(*x) || !std::isfinite(*y) || !std::isfinite(*z))
        {
            continue;
        }
        const tf2::Vector3 at = transform * tf2::Vector3(*x, *y, *z);
        points.push_back(
            { static_cast<float>(at.x()), static_cast<float>(at.y()), static_cast<float>(at.z()) });
    }
    return points;
}

}  // namespace canopy_perception
