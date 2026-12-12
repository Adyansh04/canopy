/**
 * @file source_adapter.cpp
 * @brief Transforms for sources, the built-in source types and what they share.
 */

#include "canopy/node/sources/source_adapter.hpp"

#include <cmath>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <utility>

#include "canopy/node/sources/detail/builtin_sources.hpp"

namespace canopy
{

TfView::TfView(const tf2_ros::Buffer& buffer, std::string map_frame)
  : buffer_(&buffer)
  , map_frame_(std::move(map_frame))
{}

std::optional<Eigen::Isometry3d>
TfView::mapFrom(const std::string& frame, const builtin_interfaces::msg::Time& stamp) const
{
    try
    {
        return tf2::transformToEigen(
            buffer_->lookupTransform(map_frame_, frame, rclcpp::Time(stamp)));
    }
    catch (const std::exception&)
    {
        // tf2's lookup errors, and rclcpp::Time's for a stamp before time zero.
        return std::nullopt;
    }
}

void registerBuiltinSources(SourceRegistry& registry)
{
    registry.add("observations_3d", detail::makeObservations3d);
    registry.add("detections_3d", detail::makeDetections3d);
    registry.add("scan_view", detail::makeScanView);
}

namespace detail
{

std::span<const Eigen::Vector3f> mapPoints(
    const sensor_msgs::msg::PointCloud2& cloud, const Eigen::Isometry3d& map_from_cloud,
    ObservationBatch& batch)
{
    const auto has = [&cloud](const char* name) {
        return std::ranges::any_of(cloud.fields, [name](const auto& field) {
            return field.name == name && field.datatype == sensor_msgs::msg::PointField::FLOAT32;
        });
    };
    const std::size_t count = static_cast<std::size_t>(cloud.width) * cloud.height;
    if (count == 0 || !has("x") || !has("y") || !has("z"))
    {
        return {};
    }
    const std::span<Eigen::Vector3f>             points = batch.allocatePoints(count);
    const Eigen::Isometry3f                      pose   = map_from_cloud.cast<float>();
    std::size_t                                  kept   = 0;
    sensor_msgs::PointCloud2ConstIterator<float> x(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> y(cloud, "y");
    sensor_msgs::PointCloud2ConstIterator<float> z(cloud, "z");
    for (; x != x.end(); ++x, ++y, ++z)
    {
        if (std::isfinite(*x) && std::isfinite(*y) && std::isfinite(*z))
        {
            points[kept++] = pose * Eigen::Vector3f(*x, *y, *z);
        }
    }
    return points.first(kept);
}

float yawOf(const Eigen::Quaterniond& rotation)
{
    const Eigen::Vector3d heading = rotation * Eigen::Vector3d::UnitX();
    return static_cast<float>(std::atan2(heading.y(), heading.x()));
}

}  // namespace detail
}  // namespace canopy
