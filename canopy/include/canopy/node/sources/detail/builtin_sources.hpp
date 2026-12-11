#ifndef CANOPY__NODE__SOURCES__DETAIL__BUILTIN_SOURCES_HPP_
#define CANOPY__NODE__SOURCES__DETAIL__BUILTIN_SOURCES_HPP_

/**
 * @file builtin_sources.hpp
 * @brief The factories registerBuiltinSources() adds, and what they share. Not part of the
 *        public API.
 */

#include <Eigen/Geometry>
#include <memory>
#include <rclcpp/time.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <span>

#include "canopy/node/sources/source_adapter.hpp"

namespace canopy::detail
{

[[nodiscard]] std::unique_ptr<SourceAdapter> makeObservations3d(const Params& params);
[[nodiscard]] std::unique_ptr<SourceAdapter> makeDetections3d(const Params& params);
[[nodiscard]] std::unique_ptr<SourceAdapter> makeScanView(const Params& params);

/// A stamp in seconds.
[[nodiscard]] inline double seconds(const builtin_interfaces::msg::Time& stamp)
{
    return rclcpp::Time(stamp).seconds();
}

/**
 * @brief A cloud's finite points moved into the map frame, held by @p batch; read in place.
 * @return The points, map frame, m; empty when the cloud has no float x, y, z fields.
 */
[[nodiscard]] std::span<const Eigen::Vector3f> mapPoints(
    const sensor_msgs::msg::PointCloud2& cloud, const Eigen::Isometry3d& map_from_cloud,
    ObservationBatch& batch);

/// The yaw about the map's z axis of an orientation, rad.
[[nodiscard]] float yawOf(const Eigen::Quaterniond& rotation);

}  // namespace canopy::detail

#endif  // CANOPY__NODE__SOURCES__DETAIL__BUILTIN_SOURCES_HPP_
