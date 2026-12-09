#ifndef CANOPY__NODE__DETAIL__NODE_SUPPORT_HPP_
#define CANOPY__NODE__DETAIL__NODE_SUPPORT_HPP_

/**
 * @file node_support.hpp
 * @brief Time, pose and point conversions the node's sources share. Not part of the public API.
 */

#include <cmath>

#include "canopy/node/world_model_node.hpp"

namespace canopy::detail
{

/// @p stamp in seconds.
inline double seconds(const builtin_interfaces::msg::Time& stamp)
{
    return static_cast<double>(stamp.sec) + (1e-9 * stamp.nanosec);
}

inline geometry_msgs::msg::Pose poseOf(double x, double y, double z, double yaw)
{
    geometry_msgs::msg::Pose pose;
    pose.position.x    = x;
    pose.position.y    = y;
    pose.position.z    = z;
    pose.orientation.z = std::sin(0.5 * yaw);
    pose.orientation.w = std::cos(0.5 * yaw);
    return pose;
}

inline geometry_msgs::msg::Point point(double x, double y, double z)
{
    geometry_msgs::msg::Point out;
    out.x = x;
    out.y = y;
    out.z = z;
    return out;
}

}  // namespace canopy::detail

#endif  // CANOPY__NODE__DETAIL__NODE_SUPPORT_HPP_
