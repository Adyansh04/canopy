#ifndef CANOPY__NODE__DETAIL__NODE_SUPPORT_HPP_
#define CANOPY__NODE__DETAIL__NODE_SUPPORT_HPP_

/**
 * @file node_support.hpp
 * @brief Time, pose, point and picture conversions the node's sources share. Not part of the public
 *        API.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <opencv2/imgproc.hpp>

#include "canopy/node/world_model_node.hpp"

namespace canopy::detail
{

/// @p stamp in seconds.
inline double seconds(const builtin_interfaces::msg::Time& stamp)
{
    return static_cast<double>(stamp.sec) + (1e-9 * stamp.nanosec);
}

/// @p seconds as a message stamp. One from before the clock's start, as a world saved in an
/// earlier simulated run has, reads as the start.
inline builtin_interfaces::msg::Time stampOf(double seconds)
{
    return rclcpp::Time(static_cast<std::int64_t>(std::max(seconds, 0.0) * 1e9));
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

/// @p area of an rgb8 or bgr8 image as BGR, or empty for any other encoding.
inline cv::Mat bgrArea(const sensor_msgs::msg::Image& image, cv::Rect area)
{
    area &= cv::Rect(0, 0, static_cast<int>(image.width), static_cast<int>(image.height));
    if ((image.encoding != "rgb8" && image.encoding != "bgr8") || area.empty() ||
        image.data.size() < static_cast<std::size_t>(image.step) * image.height)
    {
        return {};
    }
    // Copied row by row: the message is const, and the area is all that is kept.
    cv::Mat out(area.height, area.width, CV_8UC3);
    for (int row = 0; row < area.height; ++row)
    {
        std::memcpy(
            out.ptr<std::uint8_t>(row),
            image.data.data() + (static_cast<std::size_t>(area.y + row) * image.step) +
                (static_cast<std::size_t>(area.x) * 3U),
            static_cast<std::size_t>(area.width) * 3U);
    }
    if (image.encoding == "rgb8")
    {
        cv::cvtColor(out, out, cv::COLOR_RGB2BGR);
    }
    return out;
}

/// All of an rgb8 or bgr8 image as BGR, or empty for any other encoding.
inline cv::Mat bgrImage(const sensor_msgs::msg::Image& image)
{
    return bgrArea(
        image,
        cv::Rect(0, 0, static_cast<int>(image.width), static_cast<int>(image.height)));
}

}  // namespace canopy::detail

#endif  // CANOPY__NODE__DETAIL__NODE_SUPPORT_HPP_
