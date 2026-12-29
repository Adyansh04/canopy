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
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <span>
#include <utility>
#include <vector>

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

/// Two stamps nearer than this are one frame's, s: seconds as a double lose the last nanoseconds.
inline constexpr double kSameStampS = 1e-4;

/// Frames of one camera, colour and depth, this close in time show the same even on the move, s.
inline constexpr double kSameViewS = 0.02;

/// An rgb8 or bgr8 image's pixels where they are, or none for any other encoding.
inline ColourImage colourImage(const sensor_msgs::msg::Image& image)
{
    const bool coloured = (image.encoding == "rgb8" || image.encoding == "bgr8") &&
                          image.data.size() >= static_cast<std::size_t>(image.step) * image.height;
    return coloured ? ColourImage{ .data       = image.data.data(),
                                   .width      = static_cast<int>(image.width),
                                   .height     = static_cast<int>(image.height),
                                   .step       = image.step,
                                   .blue_first = image.encoding == "bgr8" } :
                      ColourImage{};
}

/// The middle of what a sensor sees of a thing, on the floor; @p points holds at least one.
inline Eigen::Vector2d middleOf(std::span<const Eigen::Vector3f> points)
{
    const Eigen::Vector3f sum =
        std::accumulate(points.begin(), points.end(), Eigen::Vector3f(Eigen::Vector3f::Zero()));
    return (sum / static_cast<float>(points.size())).head<2>().cast<double>();
}

/// The masks of a detector's answer whose pixels are all there; they stay in @p masks.
inline std::vector<MaskInput> maskInputs(const canopy_msgs::msg::InstanceMaskArray& masks)
{
    std::vector<MaskInput> inputs;
    inputs.reserve(masks.instances.size());
    for (const auto& instance : masks.instances)
    {
        if (instance.data.size() !=
            static_cast<std::size_t>(instance.roi.width) * instance.roi.height)
        {
            continue;
        }
        MaskInput input;
        input.label     = instance.label;
        input.score     = instance.score;
        input.x         = static_cast<int>(instance.roi.x_offset);
        input.y         = static_cast<int>(instance.roi.y_offset);
        input.width     = static_cast<int>(instance.roi.width);
        input.height    = static_cast<int>(instance.roi.height);
        input.mask      = instance.data.data();
        input.embedding = instance.embedding;
        inputs.push_back(std::move(input));
    }
    return inputs;
}

}  // namespace canopy::detail

#endif  // CANOPY__NODE__DETAIL__NODE_SUPPORT_HPP_
