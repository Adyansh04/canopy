/**
 * @file mock_detector_node.cpp
 * @brief Cuts instance masks from simulator ground truth against the rendered depth.
 */

#include "canopy_perception/mock_detector_node.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include "canopy_perception/depth_history.hpp"
#include "canopy_perception/depth_image.hpp"
#include "canopy_perception/mask_overlay.hpp"
#include "canopy_perception/phrase.hpp"

namespace canopy_perception
{
namespace
{
/// Closer than this to the camera plane and the projection is not worth trusting.
constexpr double kMinProjectionDepthM = 0.01;

/// The name half of a "name=phrase" entry, or the whole thing when it carries no phrase.
std::string nameOf(const std::string& entry)
{
    const std::size_t split = entry.find('=');
    return split == std::string::npos ? entry : entry.substr(0, split);
}

}  // namespace

namespace
{

rclcpp::QoS sensorQos()
{
    return rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
}

rclcpp::QoS maskQos() { return rclcpp::QoS(rclcpp::KeepLast(2)).reliable().durability_volatile(); }

/// Headroom over the configured latency, so timer and camera drift cannot lose the frame.
constexpr double kDepthHistoryHeadroomS = 2.0;

constexpr std::size_t kMaxRequests = 64;

}  // namespace

MockDetector::MockDetector(const rclcpp::NodeOptions& options)
  : rclcpp::Node("mock_detector", options)
  // Sized from the latency: a shorter window would silently hand out the oldest frame instead.
  , depth_frames_(
        declare_parameter<double>("mock_latency_s", 0.0) + kDepthHistoryHeadroomS,
        /*tolerance_s=*/0.0)
{
    declare_parameter<std::vector<std::string>>("phrases", std::vector<std::string>{});
    latency_s_           = get_parameter("mock_latency_s").as_double();
    margin_m_            = declare_parameter<double>("mock_margin_m", 0.005);
    min_pixels_          = static_cast<int>(declare_parameter<int>("min_pixels", 50));
    const double rate_hz = declare_parameter<double>("mock_rate_hz", 10.0);
    const bool   still   = declare_parameter<bool>("still_frames", false);

    masks_pub_ =
        create_publisher<canopy_msgs::msg::InstanceMaskArray>("~/instance_masks", maskQos());
    truth_sub_ = create_subscription<vision_msgs::msg::Detection3DArray>(
        "object_poses",
        sensorQos(),
        [this](vision_msgs::msg::Detection3DArray::ConstSharedPtr truth) {
            onTruth(std::move(truth));
        });
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
        "depth/image_raw",
        sensorQos(),
        [this](sensor_msgs::msg::Image::ConstSharedPtr depth) { onDepth(std::move(depth)); });
    // Colour camera_info, whose frame the real detector stamps masks with; the depth optical
    // frame coincides with it in the URDF.
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        "camera_info",
        sensorQos(),
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr info) {
            camera_info_ = std::move(info);
        });

    // As the real detector: the masks over the colour frame, drawn only while someone watches.
    overlay_pub_ = create_publisher<sensor_msgs::msg::Image>("~/overlay", sensorQos());
    colour_sub_  = create_subscription<sensor_msgs::msg::Image>(
        "color/image_raw",
        sensorQos(),
        [this](sensor_msgs::msg::Image::ConstSharedPtr colour) { colour_ = std::move(colour); });

    if (still)
    {
        // Reliable and deep, as the real detector reads them: each is a view seen once.
        request_sub_ = create_subscription<canopy_msgs::msg::DetectRequest>(
            "still_request",
            rclcpp::QoS(rclcpp::KeepLast(kMaxRequests)).reliable(),
            [this](canopy_msgs::msg::DetectRequest::ConstSharedPtr request) {
                onRequest(std::move(request));
            });
    }
    timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / std::max(rate_hz, 0.1)),
        [this, still]() {
            if (still)
            {
                answerRequest();
            }
            else
            {
                answerStream();
            }
        });
}

void MockDetector::onTruth(vision_msgs::msg::Detection3DArray::ConstSharedPtr truth)
{
    truths_.push_back(std::move(truth));
    const double newest = DepthHistory::stampSeconds(truths_.back()->header);
    while (newest - DepthHistory::stampSeconds(truths_.front()->header) >
           latency_s_ + kDepthHistoryHeadroomS)
    {
        truths_.pop_front();
    }
}

void MockDetector::onDepth(sensor_msgs::msg::Image::ConstSharedPtr depth)
{
    depth_frames_.push(std::move(depth));
}

std::optional<canopy_msgs::msg::InstanceMask> MockDetector::maskFor(
    const vision_msgs::msg::Detection3D& detection, const sensor_msgs::msg::Image& depth,
    const std::string& phrase) const
{
    const Intrinsics intrinsics{ camera_info_->k[0],
                                 camera_info_->k[4],
                                 camera_info_->k[2],
                                 camera_info_->k[5] };
    const DepthView  view{ depth.data, depth.width, depth.height, depth.step };

    tf2::Quaternion orientation;
    tf2::fromMsg(detection.bbox.center.orientation, orientation);
    const tf2::Vector3    centre{ detection.bbox.center.position.x,
                               detection.bbox.center.position.y,
                               detection.bbox.center.position.z };
    const tf2::Vector3    half{ (0.5 * detection.bbox.size.x) + margin_m_,
                             (0.5 * detection.bbox.size.y) + margin_m_,
                             (0.5 * detection.bbox.size.z) + margin_m_ };
    const tf2::Quaternion into_object = orientation.inverse();

    // Nothing beyond the object's bounding sphere can belong to it, whatever its depth says.
    const double radius = half.length();
    // An object level with or behind the camera plane has no usable projection.
    if (!(centre.z() > kMinProjectionDepthM) || !std::isfinite(intrinsics.fx) ||
        !std::isfinite(intrinsics.fy))
    {
        return std::nullopt;
    }
    const double spread_x = (radius / centre.z()) * intrinsics.fx;
    const double spread_y = (radius / centre.z()) * intrinsics.fy;
    const double centre_u = ((centre.x() / centre.z()) * intrinsics.fx) + intrinsics.cx;
    const double centre_v = ((centre.y() / centre.z()) * intrinsics.fy) + intrinsics.cy;
    if (!std::isfinite(centre_u) || !std::isfinite(centre_v) || !std::isfinite(spread_x) ||
        !std::isfinite(spread_y))
    {
        return std::nullopt;
    }

    // Clamp as doubles before narrowing: casting an out-of-range double is undefined.
    const auto clamp = [](double value, double lo, double hi) {
        return static_cast<std::int64_t>(std::clamp(value, lo, hi));
    };
    const auto width  = static_cast<double>(depth.width);
    const auto height = static_cast<double>(depth.height);

    const auto x0 = static_cast<std::uint32_t>(clamp(std::floor(centre_u - spread_x), 0.0, width));
    const auto y0 = static_cast<std::uint32_t>(clamp(std::floor(centre_v - spread_y), 0.0, height));
    const auto x1 =
        static_cast<std::uint32_t>(clamp(std::ceil(centre_u + spread_x) + 1.0, 0.0, width));
    const auto y1 =
        static_cast<std::uint32_t>(clamp(std::ceil(centre_v + spread_y) + 1.0, 0.0, height));
    if (x1 <= x0 || y1 <= y0)
    {
        return std::nullopt;
    }

    // Cropped to the hits: the ROI sets the mask's centrality and edge-clipping in the best-view
    // score.
    std::vector<std::uint8_t> found(static_cast<std::size_t>(x1 - x0) * (y1 - y0), 0);
    std::uint32_t             hit_x0 = x1;
    std::uint32_t             hit_y0 = y1;
    std::uint32_t             hit_x1 = x0;
    std::uint32_t             hit_y1 = y0;
    int                       filled = 0;
    for (std::uint32_t v = y0; v < y1; ++v)
    {
        for (std::uint32_t u = x0; u < x1; ++u)
        {
            const double z = view.at(u, v);
            if (!std::isfinite(z) || z <= 0.0)
            {
                continue;
            }
            // A pixel belongs to the object only if the surface the sensor saw is inside its box.
            const tf2::Vector3 point{ (u - intrinsics.cx) * z / intrinsics.fx,
                                      (v - intrinsics.cy) * z / intrinsics.fy,
                                      z };
            const tf2::Vector3 local = tf2::quatRotate(into_object, point - centre);
            if (std::abs(local.x()) > half.x() || std::abs(local.y()) > half.y() ||
                std::abs(local.z()) > half.z())
            {
                continue;
            }
            found[(static_cast<std::size_t>(v - y0) * (x1 - x0)) + (u - x0)] = 255;
            hit_x0                                                           = std::min(hit_x0, u);
            hit_y0                                                           = std::min(hit_y0, v);
            hit_x1                                                           = std::max(hit_x1, u);
            hit_y1                                                           = std::max(hit_y1, v);
            ++filled;
        }
    }
    if (filled < min_pixels_)
    {
        return std::nullopt;
    }

    canopy_msgs::msg::InstanceMask out;
    out.label        = phrase;
    out.score        = detection.results.empty() ?
                           1.0F :
                           static_cast<float>(detection.results.front().hypothesis.score);
    out.roi.x_offset = hit_x0;
    out.roi.y_offset = hit_y0;
    out.roi.width    = hit_x1 - hit_x0 + 1;
    out.roi.height   = hit_y1 - hit_y0 + 1;
    out.data.assign(static_cast<std::size_t>(out.roi.width) * out.roi.height, 0);
    for (std::uint32_t v = 0; v < out.roi.height; ++v)
    {
        for (std::uint32_t u = 0; u < out.roi.width; ++u)
        {
            out.data[(static_cast<std::size_t>(v) * out.roi.width) + u] =
                found[(static_cast<std::size_t>(v + hit_y0 - y0) * (x1 - x0)) + (u + hit_x0 - x0)];
        }
    }
    return out;
}

void MockDetector::onRequest(canopy_msgs::msg::DetectRequest::ConstSharedPtr request)
{
    if (requests_.size() >= kMaxRequests)
    {
        requests_.pop_back();
    }
    const auto after =
        request->urgent ?
            std::ranges::find_if(requests_, [](const auto& waiting) { return !waiting->urgent; }) :
            requests_.end();
    requests_.insert(after, std::move(request));
}

void MockDetector::answerStream()
{
    // Re-read every pass, as the real detector does, so a tree's writes to `phrases` apply.
    const std::vector<std::string> phrases = get_parameter("phrases").as_string_array();
    if (phrases.empty())
    {
        return;
    }
    // The frame a detector with this latency would just have finished: old masks, old depth.
    if (const auto depth = depth_frames_.atOrBefore(now().seconds() - latency_s_))
    {
        publishMasks(*depth, phrases);
    }
}

void MockDetector::answerRequest()
{
    std::vector<std::string> phrases = get_parameter("phrases").as_string_array();
    if (phrases.empty())
    {
        requests_.clear();
        return;
    }
    if (requests_.empty() ||
        now().seconds() - DepthHistory::stampSeconds(requests_.front()->image.header) < latency_s_)
    {
        return;
    }
    const auto request = std::move(requests_.front());
    requests_.pop_front();
    if (request->only_also)
    {
        phrases.clear();
    }
    const std::size_t listed = phrases.size();
    for (const std::string& word : request->also)
    {
        const bool covered = std::any_of(
            phrases.begin(),
            phrases.begin() + static_cast<std::ptrdiff_t>(listed),
            [&word](const std::string& entry) { return narrows(nameOf(word), nameOf(entry)); });
        if (!covered)
        {
            phrases.push_back(word);
        }
    }
    const double stamp = DepthHistory::stampSeconds(request->image.header);
    const auto   depth = depth_frames_.atOrBefore(stamp);
    if (depth == nullptr || std::abs(DepthHistory::stampSeconds(depth->header) - stamp) > 1e-4)
    {
        RCLCPP_WARN_THROTTLE(
            get_logger(),
            *get_clock(),
            5000,
            "no depth frame for a keyframe %.2f s old: not answered",
            now().seconds() - stamp);
        return;
    }
    publishMasks(*depth, phrases);
}

void MockDetector::publishMasks(
    const sensor_msgs::msg::Image& depth, const std::vector<std::string>& phrases)
{
    if (truths_.empty() || camera_info_ == nullptr || depth.encoding != "32FC1")
    {
        return;
    }
    // Where the objects were when that frame was taken, not now.
    const double at = DepthHistory::stampSeconds(depth.header);
    const auto   truth =
        std::min_element(truths_.begin(), truths_.end(), [at](const auto& a, const auto& b) {
            return std::abs(DepthHistory::stampSeconds(a->header) - at) <
                   std::abs(DepthHistory::stampSeconds(b->header) - at);
        });

    canopy_msgs::msg::InstanceMaskArray masks;
    masks.header.stamp    = depth.header.stamp;
    masks.header.frame_id = camera_info_->header.frame_id;
    masks.image_width     = depth.width;
    masks.image_height    = depth.height;
    masks.model           = "mock";

    for (const vision_msgs::msg::Detection3D& detection : (*truth)->detections)
    {
        if (detection.results.empty())
        {
            continue;
        }
        const std::string& class_id = detection.results.front().hypothesis.class_id;
        // Takes the real detector's "name=phrase" entries too; only the name matters here.
        const auto match =
            std::find_if(phrases.begin(), phrases.end(), [&class_id](const std::string& entry) {
                return isInstanceOf(class_id, slugify(nameOf(entry)));
            });
        if (match == phrases.end())
        {
            continue;
        }
        std::optional<canopy_msgs::msg::InstanceMask> instance =
            maskFor(detection, depth, nameOf(*match));
        if (instance)
        {
            masks.instances.push_back(std::move(*instance));
        }
    }
    masks_pub_->publish(masks);
    publishOverlay(masks);
}

void MockDetector::publishOverlay(const canopy_msgs::msg::InstanceMaskArray& masks)
{
    if (overlay_pub_->get_subscription_count() == 0 || colour_ == nullptr ||
        colour_->width != masks.image_width || colour_->height != masks.image_height ||
        (colour_->encoding != "rgb8" && colour_->encoding != "bgr8"))
    {
        return;
    }
    sensor_msgs::msg::Image out = *colour_;
    cv::Mat                 rgb(
        static_cast<int>(out.height),
        static_cast<int>(out.width),
        CV_8UC3,
        out.data.data(),
        out.step);
    if (out.encoding == "bgr8")
    {
        cv::cvtColor(rgb, rgb, cv::COLOR_BGR2RGB);
        out.encoding = "rgb8";
    }
    drawMasks(rgb, masks);
    overlay_pub_->publish(out);
}

}  // namespace canopy_perception
