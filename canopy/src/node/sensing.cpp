/**
 * @file sensing.cpp
 * @brief Camera frames in: stillness, the robot's and cameras' poses, and the coverage each depth
 * frame credits.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <tf2_eigen/tf2_eigen.hpp>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/detail/tracing.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

using detail::seconds;

namespace
{

/// The heading of a quaternion about z.
double yawOf(const geometry_msgs::msg::Quaternion& q)
{
    return std::atan2(2.0 * ((q.w * q.z) + (q.x * q.y)), 1.0 - (2.0 * ((q.y * q.y) + (q.z * q.z))));
}

/// Seconds between held camera frames: 0.1, or wider so that 64 frames span @p history_s.
double spacing(double history_s) { return std::max(0.1, history_s / 64.0); }

/// How far back every frame is held for the masks of a moving camera, s, and how many at most.
constexpr double      kEveryFrameS = 1.0;
constexpr std::size_t kEveryFrame  = 32;

}  // namespace

WorldModelNode::CameraFeed::CameraFeed(std::string feed_name, bool credits_coverage, double history_s)
  : name(std::move(feed_name))
  , coverage(credits_coverage)
  // The 64 held span history_s: a frame per 0.1 s, or sparser for a longer history, which a slow
  // detector's late masks need. From a still robot the frame kept beside a dropped one is the same
  // view: a match within the spacing, not just the frame's own stamp.
  , depth_history(history_s, spacing(history_s), 64, spacing(history_s))
  , color_history(history_s, spacing(history_s), 64, spacing(history_s))
  // On the move only a mask's own frame will do.
  , every_depth(kEveryFrameS, detail::kSameViewS, kEveryFrame, 0.0)
  , every_color(kEveryFrameS, detail::kSameViewS, kEveryFrame, 0.0)
{}

void WorldModelNode::onColor(CameraFeed& camera, sensor_msgs::msg::Image::ConstSharedPtr color)
{
    // Judged once its transforms are in (takeKeyframes), and only for a detector that reads them.
    if (camera.keyframesRead())
    {
        camera.pending_color.push_back(color);
        while (camera.pending_color.size() > 32)
        {
            camera.pending_color.pop_front();
        }
    }
    if (camera.on_the_move)
    {
        camera.every_color.push(color);
    }
    camera.color_history.push(std::move(color));
}

void WorldModelNode::onDepth(CameraFeed& camera, sensor_msgs::msg::Image::ConstSharedPtr depth)
{
    if (camera.on_the_move)
    {
        camera.every_depth.push(depth);
    }
    if (!camera.depth_history.push(depth))
    {
        return;  // Coverage needs no more frames than masks do.
    }
    camera.pending_depth.push_back(std::move(depth));
    while (camera.pending_depth.size() > 16)
    {
        camera.pending_depth.pop_front();
        ++depth_tally_.dropped;
    }
}

void WorldModelNode::onCameraInfo(
    CameraFeed& camera, const sensor_msgs::msg::CameraInfo::ConstSharedPtr& info)
{
    if (info->k[0] <= 0.0 || info->k[4] <= 0.0)
    {
        return;
    }
    const Intrinsics intrinsics{ info->k[0],
                                 info->k[4],
                                 info->k[2],
                                 info->k[5],
                                 static_cast<int>(info->width),
                                 static_cast<int>(info->height) };
    if (!camera.intrinsics || !(*camera.intrinsics == intrinsics))
    {
        camera.intrinsics = intrinsics;
        camera.model.reset();
    }
}

void WorldModelNode::onOdometry(
    std::size_t robot, const nav_msgs::msg::Odometry::ConstSharedPtr& odometry)
{
    std::deque<MotionSample>& motion = robots_[robot].motion;
    const double              stamp  = seconds(odometry->header.stamp);
    // Kept in stamp order for the window search in stillOver: a late sample is dropped.
    if (!motion.empty() && stamp < motion.back().stamp_s)
    {
        return;
    }
    const auto& where = odometry->pose.pose;
    const auto& twist = odometry->twist.twist;
    motion.push_back({ .stamp_s = stamp,
                       .x       = where.position.x,
                       .y       = where.position.y,
                       .yaw     = yawOf(where.orientation),
                       .vx      = twist.linear.x,
                       .vy      = twist.linear.y,
                       .wz      = twist.angular.z });
    while (motion.front().stamp_s < stamp - 30.0)
    {
        motion.pop_front();
    }
}

bool WorldModelNode::wasStill(std::size_t robot, double stamp) const
{
    return !require_stillness_ ||
           stillOver(robots_[robot].motion, stamp, settle_s_, still_linear_, still_angular_);
}

bool WorldModelNode::wasSteady(std::size_t robot, double stamp) const
{
    return steadyOver(
        robots_[robot].motion,
        stamp,
        settle_s_,
        moving_max_turn_rate_,
        moving_max_tf_age_s_);
}

bool WorldModelNode::viewStill(const std::string& frame, double stamp) const
{
    if (!require_stillness_)
    {
        return true;
    }
    // The window's start, middle and end: a tilt still settling moves one of them.
    const auto stamps = settleStamps(stamp, settle_s_);
    if (!stamps)
    {
        return false;
    }
    std::array<Eigen::Isometry3d, 3> poses;
    for (std::size_t i = 0; i < poses.size(); ++i)
    {
        const auto pose =
            mapFrom(frame, rclcpp::Time(static_cast<std::int64_t>((*stamps)[i] * 1e9)));
        if (!pose)
        {
            return false;
        }
        poses.at(i) = *pose;
    }
    return viewHeld(poses, still_view_rad_, still_linear_ * settle_s_);
}

bool WorldModelNode::cameraStill(
    const CameraFeed& camera, const std::string& frame, double stamp) const
{
    // An arm moves its camera while the base stands.
    return wasStill(camera.robot, stamp) && (!camera.mount_moves || viewStill(frame, stamp));
}

std::optional<Eigen::Isometry3d>
WorldModelNode::mapFrom(const std::string& frame, const builtin_interfaces::msg::Time& stamp) const
{
    try
    {
        return tf2::transformToEigen(
            tf_buffer_.lookupTransform(map_frame_, frame, rclcpp::Time(stamp)));
    }
    catch (const std::exception&)
    {
        // tf2's lookup errors, and rclcpp::Time's for a stamp before time zero.
        return std::nullopt;
    }
}

std::optional<Pose2D> WorldModelNode::robotPose(std::size_t robot) const
{
    try
    {
        const auto transform =
            tf_buffer_.lookupTransform(map_frame_, robots_[robot].base_frame, tf2::TimePointZero);
        return Pose2D{ transform.transform.translation.x,
                       transform.transform.translation.y,
                       yawOf(transform.transform.rotation) };
    }
    catch (const tf2::TransformException&)
    {
        return std::nullopt;
    }
}

std::optional<DepthImage> WorldModelNode::depthView(const sensor_msgs::msg::Image& image)
{
    const std::size_t pixels = static_cast<std::size_t>(image.width) * image.height;
    if (image.encoding == "32FC1")
    {
        if (image.step % sizeof(float) != 0 ||
            image.data.size() < static_cast<std::size_t>(image.step) * image.height)
        {
            return std::nullopt;
        }
        return DepthImage{ reinterpret_cast<const float*>(image.data.data()),
                           static_cast<int>(image.width),
                           static_cast<int>(image.height),
                           image.step / sizeof(float) };
    }
    if (image.encoding == "16UC1")
    {
        // The real D435i: millimetres, 0 for no return.
        if (image.step < 2U * image.width ||
            image.data.size() < static_cast<std::size_t>(image.step) * image.height)
        {
            return std::nullopt;
        }
        depth_scratch_.resize(pixels);
        for (std::uint32_t v = 0; v < image.height; ++v)
        {
            for (std::uint32_t u = 0; u < image.width; ++u)
            {
                std::uint16_t millimetres = 0;
                std::memcpy(
                    &millimetres,
                    image.data.data() + (static_cast<std::size_t>(v) * image.step) +
                        (static_cast<std::size_t>(u) * 2U),
                    sizeof(millimetres));
                depth_scratch_[(static_cast<std::size_t>(v) * image.width) + u] =
                    millimetres == 0 ? std::nanf("") : 1e-3F * static_cast<float>(millimetres);
            }
        }
        return DepthImage{ depth_scratch_.data(),
                           static_cast<int>(image.width),
                           static_cast<int>(image.height),
                           image.width };
    }
    RCLCPP_WARN_ONCE(get_logger(), "depth encoding '%s' is not handled", image.encoding.c_str());
    return std::nullopt;
}

void WorldModelNode::updateCameraModel(
    CameraFeed& camera, const std::string& frame, const builtin_interfaces::msg::Time& stamp)
{
    if (!camera.intrinsics || (camera.model && !camera.mount_moves))
    {
        return;
    }
    // A mount that moves is read where it is held, not at every pose an arm passes through.
    if (camera.mount_moves && !viewStill(frame, seconds(stamp)))
    {
        return;
    }
    try
    {
        const Eigen::Isometry3d base_from_camera = tf2::transformToEigen(
            tf_buffer_.lookupTransform(robots_[camera.robot].base_frame, frame, rclcpp::Time(stamp)));
        const CameraModel model = cameraModelOf(base_from_camera, *camera.intrinsics);
        if (camera.model && sameMount(*camera.model, model))
        {
            return;
        }
        camera.model = model;
        camera.frame = frame;
        // A robot's planner predicts with its cameras whose depth credits coverage, once each is
        // known.
        std::vector<CameraModel> models;
        for (const CameraFeed& known : cameras_)
        {
            if (known.robot == camera.robot && known.coverage && known.model)
            {
                models.push_back(*known.model);
            }
        }
        onPlanner([this, robot = camera.robot, models = std::move(models)]() mutable {
            planners_[robot].planner.setCameras(std::move(models));
        });
        RCLCPP_INFO(
            get_logger(),
            "camera '%s': %.2f m up, pitched %.1f deg down, %.0f deg off the base's heading, "
            "%.1f x %.1f deg",
            camera.name.c_str(),
            model.height,
            model.pitch * 180.0 / M_PI,
            model.yaw * 180.0 / M_PI,
            model.horizontal_fov * 180.0 / M_PI,
            model.vertical_fov * 180.0 / M_PI);
    }
    catch (const tf2::TransformException& error)
    {
        // Tried again with the next frame.
        RCLCPP_DEBUG(get_logger(), "camera mount not on TF yet: %s", error.what());
    }
}

void WorldModelNode::integratePending()
{
    if (cells_.empty())
    {
        return;
    }
    const double horizon = now().seconds() - tf_wait_s_;
    for (CameraFeed& camera : cameras_)
    {
        if (!camera.intrinsics)
        {
            continue;
        }
        while (!camera.pending_depth.empty() &&
               seconds(camera.pending_depth.front()->header.stamp) <= horizon)
        {
            const auto depth = camera.pending_depth.front();
            camera.pending_depth.pop_front();
            const double stamp = seconds(depth->header.stamp);
            updateCameraModel(camera, depth->header.frame_id, depth->header.stamp);
            if (!camera.coverage)
            {
                continue;
            }
            if (!cameraStill(camera, depth->header.frame_id, stamp))
            {
                ++depth_tally_.moving;
                continue;
            }
            const auto started = std::chrono::steady_clock::now();
            const auto pose    = mapFrom(depth->header.frame_id, depth->header.stamp);
            const auto view    = depthView(*depth);
            if (!pose || !view)
            {
                ++depth_tally_.no_pose;
                continue;
            }
            if (coverage_.integrate(*view, *camera.intrinsics, *pose, stamp) > 0)
            {
                dirty_ = true;
            }
            ++depth_tally_.used;
            depth_timing_.record(std::chrono::steady_clock::now() - started);
        }
        takeKeyframes(camera, horizon);
        while (!camera.pending_masks.empty() &&
               seconds(camera.pending_masks.front()->header.stamp) <= horizon)
        {
            const auto masks = camera.pending_masks.front();
            camera.pending_masks.pop_front();
            const auto started = std::chrono::steady_clock::now();
            if (takeTracked(camera, *masks))
            {
                continue;
            }
            integrateMasks(camera, *masks);
            mask_timing_.record(std::chrono::steady_clock::now() - started);
            trace::batchFused(
                camera.name.c_str(),
                seconds(masks->header.stamp),
                static_cast<std::uint32_t>(masks->instances.size()),
                static_cast<std::uint32_t>(objects_.objects().size()));
        }
    }
}

}  // namespace canopy
