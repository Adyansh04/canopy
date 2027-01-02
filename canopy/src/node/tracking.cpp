/**
 * @file tracking.cpp
 * @brief Keeps one thing in sight on request: has the detectors look for it alone, frame after
 * frame, and says where it is.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"
#include "canopy/observations/colour_signature.hpp"

namespace canopy
{

using detail::colourImage;
using detail::kSameStampS;
using detail::kSameViewS;
using detail::maskInputs;
using detail::middleOf;
using detail::seconds;

namespace
{

/// How long a target is kept in sight for whoever does not say, s.
constexpr double kTrackS = 10.0;

/// The speed from which a target faces the way it moves, m/s; a slower one faces away from the viewer.
constexpr double kMovingMps = 0.2;

/// What hangs together of a mask and covers this much of it may be the target.
constexpr double kPartShare = 0.15;

}  // namespace

void WorldModelNode::onTrack(
    const canopy_msgs::srv::Track::Request::SharedPtr&  request,
    const canopy_msgs::srv::Track::Response::SharedPtr& response)
{
    if (request->target.empty())
    {
        tracking_.reset();
        response->success = true;
        return;
    }
    const auto robot = robotNamed(request->robot);
    if (!robot)
    {
        response->message = noRobot(request->robot);
        return;
    }
    if (!(request->for_s >= 0.0F))
    {
        response->message = "for_s must be 0 or more";
        return;
    }
    if (std::ranges::none_of(cameras_, [&](const CameraFeed& camera) {
            return camera.robot == *robot && camera.keyframesRead();
        }))
    {
        response->message = "no detector takes frames to look in (still_frames) from its cameras";
        return;
    }
    if (!tracking_ || tracking_->target != request->target || tracking_->robot != *robot)
    {
        std::string                    label = request->target;
        std::optional<Eigen::Vector2d> start;
        const auto                     snapshot = world();
        for (const auto& object : snapshot->objects)
        {
            if (snapshot->shown(*object) && objectId(object->id) == request->target)
            {
                label = object->label();
                start = object->box_centre.head<2>();
            }
        }
        tracking_.emplace(Tracking{ .target  = request->target,
                                    .label   = std::move(label),
                                    .robot   = *robot,
                                    .until_s = 0.0,
                                    .tracker = TargetTracker(track_params_, start) });
        for (CameraFeed& camera : cameras_)
        {
            camera.tracked.reset();
        }
    }
    const double for_s = request->for_s > 0.0F ? static_cast<double>(request->for_s) : kTrackS;
    tracking_->until_s = now().seconds() + for_s;
    response->label    = tracking_->label;
    response->success  = true;
}

bool WorldModelNode::trackWants(const CameraFeed& camera, double stamp)
{
    if (tracking_ && now().seconds() > tracking_->until_s)
    {
        tracking_.reset();
    }
    return tracking_ && tracking_->robot == camera.robot &&
           (!camera.tracked || stamp - camera.tracked->stamp_s > track_answer_s_);
}

void WorldModelNode::askTracked(
    CameraFeed& camera, const sensor_msgs::msg::Image::ConstSharedPtr& color)
{
    const double stamp = seconds(color->header.stamp);
    const auto   depth = camera.depth_history.at(stamp, kSameViewS);
    const auto   pose = depth ? mapFrom(depth->header.frame_id, depth->header.stamp) : std::nullopt;
    if (!pose)
    {
        return;  // The next frame is asked about instead.
    }
    camera.tracked =
        Keyframe{ .stamp_s         = stamp,
                  .color           = color,
                  .depth           = depth,
                  .map_from_camera = *pose,
                  .map_from_base   = mapFrom(robots_[camera.robot].base_frame, color->header.stamp),
                  .body            = bodyAt(camera.robot, color->header.stamp) };
    std::erase_if(camera.track_asked, [&](double asked) {
        return stamp - asked > keyframe_max_age_s_;
    });
    camera.track_asked.push_back(stamp);
    auto detect       = std::make_unique<canopy_msgs::msg::DetectRequest>();
    detect->image     = *color;
    detect->also      = { tracking_->label };
    detect->only_also = true;
    detect->urgent    = true;
    camera.request_pub->publish(std::move(detect));
}

bool WorldModelNode::takeTracked(CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray& masks)
{
    const double stamp = seconds(masks.header.stamp);
    const auto   same  = [stamp](double asked) { return std::abs(asked - stamp) <= kSameStampS; };
    if (std::erase_if(camera.track_asked, same) == 0)
    {
        return false;
    }
    // Late, or for an earlier target. The detector was asked for that target alone: whoever stands
    // in view, and all else, is missing from its answer, so it is no frame for the map either.
    if (!camera.tracked || !same(camera.tracked->stamp_s))
    {
        return true;
    }
    const Keyframe frame = std::move(*camera.tracked);
    camera.tracked.reset();
    const auto view = depthView(*frame.depth);
    if (!tracking_ || !camera.intrinsics || !view || masks.image_width != frame.depth->width ||
        masks.image_height != frame.depth->height)
    {
        return true;
    }
    const FrameInput input{ .stamp           = frame.stamp_s,
                            .depth           = *view,
                            .intrinsics      = *camera.intrinsics,
                            .map_from_camera = frame.map_from_camera,
                            .base_from_map   = frame.map_from_base ?
                                                   std::optional(frame.map_from_base->inverse()) :
                                                   std::nullopt };
    LiftParams       lift = objects_.liftParams();
    lift.max_depth        = track_max_depth_;
    const auto own        = ownPlaces(camera.robot, frame.body);
    const auto margin_m   = static_cast<float>(robots_[camera.robot].self_margin_m);
    batch_.clear();
    TargetTracker& tracker = tracking_->tracker;
    // Of a target half hidden a mask may cover more of the wall behind: where it should be tells
    // which part of the mask it is. Until it was seen once, the mask itself has to tell.
    std::vector<Sighting>    parts;
    std::vector<Sighting>    shown;    // One for each mask.
    std::vector<std::size_t> mask_of;  // For each part, its mask's place in shown.
    for (const MaskInput& mask : maskInputs(masks))
    {
        if (mask.label != tracking_->label)
        {
            continue;
        }
        const auto        colour = colourSignature(colourImage(*frame.color), mask);
        const std::size_t place  = shown.size();
        const auto covers = liftParts(mask, input, lift, batch_, tracker.at() ? kPartShare : 1.0);
        if (covers.size() == 1 && passes(tracking_->label) && isPicture(mask, *view))
        {
            continue;  // Somebody's shadow, where a wall hides them.
        }
        for (const Observation& part : covers)
        {
            if (!holdsAny(part.points, own, margin_m))
            {
                parts.push_back({ .at = middleOf(part.points), .colour = colour });
                mask_of.push_back(place);
                shown.resize(place + 1, parts.back());
            }
        }
    }
    const Eigen::Vector2d viewer =
        frame.map_from_base.value_or(frame.map_from_camera).translation().head<2>();
    const auto taken = tracker.take(frame.stamp_s, parts, viewer);
    if (taken)
    {
        shown[mask_of[*taken]] = parts[*taken];
    }
    if (passes(tracking_->label) && !shown.empty())
    {
        passers_->take(
            frame.stamp_s,
            tracking_->label,
            static_cast<RobotId>(camera.robot),
            std::move(shown),
            viewer);
        publishPassers();
    }
    if (taken)
    {
        const Eigen::Vector2d facing =
            tracker.velocity().norm() > kMovingMps ? tracker.velocity() : *tracker.at() - viewer;
        const double                    half = 0.5 * std::atan2(facing.y(), facing.x());
        geometry_msgs::msg::PoseStamped tracked;
        tracked.header.stamp       = masks.header.stamp;
        tracked.header.frame_id    = map_frame_;
        tracked.pose.position.x    = tracker.at()->x();
        tracked.pose.position.y    = tracker.at()->y();
        tracked.pose.orientation.z = std::sin(half);
        tracked.pose.orientation.w = std::cos(half);
        tracked_pub_->publish(tracked);
    }
    return true;
}

std::vector<Eigen::Vector3f>
WorldModelNode::ownPlaces(std::size_t robot, const BodyPoints& body) const
{
    std::vector<Eigen::Vector3f> own;
    for (const std::string& name : robots_[robot].self_frames)
    {
        if (const auto at = body.find(name); at != body.end())
        {
            own.emplace_back(at->second.cast<float>());
        }
    }
    return own;
}

}  // namespace canopy
