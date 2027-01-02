/**
 * @file detections.cpp
 * @brief Keyframes out to the detector, its masks into objects, and the crops and room views kept.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tuple>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/detail/tracing.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

using detail::bgrArea;
using detail::colourImage;
using detail::maskInputs;
using detail::seconds;
using detail::stampOf;

namespace
{

/// A detection with this share of its mask under the robot's own is a part of the robot.
constexpr double kOwnPart = 0.8;

/// How old a picture a detector has looked at may be to show the room the robot stands in, s.
constexpr double kRoomViewAge = 5.0;

/// The direction of @p to from @p from, rad.
double bearingTo(const Eigen::Vector2d& from, const Eigen::Vector2d& to)
{
    return std::atan2(to.y() - from.y(), to.x() - from.x());
}

}  // namespace

void WorldModelNode::takeKeyframes(CameraFeed& camera, double horizon)
{
    // A detector that died would pin its keyframes, depth and all, for good.
    mask_tally_.dropped +=
        static_cast<int>(eraseOlder(camera.keyframes, horizon, keyframe_max_age_s_));
    while (!camera.pending_color.empty() &&
           seconds(camera.pending_color.front()->header.stamp) <= horizon)
    {
        const auto color = camera.pending_color.front();
        camera.pending_color.pop_front();
        const double stamp = seconds(color->header.stamp);
        if (trackWants(camera, stamp))
        {
            askTracked(camera, color);
            continue;  // One answer a stamp: the next frame serves the map.
        }
        if (!wasStill(camera.robot, stamp))
        {
            continue;
        }
        if (!viewStill(color->header.frame_id, stamp))
        {
            ++views_moving_;
            continue;
        }
        const auto          view = mapFrom(color->header.frame_id, color->header.stamp);
        const auto          base = mapFrom(robots_[camera.robot].base_frame, color->header.stamp);
        const KeyframeRule& rule = keyframeRuleOf(camera);
        Look*               planned = lookFrom(camera.robot, base);
        const bool          needed  = planned != nullptr && planned->wants(camera.place, stamp);
        const bool          asked   = lookWants(camera, stamp);
        if (!view || !camera.given.due(*view, stamp, rule, needed || asked))
        {
            continue;
        }
        const auto depth = camera.depth_history.at(stamp);
        const auto pose =
            depth ? mapFrom(depth->header.frame_id, depth->header.stamp) : std::nullopt;
        if (!pose)
        {
            continue;  // The next frame of this view is tried instead.
        }
        camera.keyframes.push_back({ .stamp_s         = stamp,
                                     .color           = color,
                                     .depth           = depth,
                                     .map_from_camera = *pose,
                                     .map_from_base   = base,
                                     .body = bodyAt(camera.robot, color->header.stamp) });
        while (camera.keyframes.size() > keyframe_max_)
        {
            camera.keyframes.pop_front();
            ++mask_tally_.dropped;
        }
        camera.given.take(*view, stamp, rule);
        noteKept(camera, stamp);
        for (ActiveLook& look : looks_)
        {
            if (look.look.wants(camera.place, stamp))
            {
                look.look.sent(camera.place, stamp);
            }
        }
        if (needed)
        {
            planned->sent(camera.place, stamp);
        }
        ++keyframes_taken_;
        ++keyframes_published_;
        if (camera.still_pub->get_subscription_count() > 0)
        {
            camera.still_pub->publish(*color);
        }
        if (camera.request_pub->get_subscription_count() > 0)
        {
            auto detect   = std::make_unique<canopy_msgs::msg::DetectRequest>();
            detect->image = *color;
            detect->also  = wordsFor(camera);
            detect->also.insert(detect->also.end(), passing_labels_.begin(), passing_labels_.end());
            detect->urgent = asked || (needed && robots_[camera.robot].planned_look->awaited);
            camera.request_pub->publish(std::move(detect));
        }
    }
}

void WorldModelNode::noteKept(CameraFeed& camera, double stamp)
{
    camera.kept_s = std::max(camera.kept_s, stamp);
    double since  = camera.kept_s;
    for (const CameraFeed& other : cameras_)
    {
        // One that no detector reads keeps none, and is not waited for.
        if (other.robot == camera.robot && (other.keyframesRead() || std::isfinite(other.kept_s)))
        {
            since = std::min(since, other.kept_s);
        }
    }
    if (std::isfinite(since))
    {
        std_msgs::msg::Header looked;
        looked.stamp    = stampOf(since);
        looked.frame_id = robots_[camera.robot].base_frame;
        looked_pub_->publish(looked);
    }
}

void WorldModelNode::onMasks(
    CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray::ConstSharedPtr& masks)
{
    // Held like depth: a fast detector answers before its frame's transform, or the frame itself,
    // has arrived here. Empty ones too: finding nothing is how an object that has gone is noticed.
    trace::observationReceived(
        camera.name.c_str(),
        seconds(masks->header.stamp),
        static_cast<std::uint32_t>(masks->instances.size()));
    camera.pending_masks.push_back(masks);
    while (camera.pending_masks.size() > keyframe_max_)
    {
        camera.pending_masks.pop_front();
        ++mask_tally_.dropped;
    }
}

void WorldModelNode::integrateMasks(
    CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray& masks)
{
    if (!camera.intrinsics)
    {
        return;
    }
    const double                            stamp = seconds(masks.header.stamp);
    sensor_msgs::msg::Image::ConstSharedPtr depth;
    sensor_msgs::msg::Image::ConstSharedPtr color;
    std::optional<Eigen::Isometry3d>        pose;
    std::optional<Eigen::Isometry3d>        base;
    FrameMotion                             motion = FrameMotion::kStill;
    BodyPoints                              body;
    // A keyframe's masks use the depth and poses kept with it, however late they come back.
    const auto keyframe = std::ranges::find_if(camera.keyframes, [stamp](const Keyframe& kept) {
        return std::abs(kept.stamp_s - stamp) < detail::kSameStampS;
    });
    const bool streamed = keyframe == camera.keyframes.end();
    if (!streamed)
    {
        depth = keyframe->depth;
        color = keyframe->color;
        pose  = keyframe->map_from_camera;
        base  = keyframe->map_from_base;
        body  = std::move(keyframe->body);
        camera.keyframes.erase(keyframe);
    }
    else
    {
        if (!cameraStill(camera, masks.header.frame_id, stamp))
        {
            // Too loose in pose to place what it sees, it still shows what is gone and what is new.
            if (!wasSteady(camera.robot, stamp))
            {
                ++mask_tally_.moving;
                return;
            }
            motion = FrameMotion::kMoving;
        }
        if (paceOf(camera.robot) == Pace::kRoutine &&
            !takesStreamed(camera, masks.header.frame_id, stamp, motion))
        {
            ++mask_tally_.idle;
            return;
        }
        camera.on_the_move = true;
        const bool moving  = motion == FrameMotion::kMoving;
        depth              = (moving ? camera.every_depth : camera.depth_history).at(stamp);
        if (depth == nullptr)
        {
            ++mask_tally_.no_depth;
            return;
        }
        pose  = mapFrom(depth->header.frame_id, depth->header.stamp);
        base  = mapFrom(robots_[camera.robot].base_frame, masks.header.stamp);
        body  = bodyAt(camera.robot, masks.header.stamp);
        color = (moving ? camera.every_color : camera.color_history).at(stamp);
    }
    auto view = depthView(*depth);
    if (!pose || !view || masks.image_width != depth->width || masks.image_height != depth->height)
    {
        ++mask_tally_.no_pose;
        return;
    }
    ++mask_tally_.used;
    rememberWords(camera, masks);
    for (const auto& [frame_name, at] : body)
    {
        objects_.setHandInFrame(frame_name, at);
    }
    const auto own          = ownPlaces(camera.robot, body);
    const auto own_margin_m = static_cast<float>(robots_[camera.robot].self_margin_m);

    std::vector<MaskInput> inputs = maskInputs(masks);
    const Intrinsics&      k      = *camera.intrinsics;
    FrameInput             frame{ .stamp           = stamp,
                                  .depth           = *view,
                                  .intrinsics      = k,
                                  .map_from_camera = *pose,
                                  .base_from_map = base ? std::optional(base->inverse()) : std::nullopt };
    // One batch per frame: each mask lifted through the frame's depth, and the frame itself,
    // which shows what is gone.
    batch_.clear();
    const std::vector<HiddenArea> hidden = takePassers(camera, inputs, frame, color);
    if (!hidden.empty())
    {
        // What stands behind somebody is not seen, and what is not seen is not gone.
        view        = without(*view, hidden, passing_depth_);
        frame.depth = *view;
    }
    const LiftParams                        lift = objects_.liftParams();
    std::vector<std::optional<Observation>> lifted(inputs.size());
    std::vector<std::size_t>                own_masks;
    for (std::size_t slot = 0; slot < inputs.size(); ++slot)
    {
        lifted[slot] = liftMask(inputs[slot], frame, lift, batch_);
        // Around its own arm or hand, it is the robot, whatever a detector takes it for, but for
        // the table the hand is at.
        if (lifted[slot] && !objects_.isSupport(inputs[slot].label) &&
            holdsAny(lifted[slot]->points, own, own_margin_m))
        {
            lifted[slot].reset();
            own_masks.push_back(slot);
        }
    }
    std::vector<std::size_t> lifted_from;  // The mask behind each observation.
    for (std::size_t slot = 0; slot < inputs.size(); ++slot)
    {
        std::optional<Observation>& observation = lifted[slot];
        // A detector gives a hand one mask, and each of its fingers another.
        if (!observation || std::ranges::any_of(own_masks, [&](std::size_t whole) {
                return coveredShare(inputs[slot], inputs[whole]) >= kOwnPart;
            }))
        {
            continue;
        }
        observation->source = camera.source;
        observation->motion = motion;
        observation->crop   = CropView{ .x            = inputs[slot].x,
                                        .y            = inputs[slot].y,
                                        .width        = inputs[slot].width,
                                        .height       = inputs[slot].height,
                                        .image_width  = k.width,
                                        .image_height = k.height,
                                        .cx           = static_cast<float>(k.cx),
                                        .cy           = static_cast<float>(k.cy) };
        if (motion == FrameMotion::kStill && color != nullptr)
        {
            observation->colour = colourSignature(colourImage(*color), inputs[slot]);
        }
        batch_.add(*observation);
        lifted_from.push_back(slot);
    }
    DepthView seen{ .source           = camera.source,
                    .stamp            = stamp,
                    .depth            = *view,
                    .intrinsics       = k,
                    .map_from_camera  = *pose,
                    .motion           = motion,
                    .credits_coverage = false };
    batch_.add(SourceView{ seen });
    const FusionOutcome fused = objects_.integrate(batch_, stamp);
    if (!fused.shift.isApprox(Eigen::Isometry3d::Identity()))
    {
        seen.map_from_camera = fused.shift * *pose;
        ++mask_tally_.realigned;
        RCLCPP_INFO_THROTTLE(
            get_logger(),
            *get_clock(),
            5000,
            "%s was %.2f m and %.1f deg beside where the things it saw are mapped: put right",
            camera.name.c_str(),
            (seen.map_from_camera.translation() - pose->translation()).norm(),
            Eigen::AngleAxisd(fused.shift.linear()).angle() * 180.0 / std::numbers::pi);
    }
    dirty_         = true;
    camera.fused_s = stamp;
    askSources(fused.missed);
    publishEvents(fused.events);
    if (motion == FrameMotion::kStill)
    {
        noteLooked(camera, stamp, base, streamed, fused);
    }
    for (const std::string& label : objects_.takeDropped())
    {
        RCLCPP_INFO(get_logger(), "dropped a '%s' nothing confirmed", label.c_str());
    }

    const Eigen::Vector2d eye = seen.map_from_camera.translation().head<2>();
    for (std::size_t index = 0; color != nullptr && index < fused.outcomes.size(); ++index)
    {
        const ObservationOutcome& outcome = fused.outcomes[index];
        const MappedObject*       object =
            outcome.view_score > 0.0 ? std::as_const(objects_).find(outcome.object) : nullptr;
        if (object == nullptr)
        {
            continue;
        }
        const double bearing = bearingTo(object->box_centre, eye);
        if ((outcome.best_view || crops_.wants(object->id, outcome.view_score, bearing)) &&
            !isForgotten(stamp, object->box_centre))
        {
            storeCrop(*object, *color, inputs[lifted_from[index]], outcome.view_score, bearing);
        }
    }
    // An object no mask has outlined, from a LiDAR or a 3D detector, takes its crop from the first
    // still frame that shows it whole; the describer then names it as any other.
    if (motion == FrameMotion::kStill && color != nullptr)
    {
        cropUnseen(seen, *color);
    }
    coverage_.setSurfaces(objects_.surfaces());
    if (motion == FrameMotion::kStill && !isForgotten(seen))
    {
        keepView(camera, seen, color, hidden);
        camera.shown = ShownFrame{ .stamp_s = stamp,
                                   .color   = color,
                                   .hidden  = hidden,
                                   .from    = seen.map_from_camera.translation().head<2>() };
        double& due  = robots_[camera.robot].room_view_due_s;
        if (color != nullptr && std::abs(stamp - due) < kRoomViewAge)
        {
            due = -std::numeric_limits<double>::infinity();
            pictureRoom(*camera.shown);
        }
    }
}

void WorldModelNode::cropUnseen(const DepthView& view, const sensor_msgs::msg::Image& color)
{
    int taken = 0;
    for (const MappedObject& object : std::as_const(objects_).objects())
    {
        if (taken >= kCropsPerFrame || object.state != ObjectState::kActive ||
            !objects_.confirmed(object) || crops_.contains(object.id) ||
            isForgotten(view.stamp, object.box_centre))
        {
            continue;
        }
        const auto shown = objects_.silhouette(object, view, describe_min_crop_);
        if (!shown)
        {
            continue;
        }
        MaskInput input;
        input.label               = object.label();
        input.x                   = shown->x;
        input.y                   = shown->y;
        input.width               = shown->width;
        input.height              = shown->height;
        input.mask                = shown->mask.data();
        const Eigen::Vector2d eye = view.map_from_camera.translation().head<2>();
        // Any view a mask gives counts for more.
        storeCrop(object, color, input, 0.0, bearingTo(object.box_centre, eye));
        ++taken;
    }
}

void WorldModelNode::storeCrop(
    const MappedObject& object, const sensor_msgs::msg::Image& color, const MaskInput& mask,
    double score, double bearing)
{
    // A sliver seen at the image edge is not worth describing: shown little, a small VLM
    // invents something.
    if (std::min(mask.width, mask.height) < describe_min_crop_)
    {
        return;
    }
    const int pad = std::max(8, std::max(mask.width, mask.height) / 8);
    const cv::Rect area(mask.x - pad, mask.y - pad, mask.width + (2 * pad), mask.height + (2 * pad));
    cv::Mat crop = bgrArea(color, area);
    if (crop.empty())
    {
        return;
    }
    // The mask's own pixels on grey, the margin keeping the outline whole: the robot's arms hang
    // into the camera's view, and a describer shown them names them instead.
    const cv::Rect kept =
        area & cv::Rect(0, 0, static_cast<int>(color.width), static_cast<int>(color.height));
    for (int row = 0; row < crop.rows; ++row)
    {
        auto*     pixel = crop.ptr<cv::Vec3b>(row);
        const int v     = kept.y + row - mask.y;
        for (int col = 0; col < crop.cols; ++col)
        {
            const int u = kept.x + col - mask.x;
            if (u < 0 || v < 0 || u >= mask.width || v >= mask.height ||
                mask.mask[(static_cast<std::size_t>(v) * mask.width) + u] == 0)
            {
                pixel[col] = cv::Vec3b(128, 128, 128);
            }
        }
    }
    // Encoded on the saver's thread; a full queue drops this view, and a later one comes along.
    std::ignore = saver_worker_->post([this, id = object.id, crop, score, bearing] {
        auto jpeg = std::make_shared<std::vector<std::uint8_t>>();
        cv::imencode(".jpg", crop, *jpeg, { cv::IMWRITE_JPEG_QUALITY, 85 });
        postCompletion([this, id, jpeg, score, bearing] {
            keepCrop(id, { .jpeg = jpeg, .score = score, .bearing = bearing });
        });
    });
}

void WorldModelNode::storeRoomView(std::size_t robot)
{
    const double now_s = now().seconds();
    // Its first camera listed that has colour: a room is typed from one view per stop. With people
    // to hide it is a picture a detector has looked at, taken here.
    for (const CameraFeed& camera : cameras_)
    {
        if (camera.robot != robot)
        {
            continue;
        }
        if (passing_labels_.empty())
        {
            const auto pose  = robotPose(robot);
            const auto color = camera.color_history.atOrBefore(now_s);
            if (pose && color != nullptr)
            {
                pictureRoom({ .stamp_s = now_s,
                              .color   = color,
                              .hidden  = {},
                              .from    = { pose->x, pose->y } });
                return;
            }
        }
        else if (camera.shown && now_s - camera.shown->stamp_s < kRoomViewAge)
        {
            pictureRoom(*camera.shown);
            return;
        }
    }
    // The detector still has this stop's frame: its answer brings the picture.
    robots_[robot].room_view_due_s = now_s;
}

void WorldModelNode::pictureRoom(const ShownFrame& shown)
{
    const Room* room = rooms_.byLabel(rooms_.labelAt(shown.from.x(), shown.from.y()));
    if (room == nullptr || shown.color == nullptr)
    {
        return;
    }
    cv::Mat view = detail::bgrImage(*shown.color);
    if (view.empty())
    {
        return;
    }
    blur(view, shown.hidden);
    // Pixels past the describer's own limit would only cost memory and bandwidth.
    const double scale =
        static_cast<double>(describe_view_max_px_) / std::max(view.cols, view.rows);
    if (scale < 1.0)
    {
        cv::resize(view, view, cv::Size(), scale, scale, cv::INTER_AREA);
    }
    // Encoded on the saver's thread; a full queue drops this view, and a later stop takes another.
    std::ignore = saver_worker_->post([this, room_id = room->id, view] {
        auto jpeg = std::make_shared<std::vector<std::uint8_t>>();
        cv::imencode(".jpg", view, *jpeg, { cv::IMWRITE_JPEG_QUALITY, 85 });
        postCompletion([this, room_id, jpeg] { keepRoomView(room_id, std::move(*jpeg)); });
    });
}

}  // namespace canopy
