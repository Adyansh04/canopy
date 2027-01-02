/**
 * @file passing.cpp
 * @brief People, and whatever else passes and never stays: kept off the map and out of the
 * pictures, and published as places that expire.
 */

#include <algorithm>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

using detail::colourImage;
using detail::middleOf;
using detail::point;
using detail::stampOf;

bool WorldModelNode::passes(std::string_view label) const
{
    return std::ranges::find(passing_labels_, label) != passing_labels_.end();
}

std::vector<HiddenArea> WorldModelNode::takePassers(
    const CameraFeed& camera, std::vector<MaskInput>& masks, const FrameInput& frame,
    const sensor_msgs::msg::Image::ConstSharedPtr& color)
{
    passers_sought_s_ = frame.stamp;
    std::map<std::string, std::vector<Sighting>> shown;
    std::vector<HiddenArea>                      hidden;
    const cv::Size                               size(frame.depth.width, frame.depth.height);
    std::erase_if(masks, [&](const MaskInput& mask) {
        if (!passes(mask.label))
        {
            return false;
        }
        hidden.push_back(hiddenArea(mask, size));
        if (isPicture(mask, frame.depth))
        {
            return true;  // Their shadow, or a poster.
        }
        if (const auto seen = liftMask(mask, frame, objects_.liftParams(), batch_))
        {
            shown[mask.label].push_back(
                { .at     = middleOf(seen->points),
                  .colour = color != nullptr ?
                                std::optional(colourSignature(colourImage(*color), mask)) :
                                std::nullopt });
        }
        return true;
    });
    // A frame that shows nobody says nothing of those another camera sees: they are left to expire.
    if (!shown.empty())
    {
        const Eigen::Vector2d viewer = frame.map_from_camera.translation().head<2>();
        for (auto& [label, sightings] : shown)
        {
            passers_->take(
                frame.stamp,
                label,
                static_cast<RobotId>(camera.robot),
                std::move(sightings),
                viewer);
        }
        publishPassers();
    }
    return hidden;
}

void WorldModelNode::passObservations()
{
    bool any = false;
    batch_.leaveOut([&](const Observation& seen) {
        if (!passes(seen.label))
        {
            return false;
        }
        if (seen.box || !seen.points.empty())
        {
            const Eigen::Vector2d at =
                seen.box ? Eigen::Vector2d(seen.box->centre.head<2>().cast<double>()) :
                           middleOf(seen.points);
            passers_->take(
                seen.stamp,
                seen.label,
                seen.robot,
                { Sighting{ .at = at, .colour = seen.colour } },
                seen.sensor_origin.head<2>().cast<double>());
            any = true;
        }
        return true;
    });
    if (any)
    {
        publishPassers();
    }
}

void WorldModelNode::forgetPassers()
{
    if (passers_->forget(now().seconds()))
    {
        publishPassers();
    }
}

void WorldModelNode::publishPassers()
{
    seen_passers_ = std::make_shared<const std::vector<Passer>>(passers_->seen());
    canopy_msgs::msg::PasserArray passing;
    passing.header.stamp    = now();
    passing.header.frame_id = map_frame_;
    for (const Passer& passer : passers_->seen())
    {
        canopy_msgs::msg::Passer& out = passing.passers.emplace_back();
        out.id                        = passer.id;
        out.label                     = passer.label;
        out.position   = point(passer.tracker.at()->x(), passer.tracker.at()->y(), 0.0);
        out.velocity.x = passer.tracker.velocity().x();
        out.velocity.y = passer.tracker.velocity().y();
        out.last_seen  = stampOf(passer.tracker.seenAt());
        out.robot      = robots_[passer.robot].id;
    }
    passing_pub_->publish(passing);
}

std::optional<std::string>
WorldModelNode::whoPasses(const WorldSnapshot& snapshot, const std::string& query) const
{
    // By whole words: a personal computer is nobody.
    const std::vector<std::string> words = wordsOf(query);
    const auto asked = std::ranges::find_if(passing_labels_, [&](const std::string& label) {
        return !std::ranges::search(words, wordsOf(label)).empty() ||
               !std::ranges::search(words, wordsOf(label + "s")).empty();
    });
    if (asked == passing_labels_.end())
    {
        return std::nullopt;
    }
    std::string seen;
    for (const Passer& passer : *snapshot.passers)
    {
        if (passer.label != *asked)
        {
            continue;
        }
        const Eigen::Vector2d& at   = *passer.tracker.at();
        const Room*            room = snapshot.roomAt(at.x(), at.y());
        seen += std::format(
            "{}one at ({:.1f}, {:.1f}){} {:.0f} s ago",
            seen.empty() ? "" : ", ",
            at.x(),
            at.y(),
            room != nullptr ? " in " + room->id + " " + roomWord(room->name, room->type) : "",
            now().seconds() - passer.tracker.seenAt());
    }
    if (!seen.empty())
    {
        return std::format("a {} passes and is on no map; seen: {}", *asked, seen);
    }
    const double sought_s = passers_sought_s_;
    return std::format(
        "a {} passes and is on no map; {}",
        *asked,
        sought_s > 0.0 ? std::format(
                             "none was in sight when a camera last looked, {:.0f} s ago",
                             std::max(now().seconds() - sought_s, 0.0)) :
                         "no camera has looked yet");
}

}  // namespace canopy
