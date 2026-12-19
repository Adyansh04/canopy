/**
 * @file handling.cpp
 * @brief What robots report they did to objects, and where their hands and arms are.
 */

#include <algorithm>
#include <format>
#include <limits>
#include <string>
#include <tf2_eigen/tf2_eigen.hpp>
#include <utility>

#include "canopy/node/world_model_node.hpp"
#include "canopy_perception/phrase.hpp"

namespace canopy
{

namespace
{

/// How far from the hand an object a pick names in words may stand, m: the hand has lifted it, and
/// the map may be off by the localiser's drift.
constexpr double kPickReach = 0.6;

}  // namespace

WorldModelNode::BodyPoints
WorldModelNode::bodyAt(std::size_t robot, const builtin_interfaces::msg::Time& stamp) const
{
    BodyPoints points;
    const auto add = [&](const std::string& frame) {
        if (const auto pose = mapFrom(frame, stamp))
        {
            points.insert_or_assign(frame, pose->translation());
        }
    };
    for (const std::string& frame : robots_[robot].self_frames)
    {
        add(frame);
    }
    for (const HeldObject& held : objects_.held())
    {
        add(held.hand);
    }
    return points;
}

void WorldModelNode::carryHeld()
{
    std::vector<std::string> hands;
    for (const HeldObject& held : objects_.held())
    {
        hands.push_back(held.hand);
    }
    for (const std::string& hand : hands)
    {
        // The latest transform there is: where the object is shown, not where it was seen.
        if (const auto pose = mapFrom(hand, builtin_interfaces::msg::Time()))
        {
            objects_.carry(hand, pose->translation());
        }
    }
}

int WorldModelNode::pickedObject(
    const canopy_msgs::srv::ReportHandling::Request& request, const Eigen::Vector3d& at) const
{
    const auto snapshot = world();
    for (const auto& object : snapshot->objects)
    {
        if (snapshot->shown(*object) && objectId(object->id) == request.object_id)
        {
            return object->id;
        }
    }
    if (request.words.empty())
    {
        return 0;
    }
    ObjectQuery query;
    query.text          = request.words;
    query.now_s         = now().seconds();
    query.near          = at.head<2>();
    query.near_radius_m = kPickReach;
    const auto matches  = runQuery(*snapshot, query, room_types_, search_);
    const auto unheld   = [](const SearchMatch& match) { return match.object->held_by.empty(); };
    const auto best     = std::ranges::find_if(matches, unheld);
    if (best == matches.end() || best->score < search_.found_score)
    {
        return 0;
    }
    // Of those the words fit as well as the best, the hand has the nearest.
    const auto taken =
        std::ranges::min_element(best, matches.end(), {}, [&](const SearchMatch& match) {
            return unheld(match) && match.score >= best->score - kScoreTie ?
                       (match.object->box_centre - at.head<2>()).squaredNorm() :
                       std::numeric_limits<double>::infinity();
        });
    return taken->object->id;
}

void WorldModelNode::onReportHandling(
    const canopy_msgs::srv::ReportHandling::Request::SharedPtr&  request,
    const canopy_msgs::srv::ReportHandling::Response::SharedPtr& response)
{
    using Request    = canopy_msgs::srv::ReportHandling::Request;
    const auto robot = robotNamed(request->robot);
    if (!robot)
    {
        response->message = std::format("no robot '{}'", request->robot);
        return;
    }
    const auto hand = mapFrom(request->hand_frame, builtin_interfaces::msg::Time());
    if (!hand)
    {
        response->message = std::format("no transform from the map to '{}'", request->hand_frame);
        return;
    }
    const Eigen::Vector3d at    = hand->translation();
    const double          stamp = now().seconds();
    int                   id    = 0;
    if (request->action == Request::PICKED)
    {
        if (request->object_id.empty() && request->words.empty())
        {
            response->message = "which object? object_id or words";
            return;
        }
        id                         = pickedObject(*request, at);
        const MappedObject* object = std::as_const(objects_).find(id);
        // For want of words, one nobody mapped is called by the id it was given.
        std::string words =
            request->words.empty() && !objects_.knows(id) ? request->object_id : request->words;
        // Words that only say more about its label would give one kind of thing two names.
        if (object != nullptr && canopy_perception::narrows(words, object->label()))
        {
            words.clear();
        }
        id                = objects_.pickUp({ .id    = id,
                                              .words = std::move(words),
                                              .hand  = request->hand_frame,
                                              .robot = robots_[*robot].id.empty() ? "robot" : robots_[*robot].id,
                                              .at    = at,
                                              .stamp = stamp });
        response->message = std::format("{} is in {}", objectId(id), request->hand_frame);
    }
    else if (request->action == Request::PLACED || request->action == Request::LOST)
    {
        objects_.carry(request->hand_frame, at);
        id = request->action == Request::PLACED ? objects_.putDown(request->hand_frame, stamp) :
                                                  objects_.lose(request->hand_frame, stamp);
        if (id == 0)
        {
            response->message = request->hand_frame + " holds nothing canopy was told of";
            return;
        }
        const MappedObject* object = std::as_const(objects_).find(id);
        response->message          = std::format(
            "{} is {} ({:.2f}, {:.2f})",
            objectId(id),
            request->action == Request::PLACED ? "put down at" : "lost near",
            object->box_centre.x(),
            object->box_centre.y());
    }
    else
    {
        response->message =
            std::format("action is picked, placed or lost, not '{}'", request->action);
        return;
    }
    response->success   = true;
    response->object_id = objectId(id);
    publishEvents(objects_.takeStepEvents());
    coverage_.setSurfaces(objects_.surfaces());
    publishState();
    RCLCPP_INFO(get_logger(), "a robot reports: %s", response->message.c_str());
}

}  // namespace canopy
