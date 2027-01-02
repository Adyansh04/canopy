/**
 * @file handling.cpp
 * @brief What robots report they did to objects and people say of where things are, and where the
 *        robots' hands and arms are.
 */

#include <algorithm>
#include <format>
#include <limits>
#include <ranges>
#include <string>
#include <string_view>
#include <tf2_eigen/tf2_eigen.hpp>
#include <utility>
#include <vector>

#include "canopy/node/world_model_node.hpp"
#include "canopy_perception/phrase.hpp"

namespace canopy
{
namespace
{

/// The size of something nobody has mapped, m.
constexpr double kUnknownSize = 0.1;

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
    std::vector<const MappedObject*> near;
    for (const auto& object : snapshot->objects)
    {
        if (snapshot->shown(*object) && object->held_by.empty() &&
            !objects_.isSupport(object->label()))
        {
            near.push_back(object.get());
        }
    }
    std::vector<SearchMatch> named;
    if (!request.words.empty())
    {
        named = searchObjects(near, request.words, {}, room_types_, search_);
        std::erase_if(named, [this](const SearchMatch& match) {
            return match.score < search_.found_score;
        });
    }
    const ObjectMapParams& params = objects_.params();
    const MappedObject*    taken  = graspedObject(
        near,
        named,
        at,
        { .hand = params.held_reach_m, .drift = params.position_tolerance, .voxel = params.voxel });
    return taken != nullptr ? taken->id : 0;
}

void WorldModelNode::onReportHandling(
    const canopy_msgs::srv::ReportHandling::Request::SharedPtr&  request,
    const canopy_msgs::srv::ReportHandling::Response::SharedPtr& response)
{
    using Request    = canopy_msgs::srv::ReportHandling::Request;
    const auto robot = robotNamed(request->robot);
    if (!robot)
    {
        response->message = noRobot(request->robot);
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

std::optional<ExpectedPlace> WorldModelNode::toldPlace(
    const WorldSnapshot& world, const canopy_msgs::srv::TellPlace::Request& request,
    const Eigen::Vector2d& size, double height, std::string& problem) const
{
    ExpectedPlace place;
    place.why    = ExpectedPlace::Why::kTold;
    place.since  = now().seconds();
    place.detail = request.said_by;
    if (!request.support_id.empty())
    {
        const auto on = std::ranges::find_if(world.objects, [&](const auto& object) {
            return world.shown(*object) && objectId(object->id) == request.support_id;
        });
        if (on == world.objects.end())
        {
            problem = std::format("no object '{}' for it to stand on", request.support_id);
            return std::nullopt;
        }
        place.support = (*on)->id;
        place.box     = world.footprintOf(**on);
        place.z_min   = (*on)->top;
        place.z_max   = place.z_min + height;
        return place;
    }
    if (!request.position.header.frame_id.empty())
    {
        const auto pose =
            mapFrom(request.position.header.frame_id, builtin_interfaces::msg::Time());
        if (!pose)
        {
            problem =
                std::format("no transform from the map to '{}'", request.position.header.frame_id);
            return std::nullopt;
        }
        Eigen::Vector3d at;
        tf2::fromMsg(request.position.point, at);
        // On the highest top there, since a point on a map is all that a click gives.
        at             = *pose * at;
        at.z()         = std::numeric_limits<double>::max();
        const auto top = objects_.topUnder(at);
        place.box      = { at.head<2>(), size, 0.0 };
        place.z_min    = top ? top->z() : 0.0;
        place.z_max    = place.z_min + height;
        return place;
    }
    const Room* room = world.rooms->byText(request.room);
    if (request.room.empty() || room == nullptr)
    {
        problem = request.room.empty() ? "where? support_id, position or room" :
                                         std::format("no room called '{}'", request.room);
        return std::nullopt;
    }
    place.room       = room->id;
    place.box.centre = world.rooms->pointIn(*room);
    return place;
}

std::vector<const MappedObject*> WorldModelNode::toldOf(
    const WorldSnapshot& world, const canopy_msgs::srv::TellPlace::Request& request,
    std::string& problem) const
{
    if (!request.object_id.empty())
    {
        const auto called = std::ranges::find_if(world.objects, [&](const auto& object) {
            return objectId(object->id) == request.object_id;
        });
        if (called == world.objects.end() || request.another)
        {
            problem = called == world.objects.end() ?
                          std::format("no object '{}'", request.object_id) :
                          std::format("{} is on the map, and no other", request.object_id);
            return {};
        }
        return { called->get() };
    }
    if (request.words.empty() || passes(request.words))
    {
        problem = request.words.empty() ?
                      "which object? object_id or words" :
                      std::format("'{}' passes and is on no map (passing.labels)", request.words);
        return {};
    }
    if (request.another)
    {
        return {};
    }
    // Also one that was looked for in vain until it was struck off: this is where it went.
    std::vector<const MappedObject*> known;
    for (const auto& object : world.objects)
    {
        if (world.confirmed(*object) && object->removed_by.empty())
        {
            known.push_back(object.get());
        }
    }
    std::vector<const MappedObject*> meant;
    const auto named = searchObjects(known, request.words, {}, room_types_, search_);
    for (const SearchMatch& match : named)
    {
        if (match.score >= search_.found_score && match.score >= named.front().score - kScoreTie)
        {
            meant.push_back(match.object);
        }
    }
    // Of several, the one that is gone from where it stood is the one there is news of.
    const auto gone = std::ranges::stable_partition(meant, [](const MappedObject* object) {
        return object->state == ObjectState::kActive;
    });
    return meant.size() > 1 && gone.size() == 1 ? std::vector{ gone.front() } : meant;
}

void WorldModelNode::onTellPlace(
    const canopy_msgs::srv::TellPlace::Request::SharedPtr&  request,
    const canopy_msgs::srv::TellPlace::Response::SharedPtr& response)
{
    const auto snapshot = world();
    const auto meant    = toldOf(*snapshot, *request, response->message);
    if (!response->message.empty())
    {
        return;
    }
    if (meant.size() > 1)
    {
        // A handful, those that stand there first, is as much as anybody can choose from.
        constexpr std::size_t kNamed = 6;
        response->message            = std::format("which '{}'?", request->words);
        for (std::string_view    before = " ";
             const MappedObject* object : meant | std::views::take(kNamed))
        {
            const Room* room = snapshot->roomAt(object->box_centre.x(), object->box_centre.y());
            response->message += std::format(
                "{}{}{}",
                std::exchange(before, ", "),
                objectId(object->id),
                room != nullptr ? " in " + room->id + " " + roomWord(room->name, room->type) : "");
        }
        if (meant.size() > kNamed)
        {
            response->message += std::format(" and {} more", meant.size() - kNamed);
        }
        response->message += ", or another that is not on the map";
        return;
    }
    const MappedObject* object = meant.empty() ? nullptr : meant.front();
    if (object != nullptr && !object->held_by.empty())
    {
        response->message =
            std::format("{} is in the hand of {}", objectId(object->id), object->held_by);
        return;
    }
    auto place = toldPlace(
        *snapshot,
        *request,
        object != nullptr ? object->box_size : Eigen::Vector2d::Constant(kUnknownSize),
        object != nullptr ? object->height() : kUnknownSize,
        response->message);
    if (!place)
    {
        return;
    }
    response->success = true;
    if (object == nullptr)
    {
        objects_.tell(request->words, std::move(*place));
        response->message =
            request->another ?
                std::format("another '{}' than any on the map: kept for a search", request->words) :
                std::format("nothing mapped is called '{}': kept for a search", request->words);
    }
    else
    {
        const int id        = object->id;
        response->object_id = objectId(id);
        response->message   = objects_.tell(id, std::move(*place)) ?
                                  std::format("{} is looked for there first", objectId(id)) :
                                  std::format("the map has {} there already", objectId(id));
        publishEvents(objects_.takeStepEvents());
    }
    publishState();
    RCLCPP_INFO(
        get_logger(),
        "%s says where '%s' is: %s",
        request->said_by.empty() ? "a person" : request->said_by.c_str(),
        request->object_id.empty() ? request->words.c_str() : request->object_id.c_str(),
        response->message.c_str());
}

}  // namespace canopy
