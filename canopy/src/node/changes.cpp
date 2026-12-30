/**
 * @file changes.cpp
 * @brief What is different since the robot was last here, with pictures, and what people say of it.
 */

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"
#include "canopy/query/change_report.hpp"

namespace canopy
{

using detail::poseOf;
using detail::seconds;
using detail::stampOf;

namespace
{

/// A look and the pictures of it carry the frame's stamp, and what it showed is noted a moment
/// later, s.
constexpr double kMoment = 0.5;

/// What a report counts per room.
struct RoomTally
{
    std::uint32_t things  = 0;
    std::uint32_t checked = 0;
};

std::string detailOf(const Change& change)
{
    if (change.kind == Change::Kind::kUnseen)
    {
        return std::string(unseenName(change.why));
    }
    if (change.kind != Change::Kind::kMoved)
    {
        return {};
    }
    if (!change.object->held_by.empty())
    {
        return "in_hand";
    }
    const ExpectedPlace* guess = change.object->guess();
    return guess != nullptr && guess->why == ExpectedPlace::Why::kRodeAlong ? "with_support" : "";
}

/// "2 moved, 1 missing", in the order of the kinds; "nothing" without any.
std::string countsOf(const std::vector<Change>& changes)
{
    std::string text;
    for (const Change::Kind kind : { Change::Kind::kMoved,
                                     Change::Kind::kMissing,
                                     Change::Kind::kReplaced,
                                     Change::Kind::kNew,
                                     Change::Kind::kUnseen })
    {
        if (const auto count = std::ranges::count(changes, kind, &Change::kind); count > 0)
        {
            text += std::format("{}{} {}", text.empty() ? "" : ", ", count, changeName(kind));
        }
    }
    return text.empty() ? "nothing" : text;
}

}  // namespace

void WorldModelNode::onChangeReport(
    const canopy_msgs::srv::ChangeReport::Request::SharedPtr&  request,
    const canopy_msgs::srv::ChangeReport::Response::SharedPtr& response) const
{
    const auto  snapshot = world();
    const Room* only     = nullptr;
    if (!request->room.empty())
    {
        only = snapshot->rooms->byText(request->room);
        if (only == nullptr)
        {
            response->message = std::format("no room called '{}'", request->room);
            return;
        }
    }
    const bool   given   = request->since.sec != 0 || request->since.nanosec != 0;
    const double since   = given ? seconds(request->since) : resumed_s_.load();
    const double now_s   = now().seconds();
    const auto   room_of = [&](const Eigen::Vector2d& at) {
        const Room* room = snapshot->roomAt(at.x(), at.y());
        return room != nullptr ? room->id : std::string{};
    };
    const auto within = [&](const Change& change) {
        return only == nullptr || room_of(change.before.box.centre) == only->id ||
               room_of(change.after.box.centre) == only->id;
    };
    std::vector<Change> changes = changesSince(*snapshot, since, now_s);
    std::erase_if(changes, [&](const Change& change) { return !within(change); });
    std::ranges::stable_sort(changes, {}, [&](const Change& change) {
        return room_of(change.before.box.centre);
    });

    std::map<std::string, RoomTally> rooms;
    for (const auto& object : snapshot->objects)
    {
        const std::string room = room_of(object->box_centre);
        if (snapshot->confirmed(*object) && object->removed_by.empty() && object->held_by.empty() &&
            (only == nullptr || room == only->id))
        {
            RoomTally& tally = rooms[room];
            ++tally.things;
            const double last_look =
                std::max(object->existence.lastDetected(), object->existence.lastAbsent());
            tally.checked += last_look >= since ? 1U : 0U;
        }
    }
    for (const auto& [room, tally] : rooms)
    {
        response->room_ids.push_back(room);
        response->things.push_back(tally.things);
        response->checked.push_back(tally.checked);
    }

    const std::vector<SavedView> views =
        request->pictures && views_ ? views_->views() : std::vector<SavedView>{};
    constexpr double kEver = std::numeric_limits<double>::infinity();
    for (const Change& change : changes)
    {
        const MappedObject&            object = *change.object;
        canopy_msgs::msg::WorldChange& out    = response->changes.emplace_back();
        out.kind                              = std::string(changeName(change.kind));
        out.object                            = toMessage(*snapshot, object, now_s);
        out.stamp                             = stampOf(change.stamp);
        out.belief                            = static_cast<float>(change.belief);
        out.other_id                          = change.other > 0 ? objectId(change.other) : "";
        out.detail                            = detailOf(change);
        const bool moved                      = change.kind == Change::Kind::kMoved;
        if (moved)
        {
            const Footprint& box = change.before.box;
            out.from_pose        = poseOf(
                box.centre.x(),
                box.centre.y(),
                0.5 * (change.before.z_min + change.before.z_max),
                box.yaw);
            out.from_room_id = room_of(box.centre);
            out.from_seen    = stampOf(change.seen_before);
        }
        if (views.empty())
        {
            continue;
        }
        const bool   fresh  = change.kind == Change::Kind::kNew;
        const bool   unseen = change.kind == Change::Kind::kUnseen;
        const double until  = fresh ? change.stamp - kMoment : change.seen_before + kMoment;
        // Of its new place, only from when it is sure to stand there.
        const double from =
            moved && !object.sighting_stamps.empty() ?
                std::max(object.sighting_stamps.front(), change.seen_before + (2.0 * kMoment)) :
            unseen ? since :
                     change.stamp;
        if (const auto before = pictureOf(views, -kEver, until, change.before, false))
        {
            out.before     = before->view;
            out.before_roi = before->roi;
        }
        if (const auto after = pictureOf(views, from - kMoment, kEver, change.after, unseen))
        {
            out.after     = after->view;
            out.after_roi = after->roi;
        }
    }
    response->success = true;
    response->since   = stampOf(since);
    response->message = countsOf(changes);
}

void WorldModelNode::onJudgeChange(
    const canopy_msgs::srv::JudgeChange::Request::SharedPtr&  request,
    const canopy_msgs::srv::JudgeChange::Response::SharedPtr& response)
{
    using Kind = Change::Kind;
    constexpr std::array kKinds{ Kind::kMoved,
                                 Kind::kMissing,
                                 Kind::kReplaced,
                                 Kind::kNew,
                                 Kind::kUnseen };
    const auto* const    kind  = std::ranges::find(kKinds, request->kind, [](Kind one) {
        return std::string(changeName(one));
    });
    const auto           named = [&](const std::string& id) {
        return std::ranges::find_if(objects_.objects(), [&](const MappedObject& one) {
            return objectId(one.id) == id;
        });
    };
    const auto object = named(request->object_id);
    if (kind == kKinds.end())
    {
        response->message =
            std::format("kind is moved, missing, replaced, new or unseen, not '{}'", request->kind);
        return;
    }
    if (object == objects_.objects().end())
    {
        response->message = std::format("no object '{}' stands anywhere", request->object_id);
        return;
    }
    const int         id    = object->id;
    const double      now_s = now().seconds();
    const std::string by    = request->said_by.empty() ? "a person" : request->said_by;
    const bool        gone  = *kind == Kind::kMissing || *kind == Kind::kReplaced;
    // What is only taken to have moved with its table has left no place of its own.
    const bool rode_along = object->guess() != nullptr;
    if (*kind == Kind::kMoved && !rode_along && object->cameFrom() == nullptr)
    {
        response->message = std::format("{} was not moved from anywhere", request->object_id);
        return;
    }
    if (*kind == Kind::kMoved && !request->right && !rode_along)
    {
        const int other = objects_.partMove(id, by, now_s);
        // The crop shows what was found at the new place.
        crops_.move(id, other);
        response->new_id = objectId(other);
        response->message =
            std::format("the one found is {}; {} is missing", response->new_id, request->object_id);
    }
    else if (*kind == Kind::kNew && !request->right && !request->same_as.empty())
    {
        const auto known = named(request->same_as);
        if (known == objects_.objects().end() || !objects_.joinMove(id, known->id, by, now_s))
        {
            response->message =
                std::format("the map has no other object '{}' it could be", request->same_as);
            return;
        }
        response->message =
            std::format("{} is {}, moved there", request->object_id, request->same_as);
    }
    else if (*kind == Kind::kNew && !request->right)
    {
        objects_.dismiss(id, by, now_s);
        crops_.erase(id);
        response->message = std::format("{} is no more", request->object_id);
    }
    else
    {
        const bool there = gone ? !request->right : request->right;
        objects_.confirm(id, there, by, now_s);
        response->message =
            std::format("{} is {}", request->object_id, there ? "taken to be there" : "missing");
    }
    response->success = true;
    markChanged();
    publishEvents(objects_.takeStepEvents());
    coverage_.setSurfaces(objects_.surfaces());
    publishState();
    RCLCPP_INFO(
        get_logger(),
        "%s says '%s %s' is %s: %s",
        by.c_str(),
        request->object_id.c_str(),
        request->kind.c_str(),
        request->right ? "right" : "wrong",
        response->message.c_str());
}

}  // namespace canopy
