/**
 * @file services.cpp
 * @brief The object and world services: find, history, approach poses, save, reload and clean-up.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <set>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

using detail::poseOf;

namespace
{

/// Widest standoff an approach request may ask for, m.
constexpr double kMaxStandoff = 10.0;

}  // namespace

std::vector<SearchMatch> WorldModelNode::matchObjects(
    const std::string& query, const std::string& room,
    const std::vector<float>& query_embedding) const
{
    const Room* in_room = room.empty() ? nullptr : rooms_.byText(room);
    if (!room.empty() && in_room == nullptr)
    {
        return {};  // A room nobody knows: "not found", never "found somewhere else".
    }
    std::vector<const MappedObject*> candidates;
    for (const MappedObject& object : objects_.objects())
    {
        if (shown(object) &&
            (in_room == nullptr ||
             rooms_.byLabel(rooms_.labelAt(object.box_centre.x(), object.box_centre.y())) ==
                 in_room))
        {
            candidates.push_back(&object);
        }
    }
    return searchObjects(candidates, query, query_embedding, room_types_, search_);
}

void WorldModelNode::onFindObjects(
    const canopy_msgs::srv::FindObjects::Request::SharedPtr&  request,
    const canopy_msgs::srv::FindObjects::Response::SharedPtr& response)
{
    const auto matches = matchObjects(request->query, request->room, request->query_embedding);
    const auto limit   = request->max_results == 0 ? std::size_t{ 10 } :
                                                     static_cast<std::size_t>(request->max_results);
    for (std::size_t i = 0; i < matches.size() && i < limit; ++i)
    {
        response->objects.push_back(toMessage(*matches[i].object));
        response->scores.push_back(static_cast<float>(matches[i].score));
    }
    response->found = !matches.empty() && matches.front().score >= search_.found_score;

    // What share of the searched rooms the camera has seen: a "no" is only as good as this.
    const std::vector<CoverageTally> tallies =
        coverage_.tally(rooms_.labels(), static_cast<int>(rooms_.rooms().size()));
    const Room* in_room = request->room.empty() ? nullptr : rooms_.byText(request->room);
    double      seen    = 0.0;
    double      total   = 0.0;
    for (std::size_t slot = 0; slot < rooms_.rooms().size(); ++slot)
    {
        if (in_room != nullptr && in_room != &rooms_.rooms()[slot])
        {
            continue;
        }
        const CoverageTally& tally = tallies[slot + 1];
        seen += tally.floor_seen + tally.face_seen;
        total += tally.floor + tally.face;
    }
    response->searched_coverage = total > 0.0 ? static_cast<float>(seen / total) : 0.0F;
    if (!request->room.empty() && in_room == nullptr)
    {
        response->message = "no room called '" + request->room + "'";
    }
    else if (request->query_embedding.empty() && namesNothing(request->query, search_.everything_words))
    {
        // Asked for everything, the count is the answer, whatever the list is cut to.
        response->message = std::format(
            "{} objects{}{}",
            matches.size(),
            request->room.empty() ? "" : " in " + request->room,
            matches.size() > limit ? std::format("; the first {} listed", limit) : "");
    }
    else if (!response->found)
    {
        response->message = "not in the " +
                            std::to_string(static_cast<int>(100.0 * response->searched_coverage)) +
                            "% of the searched area the camera has seen";
    }

    // The rooms of what is listed, in the words they are called by, so a reader need not guess
    // them from ids.
    std::string              rooms;
    std::vector<const Room*> named;
    for (const auto& object : response->objects)
    {
        const Room* room = rooms_.byText(object.room_id);
        if (room != nullptr && std::ranges::find(named, room) == named.end())
        {
            named.push_back(room);
            rooms +=
                (rooms.empty() ? "" : ", ") + room->id + " " + roomWord(room->name, room->type);
        }
    }
    if (!rooms.empty())
    {
        response->message += (response->message.empty() ? "in " : "; in ") + rooms;
    }
}

void WorldModelNode::onObjectHistory(
    const canopy_msgs::srv::ObjectHistory::Request::SharedPtr&  request,
    const canopy_msgs::srv::ObjectHistory::Response::SharedPtr& response) const
{
    const double since  = rclcpp::Time(request->since).seconds();
    const auto   most   = request->max_events == 0 ? std::size_t{ 50 } :
                                                     static_cast<std::size_t>(request->max_events);
    auto         events = objects_.history(request->query, since, most);
    // A described object, "the red mug", is no label's whole: the search's best matches, each
    // as good as the first, stand in.
    if (events.empty() && !request->query.empty())
    {
        const auto    matches = matchObjects(request->query, "", {});
        std::set<int> ids;
        for (const auto& [object, score] : matches)
        {
            if (score < search_.found_score || score < matches.front().score - 1e-6)
            {
                break;
            }
            ids.insert(object->id);
        }
        events = objects_.history(std::move(ids), since, most);
    }
    for (const ObjectEvent& event : events)
    {
        canopy_msgs::msg::ObjectEvent out;
        out.stamp      = rclcpp::Time(static_cast<std::int64_t>(event.stamp * 1e9));
        out.id         = objectId(event.id);
        out.label      = event.label;
        out.kind       = std::string(kindName(event.kind));
        out.position.x = event.at.x();
        out.position.y = event.at.y();
        if (const Room* room = rooms_.byLabel(rooms_.labelAt(event.at.x(), event.at.y())))
        {
            out.room_id = room->id;
        }
        out.other_id = event.other != 0 ? objectId(event.other) : std::string{};
        out.detail   = event.detail;
        response->events.push_back(std::move(out));
    }
    if (response->events.empty())
    {
        response->message = request->query.empty() ?
                                "nothing has happened to any object yet" :
                                "nothing is kept about '" + request->query + "'";
    }
}

void WorldModelNode::onGetApproachPose(
    const canopy_msgs::srv::GetApproachPose::Request::SharedPtr&  request,
    const canopy_msgs::srv::GetApproachPose::Response::SharedPtr& response)
{
    const auto robot = robotPose();
    if (cells_.empty() || !robot)
    {
        response->message = cells_.empty() ? "no map yet" : "no robot pose on TF yet";
        return;
    }
    reach_.compute(plan_cells_, geometry_, planner_.params().walkClearance(), robot->x, robot->y);

    Footprint   footprint;
    std::string target_id;
    if (const Room* room = rooms_.byText(request->target))
    {
        // A room: its most open spot, facing along the walk to it.
        const cv::Mat& clearance = reach_.clearance();
        double         best      = -1.0;
        CellIndex      spot;
        for (int y = 0; y < geometry_.height; ++y)
        {
            for (int x = 0; x < geometry_.width; ++x)
            {
                if (rooms_.labels().at<int>(y, x) == room->region.label &&
                    clearance.at<float>(y, x) > best && reach_.reachable(geometry_.index(x, y)))
                {
                    best = clearance.at<float>(y, x);
                    spot = { x, y };
                }
            }
        }
        if (best < approach_params_.robot_radius)
        {
            response->message = room->name + " has no reachable open spot";
            return;
        }
        const double x                 = geometry_.centreX(spot.x);
        const double y                 = geometry_.centreY(spot.y);
        response->success              = true;
        response->target_id            = room->id;
        response->pose.header.frame_id = map_frame_;
        response->pose.header.stamp    = now();
        response->pose.pose            = poseOf(x, y, 0.0, std::atan2(y - robot->y, x - robot->x));
        response->message              = "the middle of " + room->name;
        return;
    }

    const auto          matches = matchObjects(request->target, request->room, {});
    const MappedObject* object  = nullptr;
    double              nearest = std::numeric_limits<double>::infinity();
    for (const auto& [candidate, score] : matches)
    {
        if (score < matches.front().score - 1e-6 || candidate->state != ObjectState::kActive)
        {
            continue;
        }
        // Among equally good matches, the one nearest the robot.
        const double distance =
            std::hypot(candidate->box_centre.x() - robot->x, candidate->box_centre.y() - robot->y);
        if (distance < nearest)
        {
            nearest = distance;
            object  = candidate;
        }
    }
    if (object == nullptr)
    {
        if (!request->room.empty() && rooms_.byText(request->room) == nullptr)
        {
            response->message = "no room called '" + request->room + "'";
            return;
        }
        response->message = "nothing matching '" + request->target + "'" +
                            (request->room.empty() ? std::string{} : " in " + request->room) +
                            " is on the map";
        return;
    }
    footprint = footprintOf(*object);
    target_id = objectId(object->id);
    // Every standoff out to it is sampled: a bogus one would allocate without end.
    if (!(request->standoff <= kMaxStandoff))
    {
        response->message = std::format("a standoff over {} m", kMaxStandoff);
        return;
    }
    const auto pose = approachPose(
        cells_,
        reach_.travel(),
        geometry_,
        footprint,
        request->standoff,
        approach_params_);
    if (!pose)
    {
        response->message = "no reachable spot near " + target_id;
        return;
    }
    response->success              = true;
    response->target_id            = target_id;
    response->pose.header.frame_id = map_frame_;
    response->pose.header.stamp    = now();
    response->pose.pose            = poseOf(pose->x, pose->y, 0.0, pose->yaw);
    response->message              = "facing " + object->label() + " " + target_id;
}

void WorldModelNode::onReload(const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    response->success = false;
    if (world_dir_.empty())
    {
        response->message = "world_dir is not set";
        return;
    }
    std::string                  error;
    std::optional<WorldStamp>    stamp;
    std::optional<WorldSnapshot> snapshot;
    {
        const WorldLock lock(world_dir_, false);
        stamp    = worldStamp(world_dir_);
        snapshot = loadWorld(world_dir_, error);
    }
    if (!snapshot)
    {
        response->message = error;  // Whatever was waiting to be restored still is.
        return;
    }
    world_stamp_     = stamp;
    pending_restore_ = std::move(snapshot);
    // Without a map yet it waits, as the startup restore does, for the first one.
    if (cells_.empty())
    {
        response->success = true;
        response->message = "queued until the first map arrives";
        return;
    }
    response->success = applyRestore();
    response->message = response->success ?
                            "reloaded " + world_dir_ :
                            "the world on disk was built on another map or voxel size; it was "
                            "moved aside and this node's world kept";
}

void WorldModelNode::onCleanUp(const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    const std::vector<std::string> removed = objects_.cleanUp(cleanup_params_);
    objects_.noteChanges(now().seconds());
    for (const std::string& line : removed)
    {
        RCLCPP_INFO(get_logger(), "clean-up removed %s", line.c_str());
    }
    // Their surfaces go with them; they stay in the world, marked, for a person to restore.
    coverage_.setSurfaces(objects_.surfaces());
    dirty_            = dirty_ || !removed.empty();
    response->success = true;
    response->message = std::format("removed {} objects", removed.size());
}

void WorldModelNode::onSave(
    const std_srvs::srv::Trigger::Request::SharedPtr& /*request*/,
    const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    if (world_dir_.empty())
    {
        // Saving is switched off, not failing: a mission that ends by saving has still succeeded.
        response->success = true;
        response->message = "world_dir is not set; nothing saved";
        return;
    }
    const std::string failure = saveNow();
    response->success         = failure.empty();
    response->message         = failure.empty() ? "saved to " + world_dir_ : failure;
}

}  // namespace canopy
