/**
 * @file services.cpp
 * @brief The object and world services: find, history, approach poses, save, reload and clean-up.
 */

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <set>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"
#include "canopy/store/scene_graph.hpp"

namespace canopy
{

using detail::poseOf;

namespace
{

/// Widest standoff an approach request may ask for, m.
constexpr double kMaxStandoff = 10.0;

/// How far before a room too narrow to stand in the robot may stand to look into it, m.
constexpr double kBeforeRoomM = 2.0;

}  // namespace

std::vector<SearchMatch> WorldModelNode::matchObjects(
    const WorldSnapshot& world, const std::string& query, const std::string& room,
    const std::vector<float>& query_embedding) const
{
    ObjectQuery asked;
    asked.text      = query;
    asked.embedding = query_embedding;
    asked.now_s     = now().seconds();
    if (!room.empty())
    {
        asked.room = world.rooms->byText(room);
        if (asked.room == nullptr)
        {
            return {};  // A room nobody knows: "not found", never "found somewhere else".
        }
    }
    return runQuery(world, asked, room_types_, search_);
}

std::optional<ObjectQuery> WorldModelNode::queryOf(
    const WorldSnapshot& world, const canopy_msgs::srv::FindObjects::Request& request,
    std::string& problem) const
{
    const auto object_called = [&world](const std::string& id) -> const MappedObject* {
        for (const auto& object : world.objects)
        {
            if (world.shown(*object) && objectId(object->id) == id)
            {
                return object.get();
            }
        }
        return nullptr;
    };
    ObjectQuery query;
    query.text          = request.query;
    query.embedding     = request.query_embedding;
    query.now_s         = now().seconds();
    query.min_existence = request.min_existence;
    query.include_stale = request.include_stale;
    if (request.seen_after.sec != 0 || request.seen_after.nanosec != 0)
    {
        query.seen_after_s = detail::seconds(request.seen_after);
    }
    if (!request.room.empty())
    {
        query.room = world.rooms->byText(request.room);
        if (query.room == nullptr)
        {
            problem = "no room called '" + request.room + "'";
            return std::nullopt;
        }
    }
    if (request.near_radius > 0.0F)
    {
        query.near_radius_m = request.near_radius;
        query.near          = Eigen::Vector2d(request.near.x, request.near.y);
        if (!request.near_object_id.empty())
        {
            const MappedObject* near = object_called(request.near_object_id);
            if (near == nullptr)
            {
                problem = "no object '" + request.near_object_id + "' to search near";
                return std::nullopt;
            }
            query.near = near->box_centre;
        }
    }
    const auto relation = relationNamed(request.relation);
    if (!relation)
    {
        problem = "relation '" + request.relation + "' is none of on, in, under";
        return std::nullopt;
    }
    query.relation = *relation;
    if (query.relation != Relation::kNone)
    {
        const MappedObject* other = object_called(request.relation_object_id);
        if (other == nullptr)
        {
            problem = "no object '" + request.relation_object_id + "' for '" + request.relation +
                      "'; find_objects gives ids";
            return std::nullopt;
        }
        query.relation_object = other->id;
        query.text            = thingAsked(request.query, request.relation, *other);
        if (query.text != request.query)
        {
            query.embedding.clear();  // Of words that are no longer asked for.
        }
    }
    return query;
}

void WorldModelNode::onFindObjects(
    const canopy_msgs::srv::FindObjects::Request::SharedPtr&  request,
    const canopy_msgs::srv::FindObjects::Response::SharedPtr& response) const
{
    const auto  snapshot = world();
    std::string problem;
    const auto  query = queryOf(*snapshot, *request, problem);
    if (!query)
    {
        response->message = problem;
        return;
    }
    const auto matches = runQuery(*snapshot, *query, room_types_, search_);
    const auto limit   = request->max_results == 0 ? std::size_t{ 10 } :
                                                     static_cast<std::size_t>(request->max_results);
    for (std::size_t i = 0; i < matches.size() && i < limit; ++i)
    {
        response->objects.push_back(toMessage(*snapshot, *matches[i].object, query->now_s));
        response->scores.push_back(static_cast<float>(matches[i].score));
    }
    response->found = !matches.empty() && matches.front().score >= search_.found_score;
    for (const ToldThing& thing : *snapshot->told)
    {
        if (!query->text.empty() &&
            (containsWord(query->text, thing.words) || containsWord(thing.words, query->text)))
        {
            std::ranges::move(
                toldMessages(*snapshot, thing, query->now_s),
                std::back_inserter(response->told));
        }
    }

    // What share of the searched rooms the camera has seen: a "no" is only as good as this.
    // What was seen longer ago than coverage.max_age_s may have changed: it counts as unsearched.
    const double                     now_s   = now().seconds();
    const double                     fresh_s = snapshot->coverage->freshSince(now_s);
    const std::vector<CoverageTally> tallies = snapshot->coverage->tally(
        snapshot->rooms->labels(),
        static_cast<int>(snapshot->rooms->rooms().size()),
        fresh_s);
    const Room* in_room = request->room.empty() ? nullptr : snapshot->rooms->byText(request->room);
    double      seen    = 0.0;
    double      total   = 0.0;
    for (std::size_t slot = 0; slot < snapshot->rooms->rooms().size(); ++slot)
    {
        if (in_room != nullptr && in_room != &snapshot->rooms->rooms()[slot])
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
    else if (query->embedding.empty() && namesNothing(query->text, search_.everything_words))
    {
        // Asked for everything, the count is the answer, whatever the list is cut to.
        response->message = std::format(
            "{} objects{}{}",
            matches.size(),
            request->room.empty() ? "" : " in " + request->room,
            matches.size() > limit ? std::format("; the first {} listed", limit) : "");
    }
    else if (const auto passing = whoPasses(*snapshot, query->text))
    {
        response->message = *passing;
    }
    else if (!response->found)
    {
        // Told without its time, a small share reads as a map hardly seen.
        response->message = std::format(
            "not in the {}% of the searched area the cameras saw{}",
            static_cast<int>(100.0 * response->searched_coverage),
            std::isfinite(fresh_s) ?
                std::format(" in the last {:.3g} h", (now_s - fresh_s) / 3600.0) :
                "");
    }

    // The rooms of what is listed, in the words they are called by, so a reader need not guess
    // them from ids.
    std::string              rooms;
    std::vector<const Room*> named;
    for (const auto& object : response->objects)
    {
        const Room* room = snapshot->rooms->byText(object.room_id);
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
    // What the answer stands in relation to, by label and id, so a reader sees which was meant.
    for (const auto& object : snapshot->objects)
    {
        if (query->relation != Relation::kNone && object->id == query->relation_object)
        {
            const std::string related =
                std::format("{} the {} {}", request->relation, object->label(), objectId(object->id));
            response->message =
                related + (response->message.empty() ? "" : "; " + response->message);
        }
    }
}

void WorldModelNode::onObjectHistory(
    const canopy_msgs::srv::ObjectHistory::Request::SharedPtr&  request,
    const canopy_msgs::srv::ObjectHistory::Response::SharedPtr& response) const
{
    const auto   snapshot = world();
    const double since    = rclcpp::Time(request->since).seconds();
    const auto   most     = request->max_events == 0 ? std::size_t{ 50 } :
                                                       static_cast<std::size_t>(request->max_events);
    auto         events =
        historyOf(request->query, *snapshot->events, snapshot->objectPointers(), since, most);
    // A described object, "the red mug", is no label's whole: the search's best matches, each
    // as good as the first, stand in.
    if (events.empty() && !request->query.empty())
    {
        const auto    matches = matchObjects(*snapshot, request->query, "", {});
        std::set<int> ids;
        for (const auto& [object, score] : matches)
        {
            if (score < search_.found_score || score < matches.front().score - kScoreTie)
            {
                break;
            }
            ids.insert(object->id);
        }
        events = historyOf(std::move(ids), *snapshot->events, since, most);
    }
    for (const ObjectEvent& event : events)
    {
        response->events.push_back(eventMessage(event, *snapshot->rooms));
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
    const canopy_msgs::srv::GetApproachPose::Response::SharedPtr& response) const
{
    const auto asker = robotNamed(request->robot);
    if (!asker)
    {
        response->message = noRobot(request->robot);
        return;
    }
    const RobotFeed& body     = robots_[*asker];
    const auto       snapshot = world();
    const auto       robot    = robotPose(*asker);
    if (snapshot->cells.empty() || !robot)
    {
        response->message = snapshot->cells.empty() ? "no map yet" : "no robot pose on TF yet";
        return;
    }
    TravelField reach;
    reach.compute(
        snapshot->plan,
        snapshot->geometry,
        body.planner.walkClearance(),
        robot->x,
        robot->y);

    Footprint   footprint;
    std::string target_id;
    if (const Room* room = snapshot->rooms->byText(request->target))
    {
        // A room: its most open spot, facing along the walk to it. One too narrow to stand in is
        // looked into from before it.
        const cv::Mat& labels = snapshot->rooms->labels();
        const double   needed = body.approach.robot_radius;
        const auto     inside = reach.mostOpenSpot(labels, room->region.label);
        const bool     fits   = inside && inside->clearance_m >= needed;
        const auto     spot   = fits ? std::optional(inside->cell) :
                                       reach.spotBefore(labels, room->region.label, needed, kBeforeRoomM);
        if (!spot)
        {
            response->message =
                room->name + " has no reachable open spot, nor is there one before it";
            return;
        }
        const double x = snapshot->geometry.centreX(spot->x);
        const double y = snapshot->geometry.centreY(spot->y);
        const auto   ahead =
            fits ? Eigen::Vector2d(x - robot->x, y - robot->y) :
                     Eigen::Vector2d(room->region.centroid_x - x, room->region.centroid_y - y);
        response->success              = true;
        response->target_id            = room->id;
        response->pose.header.frame_id = map_frame_;
        response->pose.header.stamp    = now();
        response->pose.pose            = poseOf(x, y, 0.0, std::atan2(ahead.y(), ahead.x()));
        response->message              = fits ? "the middle of " + room->name :
                                                "before " + room->name + ", which is too narrow to stand in";
        return;
    }

    const auto          matches = matchObjects(*snapshot, request->target, request->room, {});
    const MappedObject* object  = nullptr;
    const MappedObject* in_hand = nullptr;
    double              nearest = std::numeric_limits<double>::infinity();
    for (const auto& [candidate, score] : matches)
    {
        if (score < matches.front().score - kScoreTie || candidate->state != ObjectState::kActive)
        {
            continue;
        }
        if (!candidate->held_by.empty())
        {
            in_hand = candidate;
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
    if (object == nullptr && in_hand != nullptr)
    {
        response->message = std::format(
            "{} {} is in a hand of {}: nowhere to walk to",
            in_hand->label(),
            objectId(in_hand->id),
            in_hand->held_by);
        return;
    }
    if (object == nullptr)
    {
        if (!request->room.empty() && snapshot->rooms->byText(request->room) == nullptr)
        {
            response->message = "no room called '" + request->room + "'";
            return;
        }
        response->message = "nothing matching '" + request->target + "'" +
                            (request->room.empty() ? std::string{} : " in " + request->room) +
                            " is on the map";
        return;
    }
    footprint = snapshot->footprintOf(*object);
    target_id = objectId(object->id);
    // Every standoff out to it is sampled: a bogus one would allocate without end.
    if (!(request->standoff <= kMaxStandoff))
    {
        response->message = std::format("a standoff over {} m", kMaxStandoff);
        return;
    }
    const auto faces = [&](const Eigen::Vector2d& spot) {
        return snapshot->rooms->faces(spot, footprint, object->seen_from);
    };
    const auto pose = approachPose(
        snapshot->cells,
        reach.travel(),
        snapshot->geometry,
        footprint,
        request->standoff,
        body.approach,
        faces);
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
    if (!faces({ pose->x, pose->y }))
    {
        response->message += " with a wall in between: no spot on its own side is within reach";
    }
}

void WorldModelNode::onReload(const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    response->success = false;
    if (world_dir_.empty())
    {
        response->message = "world_dir is not set";
        return;
    }
    // A save on its way to disk lands first, so what is read is the latest.
    saver_worker_->flush();
    drainCompletions();
    std::string               error;
    std::optional<WorldStamp> stamp;
    std::optional<SavedWorld> snapshot;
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
    world_stamp_ = stamp;
    ++stamp_reads_;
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
    if (!removed.empty())
    {
        markChanged();
    }
    // With the building known, what stands in an open room says whether it is two.
    const bool parted = partRooms();
    response->success = true;
    response->message =
        std::format("removed {} objects{}", removed.size(), parted ? ", parted rooms by use" : "");
}

void WorldModelNode::onSave(const std::shared_ptr<rmw_request_id_t>& header)
{
    const auto reply = [this, header](bool success, std::string message) {
        std_srvs::srv::Trigger::Response response;
        response.success = success;
        response.message = std::move(message);
        save_srv_->send_response(*header, response);
    };
    if (!active())
    {
        reply(false, "save: canopy is not active");
        return;
    }
    if (world_dir_.empty())
    {
        // Saving is switched off, not failing: a mission that ends by saving has still succeeded.
        reply(true, "world_dir is not set; nothing saved");
        return;
    }
    requestSave([this, reply](const std::string& failure) {
        reply(failure.empty(), failure.empty() ? "saved to " + world_dir_ : failure);
    });
}

void WorldModelNode::onExportSceneGraph(const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    if (!active())
    {
        response->message = "export_scene_graph: canopy is not active";
        return;
    }
    if (world_dir_.empty())
    {
        response->message = "world_dir is not set; nowhere to write the scene graph";
        return;
    }
    publishSnapshot();
    const std::string json = sceneGraphJson(*world(), now().seconds(), map_frame_);
    const WorldLock   lock(world_dir_, true);
    const std::string failure = writeSceneGraph(world_dir_, json);
    response->success         = failure.empty();
    response->message         = failure.empty() ?
                                    (std::filesystem::path(world_dir_) / "scene_graph.json").string() :
                                    failure;
}

std::string WorldModelNode::robotOfSource(SourceId source) const
{
    return source < source_robots_.size() ? robots_[source_robots_[source]].id : std::string{};
}

std::string WorldModelNode::sourceName(SourceId source) const
{
    return source < source_names_.size() ? source_names_[source] : std::string{};
}

canopy_msgs::msg::ObjectEvent
WorldModelNode::eventMessage(const ObjectEvent& event, const RoomModel& rooms) const
{
    canopy_msgs::msg::ObjectEvent out;
    out.stamp      = detail::stampOf(event.stamp);
    out.id         = objectId(event.id);
    out.label      = event.label;
    out.kind       = std::string(kindName(event.kind));
    out.position.x = event.at.x();
    out.position.y = event.at.y();
    if (const Room* room = rooms.byLabel(rooms.labelAt(event.at.x(), event.at.y())))
    {
        out.room_id = room->id;
    }
    out.other_id = event.other != 0 ? objectId(event.other) : std::string{};
    out.detail   = event.detail;
    if (event.from)
    {
        out.from_position.x = event.from->x();
        out.from_position.y = event.from->y();
    }
    out.source = sourceName(event.source);
    out.robot  = robotOfSource(event.source);
    if (event.kind == ObjectEvent::Kind::kPicked || event.kind == ObjectEvent::Kind::kPlaced)
    {
        out.robot = std::exchange(out.detail, {});
    }
    return out;
}

void WorldModelNode::publishEvents(const std::vector<ObjectEvent>& events)
{
    if (events.empty())
    {
        return;
    }
    markChanged();
    for (ActiveLook& look : looks_)
    {
        look.events.insert(look.events.end(), events.begin(), events.end());
    }
    for (const ObjectEvent& event : events)
    {
        events_pub_->publish(eventMessage(event, rooms_));
    }
}

}  // namespace canopy
