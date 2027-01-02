/**
 * @file persistence.cpp
 * @brief Saving the world and its pictures.
 */

#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <utility>

#include "canopy/node/detail/tracing.hpp"
#include "canopy/node/world_model_node.hpp"
#include "canopy/store/scene_graph.hpp"

namespace canopy
{

std::optional<WorldModelNode::SaveJob> WorldModelNode::prepareSave(std::string& failure)
{
    if (world_dir_.empty() || cells_.empty())
    {
        failure = "nothing to save";
        return std::nullopt;
    }
    SaveJob     job;
    SavedWorld& world   = job.world;
    world.next_object   = objects_.nextId();
    world.geometry      = geometry_;
    world.voxel         = objects_.params().voxel;
    world.saved_stamp_s = now().seconds();
    world.saved_wall_s =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    world.cells.assign(cells_.datastart, cells_.dataend);
    job.plan = floorPlan();
    if (plan_cells_.size() == cells_.size() && !cells_.empty())
    {
        cv::compare(plan_cells_, cells_, job.kept_out, cv::CMP_NE);
    }
    world.plan.assign(job.plan.datastart, job.plan.dataend);
    const bool walls     = walls_.hits().size() == geometry_.cellCount();
    world.structure_hits = walls ? walls_.hits() : std::vector<std::uint16_t>(world.cells.size());
    world.band_clear     = walls ? walls_.clear() : std::vector<std::uint16_t>(world.cells.size());
    world.next_room      = rooms_.nextRoom();
    world.rooms          = rooms_.records();
    world.room_cuts      = rooms_.cuts();
    // The boxes as shown: the map's outline where it gave one.
    world.objects = objects_.objects();
    for (const HeldObject& held : objects_.held())
    {
        world.objects.push_back(held.object);
    }
    world.events.assign(objects_.events().begin(), objects_.events().end());
    world.told         = objects_.told();
    world.told_apart   = objects_.toldApart();
    world.open_between = objects_.openBetween();
    world.words.assign(words_.begin(), words_.end());
    for (MappedObject& object : world.objects)
    {
        const Footprint box = footprintOf(object);
        object.box_centre   = box.centre;
        object.box_size     = box.size;
        object.box_yaw      = box.yaw;
    }
    const auto layers     = coverage_.layers();
    world.quality         = *layers[0];
    world.surface_quality = *layers[1];
    world.flags           = *layers[2];
    world.seen_origin_s   = coverage_.seenOrigin();
    world.seen_at         = *coverage_.seenLayers()[0];
    world.surface_seen_at = *coverage_.seenLayers()[1];

    // Only objects that still exist: a merged or pruned one's crop would show beside nothing.
    crops_.prune([this](int id) { return objects_.knows(id); });
    job.crops = crops_.best();
    // The picture beside the world: rooms, and confirmed objects with their names.
    for (const Room& room : rooms_.rooms())
    {
        std::string text = room.id + " " + (room.type.empty() ? room.name : room.type);
        job.rooms.push_back({ std::move(text), room.region.centroid_x, room.region.centroid_y });
        const auto speed = route_speeds_.find(room.type);
        const auto label = static_cast<std::size_t>(room.region.label);
        job.route_rooms.resize(std::max(job.route_rooms.size(), label));
        job.route_rooms[label - 1] = {
            .id            = room.id,
            .type          = room.type,
            .speed_percent = speed != route_speeds_.end() ? speed->second : 0.0,
        };
    }
    for (const MappedObject& object : objects_.objects())
    {
        if (object.state == ObjectState::kActive && objects_.confirmed(object))
        {
            job.objects.push_back({ footprintOf(object), object.label() });
        }
    }
    job.room_labels = claimUnlabelledFloor(rooms_.labels(), job.plan);
    // The LiDAR's wall-height returns the plan closes its walls on, north up like map.pgm: with
    // coverage.bin's map they rebuild the floor plan offline.
    cv::flip(walls_.walls(0), job.wall_hits, 0);
    job.stamp      = world_stamp_;
    job.stamp_read = stamp_reads_;
    publishSnapshot();
    // The same world for tools outside ROS, as a scene graph beside it.
    job.scene_graph = sceneGraphJson(*this->world(), world.saved_stamp_s, map_frame_);
    return job;
}

WorldModelNode::SaveOutcome WorldModelNode::writeSave(const SaveJob& job) const
{
    const WorldLock lock(world_dir_, true);
    const bool      after_own = last_write_ && last_write_->first == job.stamp_read;
    const auto      expected  = after_own ? last_write_->second : job.stamp;
    // Written by someone else since, most likely a map editor: theirs is the newer world.
    if (const auto stamp = worldStamp(world_dir_); stamp && stamp != expected)
    {
        return { .failure = "world.yaml changed on disk since this node wrote it; ~/reload takes "
                            "the edits",
                 .stamp   = job.stamp };
    }
    SaveOutcome outcome{ .failure = saveWorld(world_dir_, job.world), .stamp = job.stamp };
    if (!outcome.failure.empty())
    {
        return outcome;
    }
    outcome.stamp                         = worldStamp(world_dir_);
    outcome.wrote_world                   = true;
    last_write_                           = { job.stamp_read, outcome.stamp };
    const std::filesystem::path directory = world_dir_;
    outcome.failure                       = saveCrops(world_dir_, job.crops);
    // The map to localise on, the floor plan, and a picture of the semantic map.
    const GridGeometry& geometry = job.world.geometry;
    if (outcome.failure.empty())
    {
        const cv::Mat cells = cv::Mat(job.world.cells).reshape(1, geometry.height);
        outcome.failure     = saveOccupancy(world_dir_, "map", surfacesOnly(cells), geometry);
    }
    if (outcome.failure.empty())
    {
        outcome.failure = saveOccupancy(world_dir_, "floor_plan", job.plan, geometry);
    }
    if (outcome.failure.empty() &&
        !cv::imwrite(
            (directory / "semantic_map.png").string(),
            renderWorld(job.plan, geometry, job.room_labels, job.rooms, job.objects)))
    {
        outcome.failure = "cannot write semantic_map.png";
    }
    if (outcome.failure.empty() &&
        !cv::imwrite((directory / "wall_hits.png").string(), job.wall_hits))
    {
        outcome.failure = "cannot write wall_hits.png";
    }
    if (outcome.failure.empty())
    {
        outcome.failure = writeSceneGraph(directory, job.scene_graph);
    }
    if (outcome.failure.empty())
    {
        cv::Mat plan = job.plan.clone();
        if (!job.kept_out.empty())
        {
            plan.setTo(cv::Scalar(kOccupied), job.kept_out);
        }
        const RouteGraph  routes = layRoutes(plan, geometry, route_params_);
        const std::string json =
            routeGraphJson(routes, job.room_labels, geometry, job.route_rooms, map_frame_);
        outcome.failure = writeRouteGraph(directory, json, outcome.new_routes);
    }
    return outcome;
}

void WorldModelNode::finishSave(const SaveOutcome& outcome)
{
    // A save refused for someone else's edit keeps the stamp it was refused against.
    if (outcome.wrote_world)
    {
        world_stamp_ = outcome.stamp;
    }
    if (!outcome.failure.empty())
    {
        markChanged();
    }
    if (outcome.new_routes)
    {
        routes_kept_    = true;
        routes_offered_ = false;
    }
    trace::saveDone(outcome.failure.empty());
}

void WorldModelNode::offerRoutes()
{
    if (!route_client_ || !route_client_->service_is_ready())
    {
        routes_offered_ = false;  // One that starts again has none, or an older one.
        return;
    }
    const auto graph = std::filesystem::path(world_dir_) / kRouteGraphFile;
    if (routes_offered_ || !routes_kept_ || !std::filesystem::exists(graph))
    {
        return;
    }
    routes_offered_         = true;
    auto request            = std::make_shared<nav2_msgs::srv::SetRouteGraph::Request>();
    request->graph_filepath = graph.string();
    using Reply             = rclcpp::Client<nav2_msgs::srv::SetRouteGraph>::SharedFuture;
    route_client_->async_send_request(
        request,
        // rclcpp takes only callbacks that take the future by value.
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        [this](Reply reply) {
            if (!reply.get()->success)
            {
                RCLCPP_WARN(get_logger(), "the route server did not take the new route graph");
            }
        });
}

void WorldModelNode::requestSave(const std::function<void(const std::string&)>& done)
{
    std::string failure;
    auto        job = prepareSave(failure);
    if (!job)
    {
        done(failure);
        return;
    }
    // What changes from here on is the next save's.
    dirty_            = false;
    changed_          = false;
    last_save_        = now();
    const auto save   = std::make_shared<const SaveJob>(std::move(*job));
    const bool queued = saver_worker_->post([this, save, done] {
        auto outcome = std::make_shared<const SaveOutcome>(writeSave(*save));
        postCompletion([this, outcome, done] {
            finishSave(*outcome);
            done(outcome->failure);
        });
    });
    if (!queued)
    {
        markChanged();
        done("the saver is busy");
    }
}

void WorldModelNode::keepCrop(int id, ObjectCrop crop)
{
    const MappedObject* object = std::as_const(objects_).find(id);
    if (object == nullptr)
    {
        return;  // Merged or pruned while it was encoded.
    }
    // A better view or another side is worth another description.
    if (crops_.keep(id, std::move(crop)) && !object->operator_named)
    {
        describe_scheduler_.redescribe(id);
    }
}

void WorldModelNode::keepRoomView(const std::string& room_id, std::vector<std::uint8_t> jpeg)
{
    auto& views = room_views_[room_id];
    views.push_back(std::move(jpeg));
    while (static_cast<int>(views.size()) > describe_room_views_)
    {
        views.pop_front();
    }
}

void WorldModelNode::resumeSavedWorld()
{
    if (!world_dir_.empty())
    {
        std::string error;
        {
            const WorldLock lock(world_dir_, false);
            world_stamp_ = worldStamp(world_dir_);
            ++stamp_reads_;
            pending_restore_ = loadWorld(world_dir_, error);
        }
        if (!pending_restore_ && world_stamp_)
        {
            // There, but unreadable: moved aside, not saved over by the first autosave.
            std::string       aside;
            const std::string failure = setAsideWorld(world_dir_, aside);
            world_stamp_.reset();
            RCLCPP_WARN(
                get_logger(),
                "the world in %s cannot be read (%s); starting empty, %s",
                world_dir_.c_str(),
                error.c_str(),
                failure.empty() ? ("it moved to " + aside).c_str() : failure.c_str());
        }
        else if (pending_restore_)
        {
            RCLCPP_INFO(
                get_logger(),
                "loaded a world from %s; applied once its map arrives",
                world_dir_.c_str());
        }
        else
        {
            RCLCPP_INFO(
                get_logger(),
                "no world to resume in %s (%s); starting empty",
                world_dir_.c_str(),
                error.c_str());
        }
    }
}

void WorldModelNode::createViews()
{
    if (!views_enabled_ || world_dir_.empty())
    {
        return;
    }
    views_open_ = false;
    views_      = std::make_unique<ViewStore>(
        std::filesystem::path(world_dir_) / "views",
        static_cast<std::uint64_t>(views_max_mb_ * 1e6));
    // Those of a world to resume are taken in with it, once its map is here.
    if (!pending_restore_)
    {
        openViews(0.0);
    }
}

void WorldModelNode::openViews(double shift_s)
{
    if (!views_)
    {
        return;
    }
    // One on its way to disk lands first, or the index read here would miss it.
    saver_worker_->flush();
    if (const std::string failure = views_->open(shift_s); !failure.empty())
    {
        RCLCPP_WARN(get_logger(), "the pictures kept cannot be read: %s", failure.c_str());
    }
    views_open_ = true;
}

}  // namespace canopy
