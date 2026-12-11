/**
 * @file persistence.cpp
 * @brief Saving the world and its pictures.
 */

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <utility>

#include "canopy/node/detail/tracing.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

std::string WorldModelNode::saveNow()
{
    std::string failure = writeWorld();
    trace::saveDone(failure.empty());
    return failure;
}

std::string WorldModelNode::writeWorld()
{
    if (world_dir_.empty() || cells_.empty())
    {
        return "nothing to save";
    }
    const WorldLock lock(world_dir_, true);
    // Written by someone else since, most likely a map editor: theirs is the newer world.
    if (const auto stamp = worldStamp(world_dir_); stamp && stamp != world_stamp_)
    {
        return "world.yaml changed on disk since this node wrote it; ~/reload takes the edits";
    }
    WorldSnapshot snapshot;
    snapshot.next_object = objects_.nextId();
    snapshot.geometry    = geometry_;
    snapshot.voxel       = objects_.params().voxel;
    snapshot.cells.assign(cells_.datastart, cells_.dataend);
    const cv::Mat plan = floorPlan();
    snapshot.plan.assign(plan.datastart, plan.dataend);
    const bool walls = walls_.hits().size() == geometry_.cellCount();
    snapshot.structure_hits =
        walls ? walls_.hits() : std::vector<std::uint16_t>(snapshot.cells.size());
    snapshot.band_clear =
        walls ? walls_.clear() : std::vector<std::uint16_t>(snapshot.cells.size());
    snapshot.next_room = rooms_.nextRoom();
    snapshot.rooms     = rooms_.records();
    // The boxes as shown: the map's outline where it gave one.
    snapshot.objects = objects_.objects();
    snapshot.events.assign(objects_.events().begin(), objects_.events().end());
    for (MappedObject& object : snapshot.objects)
    {
        const Footprint box = footprintOf(object);
        object.box_centre   = box.centre;
        object.box_size     = box.size;
        object.box_yaw      = box.yaw;
    }
    const auto layers        = coverage_.layers();
    snapshot.quality         = *layers[0];
    snapshot.surface_quality = *layers[1];
    snapshot.flags           = *layers[2];
    std::string failure      = saveWorld(world_dir_, snapshot);
    if (failure.empty())
    {
        world_stamp_ = worldStamp(world_dir_);
        // Only objects that still exist: a merged or pruned one's crop would show beside nothing.
        std::erase_if(crops_, [this](const auto& entry) {
            return objects_.find(entry.first) == nullptr;
        });
        failure = saveCrops(world_dir_, crops_);
        // The floor plan as map.pgm and map.yaml, and a picture of the semantic map, beside it.
        if (failure.empty())
        {
            failure = saveOccupancy(world_dir_, plan, geometry_);
        }
        if (failure.empty() && !cv::imwrite(
                                   (std::filesystem::path(world_dir_) / "semantic_map.png").string(),
                                   renderSemanticMap()))
        {
            failure = "cannot write semantic_map.png";
        }
        // The LiDAR's wall-height returns the plan closes its walls on, north up like map.pgm:
        // with coverage.bin's map they rebuild the floor plan offline.
        if (failure.empty())
        {
            cv::Mat hits;
            cv::flip(walls_.walls(0), hits, 0);
            if (!cv::imwrite((std::filesystem::path(world_dir_) / "wall_hits.png").string(), hits))
            {
                failure = "cannot write wall_hits.png";
            }
        }
        dirty_ = !failure.empty();
    }
    return failure;
}

cv::Mat WorldModelNode::renderSemanticMap() const
{
    std::vector<RenderRoom> rooms;
    for (const Room& room : rooms_.rooms())
    {
        std::string text = room.id + " " + (room.type.empty() ? room.name : room.type);
        rooms.push_back({ std::move(text), room.region.centroid_x, room.region.centroid_y });
    }
    std::vector<RenderObject> objects;
    for (const MappedObject& object : objects_.objects())
    {
        if (object.state == ObjectState::kActive && objects_.confirmed(object))
        {
            objects.push_back({ footprintOf(object), object.label() });
        }
    }
    const cv::Mat plan = floorPlan();
    return renderWorld(plan, geometry_, claimUnlabelledFloor(rooms_.labels(), plan), rooms, objects);
}

void WorldModelNode::resumeSavedWorld()
{
    if (!world_dir_.empty())
    {
        std::string error;
        {
            const WorldLock lock(world_dir_, false);
            world_stamp_     = worldStamp(world_dir_);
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

}  // namespace canopy
