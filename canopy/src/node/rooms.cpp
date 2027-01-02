/**
 * @file rooms.cpp
 * @brief Rooms over time and the describer's answers.
 */

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string_view>
#include <utility>

#include "canopy/node/world_model_node.hpp"

namespace canopy
{

void WorldModelNode::onDescription(const canopy_msgs::msg::Description::ConstSharedPtr& description)
{
    const std::string& subject = description->subject_id;
    if (description->task == canopy_msgs::msg::DescribeRequest::TASK_ROOM)
    {
        if (rooms_.takeDescription(subject, description->room_type, description->confidence))
        {
            markChanged();
        }
        return;
    }
    if (subject.size() < 2 || subject[0] != 'O')
    {
        return;
    }
    int number = 0;
    if (std::from_chars(subject.data() + 1, subject.data() + subject.size(), number).ec !=
        std::errc{})
    {
        return;
    }
    MappedObject* object = objects_.find(number);
    if (object == nullptr || object->operator_named)
    {
        return;
    }
    object->name        = description->name;
    object->caption     = description->caption;
    object->other_names = description->other_names;
    describe_scheduler_.described(object->id);
    markChanged();
    if (!description->label_ok)
    {
        RCLCPP_INFO(
            get_logger(),
            "%s: the describer sees '%s', not '%s'",
            subject.c_str(),
            description->name.c_str(),
            object->label().c_str());
    }
}

void WorldModelNode::resegment()
{
    if (cells_.empty())
    {
        return;
    }
    last_segmented_            = now();
    structure_cells_segmented_ = walls_.wallCells() + walls_.clearedCells();
    map_changed_               = false;
    const double walls         = dominantAxis(cells_);
    if (std::abs(std::remainder(walls - frame_yaw_, std::numbers::pi / 2.0)) > 0.01)
    {
        frame_yaw_ = walls;
        objects_.setFrame(frame_yaw_);
    }
    const cv::Mat walls_only = structureCells();
    walls_pub_->publish(gridMessage(walls_only));
    floor_plan_pub_->publish(gridMessage(floorPlan()));
    rooms_.resegment(walls_only, geometry_, segmentation_params_);
    markChanged();
    RCLCPP_INFO(get_logger(), "segmented %zu rooms", rooms_.rooms().size());
}

bool WorldModelNode::applyRestore()
{
    if (!pending_restore_)
    {
        return false;
    }
    SavedWorld snapshot = std::move(*pending_restore_);
    pending_restore_.reset();
    // Voxel keys only mean something at the edge they were made with.
    const bool other_voxel =
        snapshot.voxel > 0.0 && std::abs(snapshot.voxel - objects_.params().voxel) > 1e-9;
    if (other_voxel || !worldFits(snapshot, cells_, geometry_))
    {
        // Kept, not saved over: the next autosave writes this run's world in its place.
        std::string       aside;
        const std::string failure = setAsideWorld(world_dir_, aside, !views_open_);
        RCLCPP_WARN(
            get_logger(),
            "the saved world was built %s; starting empty, %s",
            other_voxel ? "with another voxel size" : "on a different map",
            failure.empty() ? ("the old one moved to " + aside).c_str() : failure.c_str());
        if (!views_open_)
        {
            openViews(0.0);
        }
        return false;
    }
    // Everything kept per object id belongs to the world being replaced; the crops come back from
    // disk below, and the map fit on the next publish.
    fitted_ = std::make_shared<const FittedBoxes>();
    crops_.clear();
    describe_scheduler_.clear();
    looked_again_.clear();
    // Simulated time starts again with each run: the saved stamps go on in this run's clock.
    const double shift = sessionShift(
        snapshot,
        now().seconds(),
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
    shiftTimes(snapshot, shift);
    openViews(shift);
    resumed_s_   = now().seconds();
    routes_kept_ = true;
    if (!std::filesystem::exists(std::filesystem::path(world_dir_) / kRouteGraphFile))
    {
        markChanged();  // One saved without lanes gets them with the next save.
    }
    // A world saved before they were named as passing holds them as things.
    std::erase_if(snapshot.objects, [this](const MappedObject& object) {
        return passes(object.label());
    });
    std::erase_if(snapshot.events, [this](const ObjectEvent& event) { return passes(event.label); });
    objects_.restore(std::move(snapshot.objects), snapshot.next_object);
    objects_.restoreEvents(std::move(snapshot.events));
    objects_.restoreTold(std::move(snapshot.told));
    objects_.restoreToldApart(std::move(snapshot.told_apart));
    objects_.restoreOpenBetween(std::move(snapshot.open_between));
    coverage_.restoreLayers(snapshot.quality, snapshot.surface_quality, snapshot.flags);
    // A world saved without the times counts what it saw as seen now.
    coverage_.restoreSeen(
        snapshot.seen_at.empty() ? now().seconds() : snapshot.seen_origin_s,
        snapshot.seen_at,
        snapshot.surface_seen_at);
    coverage_.setSurfaces(objects_.surfaces());
    walls_.restore(std::move(snapshot.structure_hits), std::move(snapshot.band_clear));
    // Fresh ids for regions no record lands in start past the saved ones, so none repeats.
    rooms_.reserveIds(snapshot.next_room);
    rooms_.restoreShapes(std::move(snapshot.room_cuts), snapshot.rooms);
    resegment();
    // Names and types follow the room that now contains their point.
    rooms_.applyRecords(snapshot.rooms);
    // Crops from the last run; an object that already has a name needs no second description.
    std::vector<int> ids;
    ids.reserve(objects_.objects().size());
    for (const MappedObject& object : objects_.objects())
    {
        ids.push_back(object.id);
        if (!object.name.empty())
        {
            describe_scheduler_.described(object.id);
        }
    }
    for (auto& [id, jpeg] : loadCrops(world_dir_, ids))
    {
        crops_.keep(
            id,
            { .jpeg    = std::move(jpeg),
              .score   = std::as_const(objects_).find(id)->best_view_score,
              .bearing = std::numeric_limits<double>::quiet_NaN() });
    }
    words_.assign(snapshot.words.begin(), snapshot.words.end());
    words_.resize(std::min(words_.size(), kMaxWords));
    explored_ = true;
    RCLCPP_INFO(
        get_logger(),
        "resumed %zu objects and the camera coverage",
        objects_.objects().size());
    return true;
}

bool WorldModelNode::partRooms()
{
    if (cells_.empty())
    {
        return false;
    }
    std::vector<Furnishing> things;
    for (const MappedObject& object : objects_.objects())
    {
        if (object.state == ObjectState::kActive && objects_.confirmed(object))
        {
            things.push_back({ .label = object.label(), .box = footprintOf(object) });
        }
    }
    if (!rooms_.partByUse(
            structureCells(),
            geometry_,
            segmentation_params_,
            things,
            frame_yaw_,
            room_types_,
            room_uses_))
    {
        return false;
    }
    typeRooms();
    markChanged();
    RCLCPP_INFO(
        get_logger(),
        "%zu lines part rooms by their use: %zu rooms",
        rooms_.cuts().size(),
        rooms_.rooms().size());
    return true;
}

void WorldModelNode::typeRooms()
{
    if (rooms_.typeFromObjects(objects_, room_types_, describe_scheduler_.params().rooms_below))
    {
        markChanged();
    }
}

void WorldModelNode::requestDescriptions()
{
    if (!describe_)
    {
        return;
    }
    const double         now_s  = now().seconds();
    const DescribeChoice choice = describe_scheduler_.next(
        rooms_,
        coverage_,
        objects_,
        [this](std::string_view id) { return room_views_.contains(std::string(id)); },
        [this](int id) { return crops_.contains(id); },
        now_s);
    canopy_msgs::msg::DescribeRequest request;
    if (choice.kind == DescribeChoice::Kind::kRoom)
    {
        const Room& room   = rooms_.rooms()[choice.room_slot];
        request.subject_id = room.id;
        request.task       = canopy_msgs::msg::DescribeRequest::TASK_ROOM;
        for (const std::vector<std::uint8_t>& jpeg : room_views_.at(room.id))
        {
            sensor_msgs::msg::CompressedImage image;
            image.format = "jpeg";
            image.data   = jpeg;
            request.images.push_back(std::move(image));
        }
        std::map<std::string, int> counts;
        for (const MappedObject& object : objects_.objects())
        {
            if (object.state == ObjectState::kActive && objects_.confirmed(object) &&
                rooms_.labelAt(object.box_centre.x(), object.box_centre.y()) ==
                    static_cast<int>(choice.room_slot) + 1)
            {
                ++counts[object.label()];
            }
        }
        for (const auto& [label, count] : counts)
        {
            request.labels.push_back(label);
            request.votes.push_back(static_cast<float>(count));
        }
    }
    else if (choice.kind == DescribeChoice::Kind::kObject)
    {
        const MappedObject& object = *objects_.find(choice.object_id);
        request.subject_id         = objectId(object.id);
        request.task               = canopy_msgs::msg::DescribeRequest::TASK_OBJECT;
        for (const ObjectCrop& crop : crops_.of(object.id))
        {
            sensor_msgs::msg::CompressedImage image;
            image.format = "jpeg";
            image.data   = *crop.jpeg;
            request.images.push_back(std::move(image));
        }
        for (const auto& [label, weight] : object.votes)
        {
            request.labels.push_back(label);
            request.votes.push_back(weight);
        }
    }
    else
    {
        return;
    }
    // One at a time: the describer is rate limited anyway.
    describe_pub_->publish(request);
    describe_scheduler_.asked(request.subject_id, now_s);
}

}  // namespace canopy
