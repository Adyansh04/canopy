/**
 * @file publishing.cpp
 * @brief The world's state out: grids, the room and object message, and the state topic.
 */

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{

using detail::poseOf;

nav_msgs::msg::OccupancyGrid WorldModelNode::gridMessage(const cv::Mat& cells) const
{
    nav_msgs::msg::OccupancyGrid grid;
    grid.header.stamp              = now();
    grid.header.frame_id           = map_frame_;
    grid.info.resolution           = static_cast<float>(geometry_.resolution);
    grid.info.width                = static_cast<std::uint32_t>(geometry_.width);
    grid.info.height               = static_cast<std::uint32_t>(geometry_.height);
    grid.info.origin.position.x    = geometry_.origin_x;
    grid.info.origin.position.y    = geometry_.origin_y;
    grid.info.origin.orientation.w = 1.0;
    grid.data.resize(geometry_.cellCount());
    for (std::size_t index = 0; index < grid.data.size(); ++index)
    {
        const std::uint8_t cell = cells.ptr<std::uint8_t>(0)[index];
        grid.data[index] =
            static_cast<std::int8_t>(cell == kOccupied ? 100 : (cell == kFree ? 0 : -1));
    }
    return grid;
}

namespace
{

/// Places an object is less likely at than this are not published with it: nobody would look there.
constexpr double kLeastShare = 0.02;

/// A published object as a vision_msgs box: its id, label and belief.
vision_msgs::msg::Detection3D detectionOf(const canopy_msgs::msg::WorldObject& object)
{
    vision_msgs::msg::Detection3D box;
    box.id          = object.id;
    box.bbox.center = object.pose;
    box.bbox.size   = object.size;
    vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
    hypothesis.hypothesis.class_id = object.label;
    hypothesis.hypothesis.score    = object.existence;
    hypothesis.pose.pose           = object.pose;
    box.results.push_back(std::move(hypothesis));
    return box;
}

}  // namespace

canopy_msgs::msg::WorldObject
WorldModelNode::toMessage(const WorldSnapshot& world, const MappedObject& object, double now_s) const
{
    canopy_msgs::msg::WorldObject out;
    out.id          = objectId(object.id);
    out.label       = object.label();
    out.name        = object.name;
    out.caption     = object.caption;
    out.other_names = object.other_names;
    out.confidence  = object.confidence();
    if (const Room* room = world.roomAt(object.box_centre.x(), object.box_centre.y()))
    {
        out.room_id = room->id;
    }
    out.support_id      = object.support > 0 ? objectId(object.support) : std::string{};
    const Footprint box = world.footprintOf(object);
    out.pose = poseOf(box.centre.x(), box.centre.y(), 0.5 * (object.z_min + object.z_max), box.yaw);
    out.size.x       = box.size.x();
    out.size.y       = box.size.y();
    out.size.z       = object.height();
    out.observations = static_cast<std::uint32_t>(object.observations);
    out.first_seen   = detail::stampOf(object.first_seen);
    out.last_seen    = detail::stampOf(object.last_seen);
    out.state        = static_cast<std::uint8_t>(object.state);
    out.existence    = static_cast<float>(object.existence.probability(now_s));
    out.robot        = robotOfSource(object.seen_by);
    out.held_by      = object.held_by;
    for (const int id : object.may_be)
    {
        out.may_be.push_back(objectId(id));
    }
    if (object.look.stamp > 0.0)
    {
        out.looked_at   = detail::stampOf(object.look.stamp);
        out.look_shown  = object.look.shown;
        out.look_hidden = object.look.hidden;
        out.hidden_by   = object.look.behind > 0 ? objectId(object.look.behind) : std::string{};
    }
    if (const ExpectedPlace* guess = object.guess())
    {
        out.expected.push_back(toMessage(world, *guess, out.existence));
    }
    for (const LikelyPlace& at : likelyPlaces(
             object.expected,
             box,
             object.existence.probability(now_s),
             now_s,
             objects_.params().expectation))
    {
        if (at.share >= kLeastShare)
        {
            out.expected.push_back(toMessage(world, *at.place, at.share));
        }
    }
    for (std::size_t source = 0; source < source_names_.size() && source < 32; ++source)
    {
        if (object.observedBy(static_cast<SourceId>(source)))
        {
            out.sources.push_back(source_names_[source]);
        }
    }
    return out;
}

canopy_msgs::msg::ExpectedPlace
WorldModelNode::toMessage(const WorldSnapshot& world, const ExpectedPlace& place, double share)
{
    canopy_msgs::msg::ExpectedPlace out;
    out.why  = std::string(whyName(place.why));
    out.pose = poseOf(
        place.box.centre.x(),
        place.box.centre.y(),
        0.5 * (place.z_min + place.z_max),
        place.box.yaw);
    out.size.x       = place.box.size.x();
    out.size.y       = place.box.size.y();
    out.size.z       = place.z_max - place.z_min;
    const Room* room = world.roomAt(place.box.centre.x(), place.box.centre.y());
    out.room_id    = !place.room.empty() ? place.room : room != nullptr ? room->id : std::string{};
    out.support_id = place.support > 0 ? objectId(place.support) : std::string{};
    out.share      = static_cast<float>(share);
    out.since      = detail::stampOf(place.since);
    out.times      = static_cast<std::uint32_t>(place.times);
    out.detail     = place.detail;
    return out;
}

std::vector<canopy_msgs::msg::ExpectedPlace>
WorldModelNode::toldMessages(const WorldSnapshot& world, const ToldThing& thing, double now_s) const
{
    std::vector<canopy_msgs::msg::ExpectedPlace> places;
    for (const LikelyPlace& at :
         likelyPlaces(thing.places, {}, 0.0, now_s, objects_.params().expectation))
    {
        places.push_back(toMessage(world, *at.place, at.share));
    }
    return places;
}

void WorldModelNode::publishTiming()
{
    diagnostic_msgs::msg::DiagnosticArray array;
    array.header.stamp = now();
    const auto ms      = [](double seconds) { return std::format("{:.3f}", seconds * 1e3); };
    const auto entry   = [](std::string key, std::string value) {
        diagnostic_msgs::msg::KeyValue pair;
        pair.key   = std::move(key);
        pair.value = std::move(value);
        return pair;
    };
    const auto report = [&](std::string_view path, LatencyHistogram& histogram) {
        diagnostic_msgs::msg::DiagnosticStatus status;
        status.level       = diagnostic_msgs::msg::DiagnosticStatus::OK;
        status.name        = std::format("canopy: {}", path);
        status.hardware_id = "canopy";
        status.message     = std::format(
            "p50 {} ms, p99 {} ms, {} runs",
            ms(histogram.quantile(0.5)),
            ms(histogram.quantile(0.99)),
            histogram.count());
        status.values = { entry("count", std::to_string(histogram.count())),
                          entry("mean_ms", ms(histogram.mean())),
                          entry("p50_ms", ms(histogram.quantile(0.5))),
                          entry("p90_ms", ms(histogram.quantile(0.9))),
                          entry("p99_ms", ms(histogram.quantile(0.99))),
                          entry("max_ms", ms(histogram.max())) };
        array.status.push_back(std::move(status));
        histogram.reset();
    };
    report("depth", depth_timing_.since_publish);
    report("masks", mask_timing_.since_publish);
    report("cloud", cloud_timing_.since_publish);
    report("observations", observation_timing_.since_publish);
    report("state", state_timing_.since_publish);
    report("plan", plan_timing_.since_publish);
    // How closely each robot's surroundings are watched, and what that costs the detectors.
    diagnostic_msgs::msg::DiagnosticStatus pace;
    pace.level       = diagnostic_msgs::msg::DiagnosticStatus::OK;
    pace.name        = "canopy: pace";
    pace.hardware_id = "canopy";
    for (std::size_t robot = 0; robot < robots_.size(); ++robot)
    {
        const std::string name(paceName(paceOf(robot)));
        pace.message += (pace.message.empty() ? "" : ", ") + name;
        pace.values.push_back(entry(robots_[robot].id.empty() ? "robot" : robots_[robot].id, name));
    }
    pace.values.push_back(
        entry("keyframes", std::to_string(std::exchange(keyframes_published_, 0))));
    array.status.push_back(std::move(pace));
    timing_pub_->publish(array);
}

void WorldModelNode::publishState()
{
    if (cells_.empty())
    {
        return;
    }
    carryHeld();
    forgetPassers();
    // Walls keep arriving from the LiDAR while the robot explores; rooms follow them.
    const int  seen = walls_.wallCells() + walls_.clearedCells();
    const bool walls_grew =
        walls_.ready() && seen > structure_cells_segmented_ + (structure_cells_segmented_ / 20);

    if ((map_changed_ || walls_grew) && (now() - last_segmented_).seconds() >= resegment_period_s_)
    {
        resegment();
    }
    typeRooms();
    // The map's outline under each floor object, its sides then set by what they face.
    const cv::Mat plan = structureReady() ? floorPlan() : cv::Mat();
    FittedBoxes   fitted =
        fitToMap(objects_.objects(), furnitureCells(plan), geometry_, map_fit_params_, plan);
    settleSides(fitted, plan, walls_.walls(0), geometry_, map_fit_params_);
    fitted_ = std::make_shared<const FittedBoxes>(std::move(fitted));

    const auto                       stamp = now();
    const std::vector<CoverageTally> tallies =
        coverage_.tally(rooms_.labels(), static_cast<int>(rooms_.rooms().size()));
    std::vector<int> object_counts(rooms_.rooms().size() + 1, 0);
    for (const MappedObject& object : objects_.objects())
    {
        if (shown(object))
        {
            ++object_counts[static_cast<std::size_t>(std::clamp(
                rooms_.labelAt(object.box_centre.x(), object.box_centre.y()),
                0,
                static_cast<int>(rooms_.rooms().size())))];
        }
    }

    canopy_msgs::msg::RoomArray rooms;
    rooms.header.stamp    = stamp;
    rooms.header.frame_id = map_frame_;
    for (std::size_t slot = 0; slot < rooms_.rooms().size(); ++slot)
    {
        const Room&            state = rooms_.rooms()[slot];
        const CoverageTally&   tally = tallies[slot + 1];
        canopy_msgs::msg::Room room;
        room.id              = state.id;
        room.name            = state.name;
        room.type            = state.type;
        room.type_confidence = static_cast<float>(state.type_confidence);
        room.type_source     = std::string(typeSourceName(state.type_source));
        for (const cv::Point2d& corner : state.region.outline)
        {
            geometry_msgs::msg::Point32 point;
            point.x = static_cast<float>(corner.x);
            point.y = static_cast<float>(corner.y);
            room.outline.points.push_back(point);
        }
        room.centroid.x = state.region.centroid_x;
        room.centroid.y = state.region.centroid_y;
        room.area       = static_cast<float>(state.region.area);
        for (const RegionContact& contact : state.region.contacts)
        {
            canopy_msgs::msg::Doorway doorway;
            if (const Room* other = rooms_.byLabel(contact.to_label))
            {
                doorway.to_room = other->id;
            }
            doorway.centre.x = contact.x;
            doorway.centre.y = contact.y;
            doorway.width    = static_cast<float>(contact.width);
            room.doorways.push_back(doorway);
        }
        const auto share = [](int seen, int total) {
            return total > 0 ? static_cast<float>(seen) / static_cast<float>(total) : 0.0F;
        };
        room.floor_coverage     = share(tally.floor_seen, tally.floor);
        room.face_coverage      = share(tally.face_seen, tally.face);
        room.surface_coverage   = share(tally.surface_seen, tally.surface);
        room.unobservable_cells = static_cast<std::uint32_t>(tally.unobservable);
        room.object_count       = static_cast<std::uint32_t>(object_counts[slot + 1]);
        rooms.rooms.push_back(std::move(room));
    }
    rooms_pub_->publish(rooms);

    // The list queries answer from, with the boxes just fitted.
    publishSnapshot();
    const auto                         snapshot = world();
    canopy_msgs::msg::WorldObjectArray objects;
    objects.header = rooms.header;
    vision_msgs::msg::Detection3DArray boxes;
    boxes.header = rooms.header;
    for (const auto& object : snapshot->objects)
    {
        if (snapshot->shown(*object))
        {
            objects.objects.push_back(toMessage(*snapshot, *object, stamp.seconds()));
            boxes.detections.push_back(detectionOf(objects.objects.back()));
        }
    }
    for (const ToldThing& thing : *snapshot->told)
    {
        canopy_msgs::msg::ToldThing told;
        told.words  = thing.words;
        told.places = toldMessages(*snapshot, thing, stamp.seconds());
        objects.told.push_back(std::move(told));
    }
    objects_pub_->publish(objects);
    detections_pub_->publish(boxes);

    nav_msgs::msg::OccupancyGrid coverage;
    coverage.header                    = rooms.header;
    coverage.info.resolution           = static_cast<float>(geometry_.resolution);
    coverage.info.width                = static_cast<std::uint32_t>(geometry_.width);
    coverage.info.height               = static_cast<std::uint32_t>(geometry_.height);
    coverage.info.origin.position.x    = geometry_.origin_x;
    coverage.info.origin.position.y    = geometry_.origin_y;
    coverage.info.origin.orientation.w = 1.0;
    coverage.data                      = coverage_.statusGrid();
    coverage_pub_->publish(coverage);

    publishMarkers(tallies);
    extendTrails();
}

}  // namespace canopy
