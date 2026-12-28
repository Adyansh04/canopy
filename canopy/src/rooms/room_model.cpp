/**
 * @file room_model.cpp
 * @brief The map's rooms kept across re-segmentation.
 */

#include "canopy/rooms/room_model.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "canopy/objects/object_map.hpp"
#include "canopy/objects/object_search.hpp"

namespace canopy
{
namespace
{

/// Least intersection over union for a new region to continue a room.
constexpr double kSameRoomIoU = 0.2;
/// Furniture and walls sit on occupied cells, outside every room: the nearest room this close
/// counts, m.
constexpr double kNearestRoomReach = 1.5;

/// "room A" .. "room Z", then "room 27" and on: short names people can say.
std::string roomAlias(int number)
{
    if (number >= 1 && number <= 26)
    {
        return std::string("room ") + static_cast<char>('A' + number - 1);
    }
    return "room " + std::to_string(number);
}

}  // namespace

void RoomModel::resegment(
    const cv::Mat& walls_only, const GridGeometry& geometry, const RoomSegmentationParams& params)
{
    ++version_;
    Segmentation segmentation = segmentRooms(walls_only, geometry, params);

    const int              previous_count = static_cast<int>(rooms_.size());
    const std::vector<int> match          = matchRegions(
        labels_,
        previous_count,
        segmentation.labels,
        static_cast<int>(segmentation.regions.size()),
        kSameRoomIoU);

    std::vector<Room> rooms;
    rooms.reserve(segmentation.regions.size());
    for (std::size_t slot = 0; slot < segmentation.regions.size(); ++slot)
    {
        Room      room;
        const int before = match[slot];
        if (before > 0 && before <= previous_count)
        {
            room = rooms_[static_cast<std::size_t>(before - 1)];
        }
        else
        {
            room.id   = "R" + std::to_string(next_room_);
            room.name = roomAlias(next_room_);
            ++next_room_;
        }
        room.region = segmentation.regions[slot];
        rooms.push_back(std::move(room));
    }
    rooms_    = std::move(rooms);
    labels_   = std::move(segmentation.labels);
    geometry_ = geometry;
    // Rooms that touch along more than the widest doorway are one open space, and so are those
    // each shares one with.
    spaces_.resize(rooms_.size());
    std::iota(spaces_.begin(), spaces_.end(), 1);
    for (bool joined = true; joined;)
    {
        joined = false;
        for (const Room& room : rooms_)
        {
            int& space = spaces_[static_cast<std::size_t>(room.region.label - 1)];
            for (const RegionContact& contact : room.region.contacts)
            {
                const int other = spaces_[static_cast<std::size_t>(contact.to_label - 1)];
                if (contact.width > params.max_doorway_width && other < space)
                {
                    space  = other;
                    joined = true;
                }
            }
        }
    }
}

void RoomModel::resample(const GridGeometry& geometry)
{
    ++version_;
    if (!labels_.empty() && !(geometry == geometry_))
    {
        labels_ = resampleLabels(labels_, geometry_, geometry);
    }
    geometry_ = geometry;
}

void RoomModel::reserveIds(int next_room)
{
    ++version_;
    next_room_ = std::max(next_room_, next_room);
}

void RoomModel::applyRecords(const std::vector<RoomRecord>& records)
{
    ++version_;
    for (const RoomRecord& record : records)
    {
        const int label = labelAt(record.x, record.y);
        if (label <= 0 || label > static_cast<int>(rooms_.size()))
        {
            continue;
        }
        Room& room           = rooms_[static_cast<std::size_t>(label - 1)];
        room.id              = record.id;
        room.name            = record.name;
        room.type            = record.type;
        room.type_confidence = record.type_confidence;
        room.type_source     = record.type_source;
        room.checked         = record.checked;
    }
}

std::vector<RoomRecord> RoomModel::records() const
{
    std::vector<RoomRecord> out;
    out.reserve(rooms_.size());
    for (const Room& room : rooms_)
    {
        const Eigen::Vector2d inside = pointIn(room);
        RoomRecord            record{ .id              = room.id,
                                      .name            = room.name,
                                      .type            = room.type,
                                      .type_confidence = room.type_confidence,
                                      .type_source     = room.type_source,
                                      .x               = inside.x(),
                                      .y               = inside.y(),
                                      .checked         = room.checked,
                                      .outline         = {} };
        record.outline.reserve(room.region.outline.size());
        for (const cv::Point2d& corner : room.region.outline)
        {
            record.outline.emplace_back(corner.x, corner.y);
        }
        out.push_back(std::move(record));
    }
    return out;
}

bool RoomModel::typeFromObjects(const ObjectMap& objects, const RoomTypeTable& table, double settled)
{
    ++version_;
    if (table.types.empty())
    {
        return false;
    }
    std::vector<std::vector<std::string>> labels(rooms_.size());
    for (const MappedObject& object : objects.objects())
    {
        if (object.state != ObjectState::kActive || !objects.confirmed(object))
        {
            continue;
        }
        const int label = labelAt(object.box_centre.x(), object.box_centre.y());
        if (label > 0 && label <= static_cast<int>(rooms_.size()))
        {
            labels[static_cast<std::size_t>(label - 1)].push_back(object.label());
        }
    }
    bool changed = false;
    for (std::size_t slot = 0; slot < rooms_.size(); ++slot)
    {
        Room&            room = rooms_[slot];
        const RoomTyping typing =
            classifyRoom(table, labels[slot], room.region.length, room.region.width);
        if (objectsRetype(typing, { room.type, room.type_confidence }, room.type_source, settled))
        {
            room.type            = typing.type;
            room.type_confidence = typing.probability;
            room.type_source     = typing.type.empty() ? TypeSource::kNone : TypeSource::kObjects;
            changed              = true;
        }
    }
    return changed;
}

bool RoomModel::takeDescription(std::string_view id, std::string_view type, double confidence)
{
    ++version_;
    // "other" is the describer finding none of the types fit: no answer to keep.
    if (type.empty() || type == "other")
    {
        return false;
    }
    bool changed = false;
    for (Room& room : rooms_)
    {
        if (room.id == id && room.type_source != TypeSource::kOperator)
        {
            room.type            = std::string(type);
            room.type_confidence = confidence;
            room.type_source     = TypeSource::kDescriber;
            changed              = true;
        }
    }
    return changed;
}

int RoomModel::labelAt(double x, double y) const
{
    if (labels_.empty())
    {
        return 0;
    }
    const CellIndex cell  = geometry_.toCell(x, y);
    const int       reach = geometry_.cellsFor(kNearestRoomReach);
    for (int radius = 0; radius <= reach; ++radius)
    {
        for (int dy = -radius; dy <= radius; ++dy)
        {
            for (int dx = -radius; dx <= radius; ++dx)
            {
                if (std::max(std::abs(dx), std::abs(dy)) != radius ||
                    !geometry_.contains(cell.x + dx, cell.y + dy))
                {
                    continue;
                }
                const int label = labels_.at<int>(cell.y + dy, cell.x + dx);
                if (label > 0)
                {
                    return label;
                }
            }
        }
    }
    return 0;
}

int RoomModel::openSpaceAt(double x, double y) const
{
    const int label = labelAt(x, y);
    return label > 0 ? spaces_[static_cast<std::size_t>(label - 1)] : 0;
}

const Room* RoomModel::byLabel(int label) const
{
    return label > 0 && label <= static_cast<int>(rooms_.size()) ?
               &rooms_[static_cast<std::size_t>(label - 1)] :
               nullptr;
}

const Room* RoomModel::byText(std::string_view text) const
{
    for (const Room& room : rooms_)
    {
        if (equalsIgnoringCase(room.id, text) || equalsIgnoringCase(room.name, text) ||
            (!room.type.empty() && equalsIgnoringCase(room.type, text)))
        {
            return &room;
        }
    }
    return nullptr;
}

Eigen::Vector2d RoomModel::pointIn(const Room& room) const
{
    const Eigen::Vector2d centroid(room.region.centroid_x, room.region.centroid_y);
    if (labelAt(centroid.x(), centroid.y()) == room.region.label)
    {
        return centroid;
    }
    for (int index = 0; index < static_cast<int>(geometry_.cellCount()); ++index)
    {
        if (labels_.ptr<int>(0)[index] == room.region.label)
        {
            return { geometry_.centreX(index % geometry_.width),
                     geometry_.centreY(index / geometry_.width) };
        }
    }
    return centroid;
}

}  // namespace canopy
