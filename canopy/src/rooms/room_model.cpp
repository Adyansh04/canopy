/**
 * @file room_model.cpp
 * @brief The map's rooms kept across re-segmentation.
 */

#include "canopy/rooms/room_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <map>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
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

/// How far to either side of a line that parts a room its two rooms are asked for, m.
constexpr double kBesideCutM = 0.3;

/// Lines that part rooms by their use, in one building.
constexpr std::size_t kMostCuts = 8;

/// A line found again this near the old one, m, and about the same way, is the old one: furniture
/// moves a little, and rooms should not.
constexpr double kSameLineM = 0.75;
constexpr double kSameWay   = 0.95;

/// Gives @p room what @p record says of it, all but its place on the map.
void takeRecord(Room& room, const RoomRecord& record)
{
    room.id              = record.id;
    room.name            = record.name;
    room.type            = record.type;
    room.type_confidence = record.type_confidence;
    room.type_source     = record.type_source;
    room.checked         = record.checked;
    room.drawn           = record.drawn;
}

/// What survives of @p room, which the point @p inside finds again.
RoomRecord recordOf(const Room& room, const Eigen::Vector2d& inside)
{
    RoomRecord record{ .id              = room.id,
                       .name            = room.name,
                       .type            = room.type,
                       .type_confidence = room.type_confidence,
                       .type_source     = room.type_source,
                       .x               = inside.x(),
                       .y               = inside.y(),
                       .checked         = room.checked,
                       .drawn           = room.drawn,
                       .outline         = {} };
    record.outline.reserve(room.region.outline.size());
    for (const cv::Point2d& corner : room.region.outline)
    {
        record.outline.emplace_back(corner.x, corner.y);
    }
    return record;
}

/// The outlines operators drew, in the order of the rooms that have one.
std::vector<RoomOutline> outlinesOf(const std::vector<Room>& rooms)
{
    std::vector<RoomOutline> drawn;
    for (const Room& room : rooms)
    {
        if (!room.drawn.empty())
        {
            drawn.push_back(room.drawn);
        }
    }
    return drawn;
}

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
    std::vector<Room> drawn = drawnRooms();
    Segmentation      segmentation =
        segmentRooms(walls_only, geometry, params, cuts_, outlinesOf(drawn));

    const int        previous_count = static_cast<int>(rooms_.size());
    std::vector<int> match          = matchRegions(
        labels_,
        previous_count,
        segmentation.labels,
        static_cast<int>(segmentation.regions.size()),
        kSameRoomIoU);
    std::vector<Room> rooms;
    std::vector<bool> placed(drawn.size(), false);
    rooms.reserve(segmentation.regions.size());
    for (std::size_t slot = 0; slot < segmentation.regions.size(); ++slot)
    {
        Room       room;
        const int  before = match[slot];
        const auto filled = segmentation.regions[slot].drawn;
        // An outline says itself whose it is, whatever its region resembles.
        if (filled)
        {
            room            = drawn[*filled];
            placed[*filled] = true;
        }
        else if (
            before > 0 && before <= previous_count &&
            rooms_[static_cast<std::size_t>(before - 1)].drawn.empty())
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
    beyond_.clear();
    for (std::size_t n = 0; n < drawn.size(); ++n)
    {
        if (!placed[n])
        {
            beyond_.push_back(std::move(drawn[n]));
        }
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

bool RoomModel::partByUse(
    const cv::Mat& walls_only, const GridGeometry& geometry, const RoomSegmentationParams& params,
    const std::vector<Furnishing>& things, double yaw, const RoomTypeTable& table,
    const RoomUseParams& uses)
{
    const std::vector<RoomOutline> drawn  = outlinesOf(drawnRooms());
    const auto                     theirs = [this](const Region& region) {
        const Room* room = byLabel(labelAt(region.centroid_x, region.centroid_y));
        return region.drawn || (room != nullptr && isSettled(*room));
    };
    // A line beside a room somebody has settled stands: joined there, the two would lose one's id.
    const auto stands = [this](const RoomCut& cut) {
        return std::ranges::any_of(std::array{ -kBesideCutM, kBesideCutM }, [&](double beside) {
            const Eigen::Vector2d at   = cut.at + (beside * cut.across);
            const Room*           room = byLabel(labelAt(at.x(), at.y()));
            return room != nullptr && isSettled(*room);
        });
    };
    // Whether the line parts the building into one room more, each part worth the name.
    const auto parts = [&](const std::vector<RoomCut>& cuts, const Segmentation& before) {
        const Segmentation after = segmentRooms(walls_only, geometry, params, cuts, drawn);
        const auto         large = [&](const Segmentation& rooms) {
            return std::ranges::count_if(rooms.regions, [&](const Region& region) {
                return region.area >= uses.min_area;
            });
        };
        return after.regions.size() == before.regions.size() + 1 &&
               large(after) == large(before) + 1;
    };
    std::vector<RoomCut> cuts;
    if (uses.enabled)
    {
        std::ranges::copy_if(cuts_, std::back_inserter(cuts), stands);
    }
    for (bool found = uses.enabled; found && cuts.size() < kMostCuts;)
    {
        found                    = false;
        const Segmentation rooms = segmentRooms(walls_only, geometry, params, cuts, drawn);
        for (const Region& region : rooms.regions)
        {
            if (region.area < 2.0 * uses.min_area || theirs(region))
            {
                continue;
            }
            std::vector<Furnishing> inside;
            for (const Furnishing& thing : things)
            {
                if (labelNear(rooms.labels, geometry, thing.box.centre, kNearestRoomReach) ==
                    region.label)
                {
                    inside.push_back(thing);
                }
            }
            if (const auto cut = cutByUse(inside, yaw, table, uses))
            {
                cuts.push_back(*cut);
                found = parts(cuts, rooms);
                if (found)
                {
                    break;
                }
                cuts.pop_back();
            }
        }
    }
    const bool same =
        std::ranges::is_permutation(cuts, cuts_, [](const RoomCut& one, const RoomCut& other) {
            return std::abs(one.across.dot(other.across)) > kSameWay &&
                   std::abs((one.at - other.at).dot(one.across)) < kSameLineM;
        });
    if (same)
    {
        return false;
    }
    cuts_ = std::move(cuts);
    resegment(walls_only, geometry, params);
    return true;
}

void RoomModel::restoreShapes(std::vector<RoomCut> cuts, const std::vector<RoomRecord>& records)
{
    ++version_;
    cuts_ = std::move(cuts);
    labels_.release();
    rooms_.clear();
    beyond_.clear();
    for (const RoomRecord& record : records)
    {
        if (!record.drawn.empty())
        {
            takeRecord(rooms_.emplace_back(), record);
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
        if (!record.drawn.empty())
        {
            continue;
        }
        const auto undrawn = [this](int label) {
            return label > 0 && label <= static_cast<int>(rooms_.size()) &&
                   rooms_[static_cast<std::size_t>(label - 1)].drawn.empty();
        };
        int label = labelAt(record.x, record.y);
        if (!undrawn(label) && !labels_.empty() && record.outline.size() >= 3)
        {
            // A plan has taken the part its point lies in: it is what holds most of the rest.
            std::vector<cv::Point> corners;
            for (const Eigen::Vector2d& corner : record.outline)
            {
                const CellIndex cell = geometry_.toCell(corner.x(), corner.y());
                corners.emplace_back(cell.x, cell.y);
            }
            cv::Mat was(labels_.size(), CV_8UC1, cv::Scalar(0));
            cv::fillPoly(was, std::vector{ corners }, cv::Scalar(255));
            std::map<int, int> cells;
            for (int y = 0; y < was.rows; ++y)
            {
                for (int x = 0; x < was.cols; ++x)
                {
                    if (was.at<std::uint8_t>(y, x) != 0 && undrawn(labels_.at<int>(y, x)))
                    {
                        ++cells[labels_.at<int>(y, x)];
                    }
                }
            }
            const auto most =
                std::ranges::max_element(cells, {}, [](const auto& c) { return c.second; });
            label = most == cells.end() ? 0 : most->first;
        }
        if (undrawn(label))
        {
            takeRecord(rooms_[static_cast<std::size_t>(label - 1)], record);
        }
    }
}

std::vector<Room> RoomModel::drawnRooms() const
{
    std::vector<Room> drawn;
    std::ranges::copy_if(rooms_, std::back_inserter(drawn), [](const Room& room) {
        return !room.drawn.empty();
    });
    drawn.insert(drawn.end(), beyond_.begin(), beyond_.end());
    return drawn;
}

bool RoomModel::isSettled(const Room& room)
{
    return !room.drawn.empty() || room.checked || room.type_source == TypeSource::kOperator;
}

std::vector<RoomRecord> RoomModel::records() const
{
    std::vector<RoomRecord> out;
    out.reserve(rooms_.size() + beyond_.size());
    for (const Room& room : rooms_)
    {
        out.push_back(recordOf(room, pointIn(room)));
    }
    for (const Room& room : beyond_)
    {
        Eigen::Vector2d middle = Eigen::Vector2d::Zero();
        for (const Eigen::Vector2d& corner : room.drawn)
        {
            middle += corner / static_cast<double>(room.drawn.size());
        }
        out.push_back(recordOf(room, middle));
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
    return labels_.empty() ? 0 : labelNear(labels_, geometry_, { x, y }, kNearestRoomReach);
}

int RoomModel::openSpaceAt(double x, double y) const
{
    const int label = labelAt(x, y);
    return label > 0 ? spaces_[static_cast<std::size_t>(label - 1)] : 0;
}

int RoomModel::spaceOf(const Footprint& thing, const Eigen::Vector2d& seen_from) const
{
    // No wall lies between it and where it was seen from: the first floor that way is on its side.
    const Eigen::Vector2d way    = seen_from - thing.centre;
    const double          length = std::max(way.norm(), 1e-9);
    const double          step   = geometry_.resolution;
    const int             steps  = static_cast<int>(std::min(length, kNearestRoomReach) / step);
    for (int n = 0; n <= steps; ++n)
    {
        const Eigen::Vector2d at   = thing.centre + (way * (n * step / length));
        const CellIndex       cell = geometry_.toCell(at.x(), at.y());
        const int label            = geometry_.contains(cell) ? labels_.at<int>(cell.y, cell.x) : 0;
        if (label > 0)
        {
            return spaces_[static_cast<std::size_t>(label - 1)];
        }
    }
    return openSpaceAt(thing.centre.x(), thing.centre.y());
}

bool RoomModel::faces(
    const Eigen::Vector2d& spot, const Footprint& thing, const Eigen::Vector2d& seen_from) const
{
    if (labels_.empty())
    {
        return true;
    }
    // Nearer to its box than this, what is no floor is the thing itself, a little beside its box.
    constexpr double      kAroundM = 0.2;
    const Eigen::Vector2d way      = detail::nearestWithin(thing, spot) - spot;
    const double          length   = std::max(way.norm(), 1e-9);
    const double          step     = geometry_.resolution;
    const int steps = std::max(1, static_cast<int>(std::ceil((length - kAroundM) / step)));
    int       last  = 0;
    for (int n = 0; n < steps; ++n)
    {
        const Eigen::Vector2d at   = spot + (way * (n * step / length));
        const CellIndex       cell = geometry_.toCell(at.x(), at.y());
        last                       = geometry_.contains(cell) ? labels_.at<int>(cell.y, cell.x) : 0;
        if (last == 0)
        {
            return false;
        }
    }
    const int space = spaceOf(thing, seen_from);
    return space == 0 || spaces_[static_cast<std::size_t>(last - 1)] == space;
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
