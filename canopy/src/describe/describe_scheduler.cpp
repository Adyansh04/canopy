/**
 * @file describe_scheduler.cpp
 * @brief Which room or object to ask a describer about next, and when to ask again.
 */

#include "canopy/describe/describe_scheduler.hpp"

#include <vector>

#include "canopy/objects/object_search.hpp"

namespace canopy
{

DescribeScheduler::DescribeScheduler(DescribeParams params)
  : params_(params)
{}

DescribeChoice DescribeScheduler::next(
    const RoomModel& rooms, const CoverageMap& coverage, const ObjectMap& objects,
    const std::function<bool(std::string_view)>& has_views,
    const std::function<bool(int)>& has_crop, double now_s) const
{
    std::vector<CoverageTally> tallies;
    for (std::size_t slot = 0; slot < rooms.rooms().size(); ++slot)
    {
        const Room& room = rooms.rooms()[slot];
        if (!has_views(room.id) || room.type_source == TypeSource::kOperator ||
            room.type_source == TypeSource::kDescriber ||
            (!room.type.empty() && room.type_confidence >= params_.rooms_below) ||
            askedSince(room.id, now_s))
        {
            continue;
        }
        if (tallies.empty())
        {
            tallies = coverage.tally(rooms.labels(), static_cast<int>(rooms.rooms().size()));
        }
        const CoverageTally& tally = tallies[slot + 1];
        if (tally.floor == 0 ||
            static_cast<double>(tally.floor_seen) < params_.room_coverage * tally.floor)
        {
            continue;
        }
        return { .kind = DescribeChoice::Kind::kRoom, .room_slot = slot, .object_id = 0 };
    }
    for (const MappedObject& object : objects.objects())
    {
        if (object.state != ObjectState::kActive || object.observations < params_.after ||
            described_.contains(object.id) || !has_crop(object.id) ||
            askedSince(objectId(object.id), now_s))
        {
            continue;
        }
        return { .kind = DescribeChoice::Kind::kObject, .room_slot = 0, .object_id = object.id };
    }
    return {};
}

void DescribeScheduler::asked(const std::string& subject, double now_s)
{
    requested_at_[subject] = now_s;
}

void DescribeScheduler::clear()
{
    requested_at_.clear();
    described_.clear();
}

bool DescribeScheduler::askedSince(const std::string& subject, double now_s) const
{
    const auto asked = requested_at_.find(subject);
    return asked != requested_at_.end() && now_s - asked->second < params_.retry_s;
}

}  // namespace canopy
