/**
 * @file object_history.cpp
 * @brief Sightings, change events and the history queries over them.
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{

namespace
{

std::string lowered(std::string_view text)
{
    std::string out(text);
    std::ranges::transform(out, out.begin(), [](unsigned char c) { return std::tolower(c); });
    return out;
}

/// The id an "O12" names, or 0.
int idNamed(std::string_view text)
{
    if (text.size() < 2 || (text[0] != 'O' && text[0] != 'o') ||
        !std::all_of(text.begin() + 1, text.end(), [](unsigned char c) { return std::isdigit(c); }))
    {
        return 0;
    }
    return std::stoi(std::string(text.substr(1)));
}

constexpr std::array<std::pair<ObjectEvent::Kind, std::string_view>, 10> kKindNames{ {
    { ObjectEvent::Kind::kAppeared, "appeared" },
    { ObjectEvent::Kind::kMoved, "moved" },
    { ObjectEvent::Kind::kMissing, "missing" },
    { ObjectEvent::Kind::kSeenAgain, "seen_again" },
    { ObjectEvent::Kind::kRemoved, "removed" },
    { ObjectEvent::Kind::kMerged, "merged" },
    { ObjectEvent::Kind::kPicked, "picked" },
    { ObjectEvent::Kind::kPlaced, "placed" },
    { ObjectEvent::Kind::kRodeAlong, "rode_along" },
    { ObjectEvent::Kind::kTold, "told" },
} };

}  // namespace

bool isNewSighting(std::span<const double> counted, double stamp_s, double gap_s)
{
    return std::ranges::none_of(counted, [&](double other) {
        return std::abs(stamp_s - other) < gap_s;
    });
}

void recordSighting(std::vector<double>& counted, double stamp_s)
{
    counted.insert(std::ranges::upper_bound(counted, stamp_s), stamp_s);
    if (counted.size() > kMaxSightingStamps)
    {
        counted.erase(counted.begin());
    }
}

std::string_view kindName(ObjectEvent::Kind kind)
{
    const auto* found =
        std::ranges::find(kKindNames, kind, &decltype(kKindNames)::value_type::first);
    return found == kKindNames.end() ? std::string_view{} : found->second;
}

std::optional<ObjectEvent::Kind> kindNamed(std::string_view name)
{
    const auto* found =
        std::ranges::find(kKindNames, name, &decltype(kKindNames)::value_type::second);
    return found == kKindNames.end() ? std::nullopt : std::optional(found->first);
}

void ObjectMap::noteChanges(double stamp)
{
    ++version_;
    for (MappedObject& object : objects_)
    {
        note(object, stamp);
        object.touched_by = kNoSource;  // The step is over: what comes next is another's doing.
    }
}

void ObjectMap::record(ObjectEvent event)
{
    // The step reports all it recorded, however few events the history keeps.
    step_events_.push_back(event);
    events_.push_back(std::move(event));
    while (events_.size() > static_cast<std::size_t>(std::max(params_.max_events, 0)))
    {
        events_.pop_front();
    }
}

void ObjectMap::note(const MappedObject& object, double stamp)
{
    // A glimpse waiting to be confirmed may be nothing; it joins the history once it is not.
    if (!confirmed(object))
    {
        return;
    }
    ObjectEvent event{ .stamp  = stamp,
                       .id     = object.id,
                       .kind   = ObjectEvent::Kind::kAppeared,
                       .label  = object.label(),
                       .at     = object.box_centre,
                       .other  = 0,
                       .detail = {},
                       .from   = std::nullopt,
                       .source = object.touched_by };
    const auto  found = noted_.find(object.id);
    if (found == noted_.end())
    {
        event.other = missingKin(object);
        noted_.emplace(object.id, Noted{ object.state, object.box() });
        forgetTold(event.label, stamp);
        record(std::move(event));
        return;
    }
    Noted& last = found->second;
    if (object.state != last.state)
    {
        switch (object.state)
        {
            case ObjectState::kActive:
                event.kind = ObjectEvent::Kind::kSeenAgain;
                break;
            case ObjectState::kStale:
                event.kind = ObjectEvent::Kind::kMissing;
                break;
            case ObjectState::kRemoved:
                event.kind   = ObjectEvent::Kind::kRemoved;
                event.detail = object.removed_by;
                break;
        }
        last = { object.state, object.box() };
        record(std::move(event));
        return;
    }
    // A box still over where the history last put it has grown or been re-estimated, as a big
    // piece of furniture is when seen part at a time; only one clear of that place has moved.
    if (object.state == ObjectState::kActive &&
        (object.box_centre - last.box.centre).norm() >= params_.move_distance &&
        !detail::footprintsMeet(object.box(), last.box, 0.0))
    {
        event.kind = ObjectEvent::Kind::kMoved;
        event.from = last.box.centre;
        last.box   = object.box();
        record(std::move(event));
    }
}

int ObjectMap::missingKin(const MappedObject& object) const
{
    const MappedObject* kin     = nullptr;
    double              nearest = std::numeric_limits<double>::infinity();
    for (const MappedObject& other : objects_)
    {
        // From the look that found it gone, as moveWorth() counts it.
        const double apart = std::abs(object.first_seen - other.existence.lastAbsent());
        if (other.id == object.id || !takenForGone(other) || !confirmed(other) ||
            other.label() != object.label() || object.first_seen < other.last_seen ||
            apart > params_.relink_s)
        {
            continue;
        }
        // The nearest is the likeliest.
        const double distance = (other.box_centre - object.box_centre).norm();
        if (distance < nearest)
        {
            kin     = &other;
            nearest = distance;
        }
    }
    return kin == nullptr ? 0 : kin->id;
}

std::vector<ObjectEvent>
ObjectMap::history(std::string_view query, double since, std::size_t max) const
{
    std::vector<const MappedObject*> named;
    named.reserve(objects_.size());
    for (const MappedObject& object : objects_)
    {
        named.push_back(&object);
    }
    return historyOf(query, events_, named, since, max);
}

std::vector<ObjectEvent> ObjectMap::history(std::set<int> ids, double since, std::size_t max) const
{
    return historyOf(std::move(ids), events_, since, max);
}

std::vector<ObjectEvent> historyOf(
    std::string_view query, const std::deque<ObjectEvent>& events,
    std::span<const MappedObject* const> objects, double since, std::size_t max)
{
    const std::string wanted = lowered(query);
    const int         id     = idNamed(wanted);
    std::set<int>     ids;
    for (const ObjectEvent& event : events)
    {
        if (id != 0 ? event.id == id : lowered(event.label).find(wanted) != std::string::npos)
        {
            ids.insert(event.id);
        }
    }
    for (const MappedObject* object : objects)
    {
        if (id == 0 && !object->name.empty() &&
            lowered(object->name).find(wanted) != std::string::npos)
        {
            ids.insert(object->id);
        }
    }
    return historyOf(std::move(ids), events, since, max);
}

std::vector<ObjectEvent>
historyOf(std::set<int> ids, const std::deque<ObjectEvent>& events, double since, std::size_t max)
{
    // One step along a move either way: what it may have become, and what it may have been.
    std::set<int> linked;
    for (const ObjectEvent& event : events)
    {
        if (event.kind != ObjectEvent::Kind::kAppeared || event.other == 0)
        {
            continue;
        }
        if (ids.contains(event.other))
        {
            linked.insert(event.id);
        }
        if (ids.contains(event.id))
        {
            linked.insert(event.other);
        }
    }
    ids.merge(linked);
    std::vector<ObjectEvent> story;
    for (const ObjectEvent& event : events)
    {
        if (event.stamp >= since && ids.contains(event.id))
        {
            story.push_back(event);
        }
    }
    if (story.size() > max)
    {
        story.erase(story.begin(), story.end() - static_cast<std::ptrdiff_t>(max));
    }
    return story;
}

}  // namespace canopy
