/**
 * @file change_report.cpp
 * @brief What became of each object since some moment, from its history and the looks at its place.
 */

#include "canopy/query/change_report.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>

#include "canopy/objects/detail/object_support.hpp"

namespace canopy
{
namespace
{

/// An object put back this near where it stood, m, has not moved.
constexpr double kBackM = 0.3;

/// A look that had this share of a place in view, or hidden, says so of the place.
constexpr float kMostly = 0.5F;

/// How sure it is that a thing is gone when nothing but the bulk of another, in its place, says so.
constexpr double kCrowdedOut = 0.7;

/// What the history says of an object since the moment asked about.
struct Story
{
    std::optional<double>          appeared;      // Its first sighting ever, s.
    std::optional<Eigen::Vector2d> stood;         // Before its first move.
    double                         stamp  = 0.0;  // Of the latest event.
    int                            may_be = 0;
};

std::map<int, Story> storiesSince(const WorldSnapshot& world, double since)
{
    std::map<int, Story> stories;
    for (const ObjectEvent& event : *world.events)
    {
        if (event.stamp < since)
        {
            continue;
        }
        Story& story = stories[event.id];
        story.stamp  = event.stamp;
        if (event.kind == ObjectEvent::Kind::kAppeared)
        {
            story.appeared = event.stamp;
            story.may_be   = event.other;
        }
        else if (!story.stood && (event.from || event.kind == ObjectEvent::Kind::kPicked))
        {
            story.stood = event.from.value_or(event.at);
        }
    }
    return stories;
}

/// The place @p object stood at about @p centre: as it was seen there, else its box moved there.
Spot spotAt(const MappedObject& object, const Eigen::Vector2d& centre, double& last_seen)
{
    for (const ExpectedPlace& place : object.expected)
    {
        if (place.why == ExpectedPlace::Why::kStoodHere &&
            (place.box.centre - centre).norm() <= kBackM)
        {
            last_seen = place.since;
            return { .box = place.box, .z_min = place.z_min, .z_max = place.z_max };
        }
    }
    Spot spot{ .box = object.box(), .z_min = object.z_min, .z_max = object.z_max };
    spot.box.centre = centre;
    return spot;
}

/// Whether @p other came after @p object was last seen and fills its place whole, sides and height:
/// both cannot stand there.
bool crowdsOut(const MappedObject& other, const MappedObject& object)
{
    constexpr double kSlackM = 0.05;
    const auto       around  = corners(object.box());
    return other.standsSince() > object.last_seen && other.z_min <= object.z_min + kSlackM &&
           other.z_max >= object.z_max - kSlackM &&
           std::ranges::all_of(around, [&](const Eigen::Vector2d& corner) {
               return detail::within(other.box(), corner, kSlackM);
           });
}

/// What stands where @p gone stood, having come since it was last seen; 0 for nothing.
int successorOf(const WorldSnapshot& world, const MappedObject& gone)
{
    const MappedObject* nearest = nullptr;
    const auto          away    = [&gone](const MappedObject& object) {
        return (object.box_centre - gone.box_centre).norm();
    };
    for (const auto& object : world.objects)
    {
        // Not what it stood on, nor what merely comes near: a good part of its place is taken.
        if (object->id != gone.id && object->id != gone.support && object->held_by.empty() &&
            world.shown(*object) && object->state == ObjectState::kActive &&
            object->standsSince() > gone.last_seen && detail::touching(*object, gone, 0.0) &&
            (detail::within(object->box(), gone.box_centre) ||
             detail::within(gone.box(), object->box_centre)) &&
            (nearest == nullptr || away(*object) < away(*nearest)))
        {
            nearest = object.get();
        }
    }
    return nearest == nullptr ? 0 : nearest->id;
}

}  // namespace

std::string_view changeName(Change::Kind kind)
{
    switch (kind)
    {
        case Change::Kind::kMoved:
            return "moved";
        case Change::Kind::kMissing:
            return "missing";
        case Change::Kind::kReplaced:
            return "replaced";
        case Change::Kind::kNew:
            return "new";
        case Change::Kind::kUnseen:
            return "unseen";
    }
    return {};
}

std::string_view unseenName(Change::Unseen why)
{
    switch (why)
    {
        case Change::Unseen::kNotLookedAt:
            return "not_looked_at";
        case Change::Unseen::kHidden:
            return "hidden";
        case Change::Unseen::kNotRecognised:
            return "not_recognised";
        case Change::Unseen::kUnsure:
            return "unsure";
    }
    return {};
}

std::vector<Change>
changesSince(const WorldSnapshot& world, double since, double now, int gone_after)
{
    const std::map<int, Story> stories = storiesSince(world, since);
    std::vector<Change>        changes;
    for (const auto& pointer : world.objects)
    {
        const MappedObject& object = *pointer;
        // What a clean-up or a person took out never was there.
        if (!world.confirmed(object) || !object.removed_by.empty())
        {
            continue;
        }
        const auto   found  = stories.find(object.id);
        const Story  story  = found == stories.end() ? Story{} : found->second;
        const double there  = object.existence.probability(now);
        const bool   missed = object.held_by.empty() && object.existence.missedSinceDetected();
        const bool   gone   = missed && (object.state != ObjectState::kActive ||
                                     object.existence.missesSinceDetected() >= gone_after);
        const Spot   stands{ object.box(), object.z_min, object.z_max };
        Change       change{ .kind        = Change::Kind::kMoved,
                             .why         = Change::Unseen::kNotLookedAt,
                             .object      = &object,
                             .stamp       = story.stamp,
                             .seen_before = object.last_seen,
                             .before      = stands,
                             .after       = stands,
                             .other       = 0,
                             .belief      = there };
        if (story.appeared)
        {
            if (gone)
            {
                continue;  // Come and gone since.
            }
            change.kind        = Change::Kind::kNew;
            change.stamp       = object.first_seen;
            change.seen_before = 0.0;
            change.other       = object.may_be.empty() ? story.may_be : object.may_be.front();
        }
        else if (gone)
        {
            change.other = successorOf(world, object);
            change.kind  = change.other != 0 ? Change::Kind::kReplaced : Change::Kind::kMissing;
            change.stamp = object.existence.firstAbsent();
            // Seen moments before, a thing is believed for many looks past it: they say more.
            change.belief =
                std::max(1.0 - there, 1.0 - std::exp2(-object.existence.missesSinceDetected()));
            if (change.stamp < since)
            {
                continue;  // Known before.
            }
        }
        else if (
            story.stood &&
            (!object.held_by.empty() || (*story.stood - object.box_centre).norm() > kBackM))
        {
            change.before = spotAt(object, *story.stood, change.seen_before);
        }
        else if (object.last_seen < since && object.held_by.empty())
        {
            change.kind  = Change::Kind::kUnseen;
            change.stamp = object.look.stamp >= since ? object.look.stamp : 0.0;
            if (missed && object.existence.lastAbsent() >= since)
            {
                change.why   = Change::Unseen::kUnsure;
                change.stamp = object.existence.lastAbsent();
            }
            else if (change.stamp > 0.0 && object.look.shown >= kMostly)
            {
                change.why = Change::Unseen::kNotRecognised;
            }
            else if (change.stamp > 0.0 && object.look.shown + object.look.hidden >= kMostly)
            {
                change.why       = Change::Unseen::kHidden;
                change.other     = object.look.behind;
                const auto hider = std::ranges::find_if(world.objects, [&](const auto& other) {
                    return other->id == change.other;
                });
                if (hider != world.objects.end() && crowdsOut(**hider, object))
                {
                    change.kind   = Change::Kind::kReplaced;
                    change.belief = kCrowdedOut;
                }
            }
        }
        else
        {
            continue;
        }
        changes.push_back(std::move(change));
    }
    return changes;
}

}  // namespace canopy
