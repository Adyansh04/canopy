/**
 * @file object_moves.cpp
 * @brief An object found somewhere new after it went missing from its old place keeps its id.
 */

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>

#include "canopy/objects/detail/object_support.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{
namespace
{

/// The least time in which an object can have been carried to its new place, between its last
/// sighting at the old one and the first at the new, as a share of the time the new one was known
/// before the old was found gone. Less likely: that it went later, and this is another.
constexpr double kCarriedShare = 0.2;

/// Two like things one look round shows, this many seconds apart or less, may be two: past that,
/// one may as well have been carried over while the robot looked elsewhere, s.
constexpr double kOneLookS = 20.0;

}  // namespace

MappedObject* ObjectMap::movedFrom(const MappedObject& fresh)
{
    MappedObject* found   = nullptr;
    double        nearest = std::numeric_limits<double>::infinity();
    for (MappedObject& old : objects_)
    {
        const double distance = (old.box_centre - fresh.box_centre).norm();
        // One a robot put down is expected about there, in whatever room, and whether or not
        // anything has looked at the spot the hand gave.
        const bool expected = old.placed && distance <= params_.placed_reach_m;
        // Never one an operator or a clean-up removed.
        const bool missing = expected || (takenForGone(old) && old.removed_by.empty());
        // Counted from the look that found its place empty, not from its last sighting: a world
        // resumed hours later still links what was moved while the robot was away.
        const double apart = std::abs(fresh.first_seen - old.existence.lastAbsent());
        if (old.id == fresh.id || !missing || !confirmed(old) || fresh.first_seen < old.last_seen ||
            (!expected && apart > params_.relink_s))
        {
            continue;
        }
        // Found moments after the old one was last seen, and long before that was found gone, it is
        // another of its kind: one carried over would have gone in just those moments.
        if (!expected &&
            fresh.first_seen - old.last_seen <
                std::min(kOneLookS, kCarriedShare * (old.existence.lastAbsent() - fresh.first_seen)))
        {
            continue;
        }
        const bool kin = old.label() == fresh.label() ||
                         similarity(old.embedding, fresh.embedding) >= params_.kin_similarity;
        const bool same_room =
            expected || !room_of_ || room_of_(old.box_centre) == room_of_(fresh.box_centre);
        // Of two gone at once, the one that would have moved the least.
        if (kin && same_room && distance < nearest)
        {
            found   = &old;
            nearest = distance;
        }
    }
    return found;
}

bool ObjectMap::handled(int id) const
{
    return std::ranges::any_of(events_, [id](const ObjectEvent& event) {
        return event.id == id && event.kind == ObjectEvent::Kind::kPicked;
    });
}

bool ObjectMap::takenForGone(const MappedObject& object) const
{
    // One look can see past what is there, a small object's top or an edge a pose error away;
    // a belief already low needs no second look.
    return object.state != ObjectState::kActive ||
           object.existence.missesSinceDetected() >= params_.relink_misses;
}

void ObjectMap::inheritNeighbours(int from, int to)
{
    for (auto entry = apart_.begin(); entry != apart_.end();)
    {
        const auto [pair, frames] = *entry;
        if (pair.first != from && pair.second != from)
        {
            ++entry;
            continue;
        }
        entry           = apart_.erase(entry);
        const int other = pair.first == from ? pair.second : pair.first;
        if (other != to)
        {
            int& known = apart_[{ std::min(to, other), std::max(to, other) }];
            known      = std::max(known, frames);
        }
    }
}

std::vector<std::pair<int, int>> ObjectMap::linkMoves(double now)
{
    std::vector<std::pair<int, int>> moved;
    while (true)
    {
        // Of all that could be one moved, the pair that would have moved the least first: two new
        // mugs may both be the missing one.
        auto          fresh   = objects_.end();
        MappedObject* old     = nullptr;
        double        nearest = std::numeric_limits<double>::infinity();
        for (auto candidate = objects_.begin(); candidate != objects_.end(); ++candidate)
        {
            // One found while the other was out of sight, in either order: seen at its new place
            // first, it is linked once the old place is seen empty.
            if (candidate->state != ObjectState::kActive || !confirmed(*candidate) ||
                candidate->existence.missedSinceDetected())
            {
                continue;
            }
            // What a robot has had in its hand keeps the id its task knows it by.
            MappedObject* from = movedFrom(*candidate);
            if (from != nullptr && handled(candidate->id))
            {
                continue;
            }
            const double distance =
                from != nullptr ? (from->box_centre - candidate->box_centre).norm() : nearest;
            if (distance < nearest)
            {
                fresh   = candidate;
                old     = from;
                nearest = distance;
            }
        }
        if (old == nullptr)
        {
            return moved;
        }
        const Footprint was   = old->box();
        const bool      stood = detail::footprintsMeet(was, fresh->box(), 0.0);
        // Where an operator drew its box is where it stood.
        old->box_pinned = old->box_pinned && stood;
        // The sighting at its new place shows the move, also when a look at the old place in this
        // step is what took the old object for gone.
        const SourceId by = fresh->touched_by != kNoSource ? fresh->touched_by :
                            fresh->seen_by != kNoSource    ? fresh->seen_by :
                                                             old->touched_by;
        // The id stays; where it is, what it looks like and the belief are the new sighting's.
        old->voxels          = std::move(fresh->voxels);
        old->sighting_stamps = std::move(fresh->sighting_stamps);
        old->observations += fresh->observations;
        for (const auto& [label, weight] : fresh->votes)
        {
            old->votes[label] += weight;
        }
        if (!fresh->embedding.empty())
        {
            old->embedding       = std::move(fresh->embedding);
            old->embedding_count = fresh->embedding_count;
        }
        old->last_seen       = fresh->last_seen;
        old->seen_by         = fresh->seen_by;
        old->seen_from       = fresh->seen_from;
        old->top_seen        = fresh->top_seen;
        old->best_view_score = fresh->best_view_score;
        old->existence       = fresh->existence;
        old->sources |= fresh->sources;
        old->touched_by = by;
        old->state      = ObjectState::kActive;
        refreshShape(*old);
        old->words.clear();
        // Found where it was put down, or still where it stood, it has not moved.
        const bool placed  = std::exchange(old->placed, false);
        const auto noted   = noted_.find(old->id);
        const bool missing = noted != noted_.end() && noted->second.state != ObjectState::kActive;
        if (!placed && (!stood || missing))
        {
            record({ .stamp  = now,
                     .id     = old->id,
                     .kind   = stood ? ObjectEvent::Kind::kSeenAgain : ObjectEvent::Kind::kMoved,
                     .label  = old->label(),
                     .at     = old->box_centre,
                     .other  = 0,
                     .detail = {},
                     .from   = stood ? std::nullopt : std::optional(was.centre),
                     .source = by });
        }
        noted_[old->id] = Noted{ ObjectState::kActive, old->box() };
        // Already in the history under its own id, that story goes on under the old one.
        if (noted_.erase(fresh->id) > 0)
        {
            record({ .stamp  = now,
                     .id     = fresh->id,
                     .kind   = ObjectEvent::Kind::kMerged,
                     .label  = old->label(),
                     .at     = old->box_centre,
                     .other  = old->id,
                     .detail = "moved here from elsewhere",
                     .from   = std::nullopt,
                     .source = by });
        }
        moved.emplace_back(fresh->id, old->id);
        inheritNeighbours(fresh->id, old->id);
        objects_.erase(fresh);
    }
}

}  // namespace canopy
