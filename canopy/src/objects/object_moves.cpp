/**
 * @file object_moves.cpp
 * @brief An object found somewhere new after it went missing from its old place keeps its id.
 */

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>

#include "canopy/objects/object_map.hpp"

namespace canopy
{

MappedObject* ObjectMap::movedFrom(const MappedObject& fresh)
{
    MappedObject* found   = nullptr;
    double        nearest = std::numeric_limits<double>::infinity();
    for (MappedObject& old : objects_)
    {
        // Never one an operator or a clean-up removed.
        const bool missing = takenForGone(old) && old.removed_by.empty();
        // Counted from the look that found its place empty, not from its last sighting: a world
        // resumed hours later still links what was moved while the robot was away.
        const double apart = std::abs(fresh.first_seen - old.existence.lastAbsent());
        if (old.id == fresh.id || !missing || !confirmed(old) || fresh.first_seen < old.last_seen ||
            apart > params_.relink_s)
        {
            continue;
        }
        const bool kin = old.label() == fresh.label() ||
                         similarity(old.embedding, fresh.embedding) >= params_.kin_similarity;
        const bool same_room = !room_of_ || room_of_(old.box_centre) == room_of_(fresh.box_centre);
        // Of two gone at once, the one that would have moved the least.
        const double distance = (old.box_centre - fresh.box_centre).norm();
        if (kin && same_room && distance < nearest)
        {
            found   = &old;
            nearest = distance;
        }
    }
    return found;
}

bool ObjectMap::takenForGone(const MappedObject& object) const
{
    // One look can see past what is there, a small object's top or an edge a pose error away;
    // a belief already low needs no second look.
    return object.state != ObjectState::kActive ||
           object.existence.missesSinceDetected() >= params_.relink_misses;
}

std::vector<std::pair<int, int>> ObjectMap::linkMoves(double now)
{
    std::vector<std::pair<int, int>> moved;
    for (auto fresh = objects_.begin(); fresh != objects_.end();)
    {
        // One found while the other was out of sight, in either order: seen at its new place
        // first, it is linked once the old place is seen empty.
        if (fresh->state != ObjectState::kActive || !confirmed(*fresh) ||
            fresh->existence.missedSinceDetected())
        {
            ++fresh;
            continue;
        }
        MappedObject* old = movedFrom(*fresh);
        if (old == nullptr)
        {
            ++fresh;
            continue;
        }
        const Eigen::Vector2d from = old->box_centre;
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
        record({ .stamp  = now,
                 .id     = old->id,
                 .kind   = ObjectEvent::Kind::kMoved,
                 .label  = old->label(),
                 .at     = old->box_centre,
                 .other  = 0,
                 .detail = {},
                 .from   = from,
                 .source = by });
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
        // Erasing shifts what follows, the old object perhaps: nothing is held across it.
        fresh = objects_.erase(fresh);
    }
    return moved;
}

}  // namespace canopy
