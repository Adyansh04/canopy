/**
 * @file world_times.cpp
 * @brief A saved world's stamps, carried into the clock of the session that loads it.
 */

#include <algorithm>
#include <cmath>

#include "canopy/store/world_store.hpp"

namespace canopy
{

double sessionShift(const SavedWorld& world, double now_stamp_s, double now_wall_s)
{
    if (world.saved_wall_s <= 0.0)
    {
        return 0.0;
    }
    // A wall clock set back since the save counts no time as gone by.
    const double since_save = std::max(0.0, now_wall_s - world.saved_wall_s);
    const double shift      = now_stamp_s - since_save - world.saved_stamp_s;
    // Within a second the clocks are one: the stamps stay exactly as saved.
    return std::abs(shift) < 1.0 ? 0.0 : shift;
}

void shiftTimes(SavedWorld& world, double shift_s)
{
    if (shift_s == 0.0)
    {
        return;
    }
    for (MappedObject& object : world.objects)
    {
        object.first_seen += shift_s;
        object.last_seen += shift_s;
        for (double& stamp : object.sighting_stamps)
        {
            stamp += shift_s;
        }
        ExistenceBelief::State state = object.existence.state();
        state.updated += shift_s;
        state.last_detected += shift_s;
        state.last_absent += shift_s;
        state.first_absent += shift_s;
        object.existence = ExistenceBelief::restored(object.existence.prior(), state);
        if (object.look.stamp > 0.0)
        {
            object.look.stamp += shift_s;
        }
        for (ExpectedPlace& place : object.expected)
        {
            place.since += shift_s;
            place.last_empty += shift_s;
        }
    }
    for (ToldThing& thing : world.told)
    {
        for (ExpectedPlace& place : thing.places)
        {
            place.since += shift_s;
            place.last_empty += shift_s;
        }
    }
    for (ObjectEvent& event : world.events)
    {
        event.stamp += shift_s;
    }
    world.seen_origin_s += shift_s;
}

}  // namespace canopy
