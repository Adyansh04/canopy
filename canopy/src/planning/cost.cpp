/**
 * @file cost.cpp
 * @brief What a viewpoint costs, in predicted seconds.
 */

#include "canopy/planning/detail/view_scoring.hpp"

namespace canopy::detail
{

double viewpointCost(
    double travel_s, double turn_s, std::size_t headings, double blacklist_factor, bool leaves_room,
    const PlannerParams& params)
{
    double cost = travel_s + turn_s + (static_cast<double>(headings) * params.dwell_time) +
                  params.goal_overhead;
    cost *= blacklist_factor;
    if (leaves_room)
    {
        cost *= params.room_switch_factor;
    }
    return cost;
}

}  // namespace canopy::detail
