/**
 * @file candidates.cpp
 * @brief The choice among evaluated viewpoints.
 */

#include <algorithm>

#include "canopy/planning/detail/view_scoring.hpp"

namespace canopy::detail
{

CoverageChoice selectViewpoint(
    std::vector<Viewpoint> evaluated, int current_room, bool room_short, const PlannerParams& params)
{
    CoverageChoice choice;
    for (Viewpoint& here : evaluated)
    {
        const double utility = here.gain / here.cost;
        choice.gain          = std::max(choice.gain, here.gain);
        if (here.gain >= params.min_viewpoint_gain)
        {
            choice.options.push_back(here);
        }
        if (utility > choice.utility)
        {
            choice.utility        = utility;
            choice.plan.status    = PlanStatus::kViewpoint;
            choice.plan.viewpoint = std::move(here);
        }
    }
    // The room the robot stands in keeps it while short of its share, or while a viewpoint there
    // still pays the pass's rate: leaving either way means walking back for it later.
    const auto in_room = [current_room](const Viewpoint& option) {
        return option.room == current_room;
    };
    const auto rate = [](const Viewpoint& option) { return option.gain / option.cost; };
    const bool stay =
        current_room > 0 && std::ranges::any_of(choice.options, [&](const Viewpoint& option) {
            return in_room(option) && (room_short || rate(option) >= params.min_viewpoint_rate);
        });
    if (stay)
    {
        std::erase_if(choice.options, [&](const Viewpoint& option) { return !in_room(option); });
        choice.plan.viewpoint = *std::ranges::max_element(choice.options, {}, rate);
    }
    return choice;
}

}  // namespace canopy::detail
