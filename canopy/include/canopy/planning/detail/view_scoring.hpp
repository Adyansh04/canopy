#ifndef CANOPY__PLANNING__DETAIL__VIEW_SCORING_HPP_
#define CANOPY__PLANNING__DETAIL__VIEW_SCORING_HPP_

/**
 * @file view_scoring.hpp
 * @brief What a viewpoint is worth: the gain of a heading, the cost of a visit, and the choice
 *        among candidates. Building blocks the exploration strategies share. Not part of the
 *        public API.
 */

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy::detail
{

/// What seeing a target of @p kind well is worth, before what its room adds.
[[nodiscard]] double targetWeight(TargetKind kind, const PlannerParams& params);

/// The marks that keep one target from counting twice: within a heading, and across the
/// headings a viewpoint has already taken.
struct GainMarks
{
    std::uint32_t* heading_mark  = nullptr;  ///< Per target, the heading pass that counted it.
    std::uint32_t* chosen_mark   = nullptr;  ///< Per target, the viewpoint that took it.
    std::uint32_t  heading_value = 0;        ///< This heading pass.
    std::uint32_t  chosen_value  = 0;        ///< This viewpoint.
    std::uint8_t* predicted_any = nullptr;  ///< Per target: some heading of some viewpoint sees it.
};

/**
 * @brief What facing @p heading adds: the value of the targets its cameras see well that no
 *        earlier heading of this viewpoint took.
 *
 * @tparam Views A range of cameras' rays from the position, each with `hits`, `offsets`,
 *         `half_rays`, `yaw_rays` and `rho_h`.
 * @tparam Value Called with a hit's kind and target for what seeing it is worth.
 * @param views       Each camera's rays from the position.
 * @param heading     The heading, in steps of @p per_heading rays.
 * @param per_heading Rays per heading step.
 * @param ray_count   Rays around the full turn.
 * @param well_seen   Quality at which a target counts as seen.
 * @param marks       The per-target marks; this heading's targets are marked.
 * @param commit      Take the targets: later headings of the viewpoint do not count them again.
 * @param seen        When committing, the targets taken are added here; may be null.
 * @param value       What each target is worth.
 * @return The added value.
 */
template <typename Views, typename Value>
double headingGain(
    const Views& views, int heading, int per_heading, int ray_count, float well_seen,
    GainMarks& marks, bool commit, std::vector<int>* seen, const Value& value)
{
    // Locals, so the stores into the marks cannot make the compiler reload them.
    const std::uint32_t  heading_value = marks.heading_value;
    const std::uint32_t  chosen_value  = marks.chosen_value;
    std::uint32_t* const heading_mark  = marks.heading_mark;
    std::uint32_t* const chosen_mark   = marks.chosen_mark;
    std::uint8_t* const  predicted_any = marks.predicted_any;
    double               gain          = 0.0;
    for (const auto& view : views)
    {
        for (int slot = 0; slot <= 2 * view.half_rays; ++slot)
        {
            const int   turned = (heading * per_heading) + view.yaw_rays + slot - view.half_rays;
            const int   ray    = ((turned % ray_count) + ray_count) % ray_count;
            const float horizontal = std::abs(view.rho_h[static_cast<std::size_t>(slot)]);
            for (int h = view.offsets[static_cast<std::size_t>(ray)];
                 h < view.offsets[static_cast<std::size_t>(ray) + 1];
                 ++h)
            {
                const auto& hit  = view.hits[static_cast<std::size_t>(h)];
                const float edge = CoverageMap::edgeWeight(horizontal, hit.rho_v);
                if (hit.base * edge < well_seen)
                {
                    continue;
                }
                const auto target     = static_cast<std::size_t>(hit.target);
                predicted_any[target] = 1;
                if (chosen_mark[target] == chosen_value || heading_mark[target] == heading_value)
                {
                    continue;
                }
                heading_mark[target] = heading_value;
                gain += value(hit.kind, hit.target);
                if (commit)
                {
                    chosen_mark[target] = chosen_value;
                    if (seen != nullptr)
                    {
                        seen->push_back(hit.target);
                    }
                }
            }
        }
    }
    return gain;
}

/**
 * @brief The predicted time a viewpoint takes, s: the walk, the turns, a dwell per heading and a
 *        goal's overhead, scaled up where navigation failed before and when it leaves a room
 *        that still has work.
 */
[[nodiscard]] double viewpointCost(
    double travel_s, double turn_s, std::size_t headings, double blacklist_factor, bool leaves_room,
    const PlannerParams& params);

/// One pass over the candidates: the best viewpoint, and every one worth a visit.
struct CoverageChoice
{
    Plan                   plan;
    double                 utility = 0.0;  ///< Gain per second of the best.
    double                 gain    = 0.0;  ///< The largest gain of any.
    std::vector<Viewpoint> options;
};

/**
 * @brief Chooses among evaluated viewpoints, in the order they were evaluated: the best gain
 *        per second, except that the room the robot stands in keeps it while the room is short
 *        of its share, or while a viewpoint there still pays `min_viewpoint_rate`.
 *
 * @param evaluated    The viewpoints, each with its gain and cost.
 * @param current_room The robot's room label, 0 if none.
 * @param room_short   Whether that room is short of its share.
 * @param params       The gain worth a visit and the pass's rate.
 */
[[nodiscard]] CoverageChoice selectViewpoint(
    std::vector<Viewpoint> evaluated, int current_room, bool room_short,
    const PlannerParams& params);

}  // namespace canopy::detail

#endif  // CANOPY__PLANNING__DETAIL__VIEW_SCORING_HPP_
