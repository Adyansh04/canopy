/**
 * @file frontier_pass.cpp
 * @brief The frontier pass: the edges of the known map, which of them lead on, and the next one.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <vector>

#include "canopy/planning/detail/planner_support.hpp"
#include "canopy/planning/unknown_space.hpp"
#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy
{

using detail::arrivalYaw;
using detail::kExhaustedFrontierRadius;
using detail::kIssuedKept;
using detail::kTwoPi;
using detail::wrapAngle;

Plan ViewpointPlanner::nextFrontier(
    const cv::Mat& cells, const GridGeometry& geometry, const Pose2D& robot)
{
    Plan plan;
    if (cells.empty())
    {
        plan.reason = "no map yet";
        return plan;
    }
    if (stuck(robot, plan))
    {
        return plan;
    }
    // Once the rooms are found the frontiers left are corners behind furniture: after visits that
    // added next to nothing, only a way on into space the robot has not been near is worth a walk.
    const double known_area = static_cast<double>(cv::countNonZero(cells != kUnknown)) *
                              geometry.resolution * geometry.resolution;
    const auto stall = static_cast<std::size_t>(std::max(1, params_.frontier_stall_visits));
    const bool stalled =
        frontier_known_.size() >= stall &&
        known_area - frontier_known_[frontier_known_.size() - stall] < params_.min_frontier_growth;
    const auto stood_near = [this](const std::vector<cv::Point2d>& stood, double x, double y) {
        return std::ranges::any_of(stood, [&](const cv::Point2d& p) {
            return std::hypot(p.x - x, p.y - y) < params_.way_on_distance;
        });
    };
    const auto exhausted = [this](double x, double y) {
        return std::ranges::any_of(exhausted_frontiers_, [&](const Blacklisted& entry) {
            return entry.failures >= 2 &&
                   std::hypot(entry.x - x, entry.y - y) < kExhaustedFrontierRadius;
        });
    };

    const cv::Mat known = closeBeamGaps(cells, geometry, params_.frontier_gap_close);
    field_.compute(known, geometry, params_.walkClearance(), robot.x, robot.y);
    cv::Mat frontier = frontierCells(known);
    // Unknown the robot has already had in plain view from nearby is shadow the LiDAR cannot
    // reach, such as the floor behind an armchair whose wall it never saw, not a way on.
    dropSeenFrontier(frontier, known, geometry, trail_, params_.frontier_seen_radius);
    const std::vector<Frontier> frontiers = findFrontiers(frontier, known);

    const double cell_area         = geometry.resolution * geometry.resolution;
    const double min_unknown_cells = params_.min_frontier_unknown / cell_area;
    const double way_on_cells      = params_.way_on_unknown / cell_area;
    const int    min_cells         = geometry.cellsFor(params_.min_frontier_size);
    const int    search            = geometry.cellsFor(1.5);
    const int    stand_back        = geometry.cellsFor(params_.frontier_stand_back);
    // Wider than a camera pose needs: a frontier's small shadows lead into furniture pockets,
    // which let the robot in and Nav2 cannot bring it out of.
    const double standable     = params_.robot_radius + params_.frontier_clearance;
    bool         awaiting_map  = false;
    double       best          = 0.0;
    double       best_target_x = 0.0;
    double       best_target_y = 0.0;
    double       best_walk     = 0.0;  // Travel time and blacklist factor of the best, s and 1.
    double       best_factor   = 1.0;
    for (const Frontier& candidate : frontiers)
    {
        if (candidate.size < min_cells || candidate.opens_onto < min_unknown_cells)
        {
            continue;
        }
        const double target_x = geometry.centreX(candidate.anchor.x);
        const double target_y = geometry.centreY(candidate.anchor.y);
        if (stalled &&
            (candidate.opens_onto < way_on_cells || stood_near(trail_, target_x, target_y)))
        {
            continue;
        }
        if (stalled && stood_near(pending_trail_, target_x, target_y))
        {
            awaiting_map = true;
            continue;
        }
        if (exhausted(target_x, target_y))
        {
            continue;
        }
        // A step back from the frontier's middle, so the robot has a direction to face.
        const int goal = field_.nearestStandable(
            geometry.toCell(target_x, target_y),
            search,
            stand_back,
            standable);
        if (goal < 0)
        {
            continue;
        }
        const double goal_x = geometry.centreX(goal % geometry.width);
        const double goal_y = geometry.centreY(goal / geometry.width);
        const double factor = blacklistFactor(goal_x, goal_y);
        if (!std::isfinite(factor))
        {
            continue;
        }
        std::vector<double> headings{ std::atan2(target_y - goal_y, target_x - goal_x) };
        const double        travel_time = field_.travelTo(goal) / params_.travel_speed;
        const double        arrival     = arrivalYaw(robot, goal_x, goal_y);
        const double        cost =
            (travel_time + turnTime(arrival, headings) + params_.goal_overhead) * factor;
        const double gain    = candidate.size * geometry.resolution;
        const double utility = gain / cost;
        if (utility > best)
        {
            best                    = utility;
            plan.status             = PlanStatus::kViewpoint;
            plan.viewpoint.x        = goal_x;
            plan.viewpoint.y        = goal_y;
            plan.viewpoint.headings = headings;
            plan.viewpoint.gain     = gain;
            plan.viewpoint.cost     = cost;
            plan.viewpoint.kind     = ViewpointKind::kFrontier;
            best_target_x           = target_x;
            best_target_y           = target_y;
            best_walk               = travel_time;
            best_factor             = factor;
        }
    }

    if (plan.status != PlanStatus::kViewpoint && awaiting_map)
    {
        plan.status = PlanStatus::kUnavailable;
        plan.reason = "the map has not caught up with the last viewpoint yet";
        return plan;
    }
    if (plan.status != PlanStatus::kViewpoint)
    {
        plan.status = PlanStatus::kDone;
        plan.reason = stalled ? std::format(
                                    "the last {} frontiers added under {:.0f} m2 of map, and none "
                                    "left leads on",
                                    stall,
                                    params_.min_frontier_growth) :
                                "no reachable frontier left";
        return plan;
    }
    // Back where the robot stood since the map last changed: SLAM that takes in a scan only once
    // the robot has moved or turned far enough has nothing new from there, so it looks all round.
    const bool look_around = std::ranges::any_of(pending_trail_, [&](const cv::Point2d& p) {
        return std::hypot(p.x - plan.viewpoint.x, p.y - plan.viewpoint.y) <
               kExhaustedFrontierRadius;
    });
    if (look_around)
    {
        const int    count = std::max(2, params_.max_headings);
        const double first = plan.viewpoint.headings.front();
        plan.viewpoint.headings.clear();
        for (int k = 0; k < count; ++k)
        {
            plan.viewpoint.headings.push_back(wrapAngle(first + (kTwoPi * k / count)));
        }
        const double arrival = arrivalYaw(robot, plan.viewpoint.x, plan.viewpoint.y);
        plan.viewpoint.cost =
            (best_walk + turnTime(arrival, plan.viewpoint.headings) + params_.goal_overhead) *
            best_factor;
    }
    issue(plan.viewpoint);
    frontier_known_.push_back(known_area);
    // Kept so a frontier that survives two visits is dropped, and an unreachable goal avoided.
    issued_frontiers_.push_back({ plan.viewpoint.id, best_target_x, best_target_y, look_around });
    if (issued_frontiers_.size() > kIssuedKept)
    {
        issued_frontiers_.erase(issued_frontiers_.begin());
    }
    return plan;
}

}  // namespace canopy
