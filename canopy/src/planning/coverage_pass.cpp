/**
 * @file coverage_pass.cpp
 * @brief The camera pass: the next viewpoint, and the end of the pass once none is worth the walk.
 */

#include <format>
#include <optional>
#include <string>
#include <utility>

#include "canopy/planning/detail/coverage_round.hpp"
#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy
{

Plan ViewpointPlanner::nextCoverage(
    CoverageMap& coverage, const cv::Mat& room_labels, const Pose2D& robot, const cv::Mat& walkable)
{
    std::optional<Plan> plan = planCoverage(coverage, room_labels, robot, walkable);
    if (!plan)
    {
        plan = planCoverage(coverage, room_labels, robot, walkable);
    }
    return plan.value_or(Plan{});
}

std::optional<Plan> ViewpointPlanner::planCoverage(
    CoverageMap& coverage, const cv::Mat& room_labels, const Pose2D& robot, const cv::Mat& walkable)
{
    Plan           plan;
    const cv::Mat& cells = coverage.cells();
    if (cells.empty())
    {
        plan.reason = "no map yet";
        return plan;
    }
    if (coverage_done_)
    {
        plan.status = PlanStatus::kDone;
        plan.reason = *coverage_done_;
        return plan;
    }
    if (stuck(robot, plan))
    {
        return plan;
    }
    const cv::Mat& floor = walkable.size() == cells.size() ? walkable : cells;
    field_.compute(floor, coverage.geometry(), params_.walkClearance(), robot.x, robot.y);

    detail::CoverageRound round(*this, coverage, room_labels, robot);
    if (!round.anyPending())
    {
        plan.status    = PlanStatus::kDone;
        plan.reason    = "every observable target has been seen";
        coverage_done_ = plan.reason;
        return plan;
    }
    if (cameras_.empty())
    {
        plan.reason = "no camera yet";
        return plan;
    }
    round.prepare();
    detail::CoverageRound::Choice choice = round.choose();
    if (choice.utility < params_.min_viewpoint_rate && round.anyShort() && !focusing_ &&
        choice.gain >= params_.min_viewpoint_gain)
    {
        // Viewpoints no longer pay for themselves, but rooms are short of their share: from here
        // on only their targets count, until they have it or nothing more there can be seen.
        focusing_ = true;
        choice    = round.choose();
    }
    if (choice.gain < params_.min_viewpoint_gain ||
        (choice.utility < params_.min_viewpoint_rate && !round.anyShort()))
    {
        // A room given up on gets one more round once nothing else is left: its walks can fail
        // on a slow moment, such as Nav2 refusing a doorway.
        if (!last_round_ && round.anyGivenUp())
        {
            last_round_ = true;
            round.forgiveGivenUpRooms();
            return std::nullopt;
        }
        plan.status = PlanStatus::kDone;
        plan.reason = "no viewpoint adds enough; " + std::to_string(round.writeOffUnseeable()) +
                      " targets written off as unobservable";
        coverage_done_ = plan.reason;
        return plan;
    }

    plan = std::move(choice.plan);
    // Greedy by gain per second zigzags across a room: of the few viewpoints that together see
    // the most, go to the first on the shortest walk through them.
    if (auto first = round.tourStart(std::move(choice.options)))
    {
        plan.viewpoint = std::move(*first);
    }
    coverage.setPlanned(round.predictedAny());
    plan.viewpoint.coverage  = true;
    plan.viewpoint.seen_by_s = coverage.newestSeen();
    issue(plan.viewpoint);
    return plan;
}

Plan ViewpointPlanner::nextCoverageInRoom(
    CoverageMap& coverage, const cv::Mat& room_labels, const Pose2D& robot, int room,
    const cv::Mat& walkable)
{
    Plan           plan;
    const cv::Mat& cells = coverage.cells();
    if (cells.empty())
    {
        plan.reason = "no map yet";
        return plan;
    }
    if (stuck(robot, plan))
    {
        return plan;
    }
    if (cameras_.empty())
    {
        plan.reason = "no camera yet";
        return plan;
    }
    const cv::Mat& floor = walkable.size() == cells.size() ? walkable : cells;
    field_.compute(floor, coverage.geometry(), params_.walkClearance(), robot.x, robot.y);
    detail::CoverageRound round(*this, coverage, room_labels, robot, room);
    if (!round.anyPending())
    {
        plan.status = PlanStatus::kDone;
        plan.reason = std::format("room {} has nothing left to see", room);
        return plan;
    }
    round.prepare();
    detail::CoverageRound::Choice choice = round.choose();
    if (choice.gain < params_.min_viewpoint_gain)
    {
        plan.status = PlanStatus::kDone;
        plan.reason = std::format(
            "no viewpoint in room {} adds enough; {} targets written off as unobservable",
            room,
            round.writeOffUnseeable());
        return plan;
    }
    plan = std::move(choice.plan);
    if (auto first = round.tourStart(std::move(choice.options)))
    {
        plan.viewpoint = std::move(*first);
    }
    coverage.setPlanned(round.predictedAny());
    plan.viewpoint.coverage  = true;
    plan.viewpoint.seen_by_s = coverage.newestSeen();
    issue(plan.viewpoint);
    return plan;
}

}  // namespace canopy
