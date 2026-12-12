/**
 * @file viewpoint_planner.cpp
 * @brief The planner's bookkeeping: issued viewpoints, their reports, blacklists and the stuck
 *        rule. The passes are in frontier_pass.cpp, coverage_pass.cpp and pocket_looks.cpp.
 */

#include "canopy/planning/viewpoint_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include "canopy/planning/detail/planner_support.hpp"

namespace canopy
{

using detail::kExhaustedFrontierRadius;
using detail::kIssuedKept;
using detail::wrapAngle;

namespace
{

/// Counts a failure at (@p x, @p y) on the entry within @p radius of it, or starts one.
template <typename Entries>
void countFailure(Entries& entries, double x, double y, double radius)
{
    const auto entry = std::find_if(entries.begin(), entries.end(), [&](const auto& e) {
        return std::hypot(e.x - x, e.y - y) < radius;
    });
    if (entry == entries.end())
    {
        entries.push_back({ x, y, 1 });
    }
    else
    {
        ++entry->failures;
    }
}

}  // namespace

ViewpointPlanner::ViewpointPlanner(PlannerParams params, CameraModel camera)
  : ViewpointPlanner(params, std::vector<CameraModel>{ camera })
{}

ViewpointPlanner::ViewpointPlanner(PlannerParams params, std::vector<CameraModel> cameras)
  : params_(params)
  , cameras_(std::move(cameras))
{}

void ViewpointPlanner::issue(Viewpoint& viewpoint)
{
    viewpoint.id = next_id_++;
    issued_.push_back(viewpoint);
    if (issued_.size() > kIssuedKept)
    {
        issued_.erase(issued_.begin());
    }
}

double ViewpointPlanner::blacklistFactor(double x, double y) const
{
    double factor = 1.0;
    for (const Blacklisted& entry : blacklist_)
    {
        if (std::hypot(entry.x - x, entry.y - y) > params_.blacklist_radius)
        {
            continue;
        }
        if (entry.failures >= 2)
        {
            return std::numeric_limits<double>::infinity();
        }
        factor *= 3.0;
    }
    return factor;
}

double ViewpointPlanner::turnTime(double from_yaw, std::vector<double>& headings) const
{
    // Nearest next: with at most a few headings this is the optimal order or close to it.
    double total   = 0.0;
    double current = from_yaw;
    for (std::size_t i = 0; i < headings.size(); ++i)
    {
        auto nearest = std::min_element(
            headings.begin() + static_cast<std::ptrdiff_t>(i),
            headings.end(),
            [current](double a, double b) {
                return std::abs(wrapAngle(a - current)) < std::abs(wrapAngle(b - current));
            });
        std::iter_swap(headings.begin() + static_cast<std::ptrdiff_t>(i), nearest);
        total += std::abs(wrapAngle(headings[i] - current));
        current = headings[i];
    }
    return total / params_.turn_speed;
}

void ViewpointPlanner::recordPose(const Pose2D& robot)
{
    pending_trail_.emplace_back(robot.x, robot.y);
}

void ViewpointPlanner::mapUpdated()
{
    // SLAM folds scans into the map it publishes every few seconds; until then what the robot
    // saw from a pose is not in the map, and the frontiers there only look unexplored.
    trail_.insert(trail_.end(), pending_trail_.begin(), pending_trail_.end());
    pending_trail_.clear();
    for (const cv::Point2d& target : unjudged_frontiers_)
    {
        countFailure(exhausted_frontiers_, target.x, target.y, kExhaustedFrontierRadius);
    }
    unjudged_frontiers_.clear();
}

bool ViewpointPlanner::awaitingMap() const
{
    return !pending_trail_.empty() || !unjudged_frontiers_.empty();
}

bool ViewpointPlanner::stuck(const Pose2D& robot, Plan& plan)
{
    if (failures_in_a_row_ < params_.max_failures_in_a_row)
    {
        return false;
    }
    if (!stuck_at_)
    {
        // The failures say nothing about the rooms they were in: none of them count there.
        for (int left = failures_in_a_row_;
             left > 0 && !outcomes_.empty() && !outcomes_.back().reached;
             --left)
        {
            outcomes_.pop_back();
        }
        stuck_at_ = robot;
    }
    // Moved off, or asked often enough: a robot that cannot move still gets the viewpoints left
    // tried, each refusal blacklisting one, and the pass ends rather than the mission.
    if (std::hypot(robot.x - stuck_at_->x, robot.y - stuck_at_->y) >= params_.blacklist_radius ||
        stuck_answers_ >= params_.max_stuck_answers)
    {
        failures_in_a_row_ = 0;
        stuck_answers_     = 0;
        stuck_at_.reset();
        return false;
    }
    ++stuck_answers_;
    plan.status = PlanStatus::kStuck;
    plan.reason = "the last " + std::to_string(failures_in_a_row_) +
                  " viewpoints were not reached; the robot seems stuck";
    return true;
}

void ViewpointPlanner::report(CoverageMap& coverage, std::uint32_t id, bool reached)
{
    failures_in_a_row_ = reached ? 0 : failures_in_a_row_ + 1;
    if (reached)
    {
        stuck_at_.reset();
    }
    const auto frontier = std::find_if(
        issued_frontiers_.begin(),
        issued_frontiers_.end(),
        [id](const IssuedFrontier& entry) { return entry.id == id; });
    if (frontier != issued_frontiers_.end() && reached)
    {
        // Twice reached and still a frontier: glass, a mirror, or space the LiDAR cannot see. A
        // visit counts once the map has taken it in, or at once if the robot looked all round.
        if (frontier->looked_around)
        {
            countFailure(
                exhausted_frontiers_,
                frontier->target_x,
                frontier->target_y,
                kExhaustedFrontierRadius);
        }
        else
        {
            unjudged_frontiers_.emplace_back(frontier->target_x, frontier->target_y);
        }
    }
    if (frontier != issued_frontiers_.end())
    {
        // A walk navigation could not finish says nothing about what is left to find: it is not
        // one of the visits the stall rule counts.
        if (!reached && !frontier_known_.empty() && frontier->id == issued_frontiers_.back().id)
        {
            frontier_known_.pop_back();
        }
        issued_frontiers_.erase(frontier);
    }

    const auto issued = std::find_if(issued_.begin(), issued_.end(), [id](const Viewpoint& v) {
        return v.id == id;
    });
    if (issued == issued_.end())
    {
        return;
    }
    // A frontier or pocket-look walk Nav2 refused on a young map says nothing of a room's camera
    // viewpoints, which is what outcomes decide on.
    if (issued->coverage)
    {
        outcomes_.push_back({ issued->x, issued->y, reached });
        if (outcomes_.size() > 256)
        {
            outcomes_.erase(outcomes_.begin());
        }
    }
    if (reached)
    {
        recordPose({ issued->x, issued->y, 0.0 });
    }
    if (!reached)
    {
        countFailure(blacklist_, issued->x, issued->y, params_.blacklist_radius);
    }
    // Indices into another grid, once SLAM has redrawn it, would charge unrelated targets.
    else if (coverage.geometry() == issued->grid)
    {
        const int count = static_cast<int>(coverage.geometry().cellCount());
        for (const int target : issued->predicted)
        {
            if (target < count)
            {
                if (coverage.pending(target) &&
                    coverage.countAttempt(target) >= params_.max_attempts)
                {
                    coverage.markUnobservable(target);
                }
            }
            else if (
                coverage.surfacePending(target - count) &&
                coverage.countSurfaceAttempt(target - count) >= params_.max_attempts)
            {
                coverage.markSurfaceUnobservable(target - count);
            }
        }
    }
    issued_.erase(issued);
}

}  // namespace canopy
