/**
 * @file pocket_looks.cpp
 * @brief Looks into the unknown pockets left inside the building once the camera pass is done.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <opencv2/imgproc.hpp>
#include <utility>
#include <vector>

#include "canopy/planning/detail/planner_support.hpp"
#include "canopy/planning/unknown_space.hpp"
#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy
{

using detail::arrivalYaw;

std::vector<ViewpointPlanner::PocketLook> ViewpointPlanner::planPocketLooks(
    const cv::Mat& cells, const cv::Mat& inside, const GridGeometry& geometry) const
{
    const Pockets pockets = findPockets(cells, inside, geometry, params_.pocket_min_area);

    // A camera pose's margin from what is mapped solid, and a frontier's from the unknown: a
    // pocket may hide what the robot walks into, while mapped furniture is where Nav2 expects it.
    cv::Mat known;
    cv::distanceTransform(cells != kUnknown, known, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    known *= geometry.resolution;
    const double   standable       = params_.standClearance();
    const double   clear_of_unseen = params_.robot_radius + params_.frontier_clearance;
    const int      reach           = geometry.cellsFor(params_.pocket_look_range);
    const auto     min_edge  = static_cast<std::size_t>(geometry.cellsFor(params_.pocket_min_edge));
    const int      step      = std::max(1, geometry.cellsFor(0.2));
    const cv::Mat& clearance = field_.clearance();
    struct Spot
    {
        cv::Point        cell;
        std::vector<int> sees;  // Indices into the edge, straight across free floor.
    };
    std::vector<Spot> spots;
    for (int y = 0; y < cells.rows; y += step)
    {
        for (int x = 0; x < cells.cols; x += step)
        {
            if (cells.at<std::uint8_t>(y, x) != kFree || clearance.at<float>(y, x) < standable ||
                known.at<float>(y, x) < clear_of_unseen || !field_.reachable(geometry.index(x, y)))
            {
                continue;
            }
            Spot spot{ { x, y }, edgeInView(cells, pockets, { x, y }, reach) };
            if (spot.sees.size() >= min_edge)
            {
                spots.push_back(std::move(spot));
            }
        }
    }

    // Each look takes the spot that sees the most edge no earlier look has; the nearer on a tie.
    std::vector<std::uint8_t> covered(pockets.edge.size(), 0);
    std::vector<PocketLook>   looks;
    const auto                travel = [&](const Spot& spot) {
        return field_.travelTo(geometry.index(spot.cell.x, spot.cell.y));
    };
    while (true)
    {
        const Spot* best       = nullptr;
        std::size_t best_count = 0;
        for (const Spot& spot : spots)
        {
            const auto fresh =
                static_cast<std::size_t>(std::ranges::count_if(spot.sees, [&](int i) {
                    return covered[static_cast<std::size_t>(i)] == 0;
                }));
            if (fresh > best_count ||
                (fresh == best_count && best != nullptr && travel(spot) < travel(*best)))
            {
                best       = &spot;
                best_count = fresh;
            }
        }
        if (best == nullptr || best_count < min_edge)
        {
            break;
        }
        PocketLook  look;
        cv::Point2d middle(0.0, 0.0);
        for (const int i : best->sees)
        {
            auto& seen = covered[static_cast<std::size_t>(i)];
            if (seen == 0)
            {
                seen                 = 1;
                const cv::Point cell = pockets.edge[static_cast<std::size_t>(i)];
                look.edge.emplace_back(geometry.centreX(cell.x), geometry.centreY(cell.y));
                middle += look.edge.back();
            }
        }
        middle *= 1.0 / static_cast<double>(look.edge.size());
        look.view.x        = geometry.centreX(best->cell.x);
        look.view.y        = geometry.centreY(best->cell.y);
        look.view.headings = { std::atan2(middle.y - look.view.y, middle.x - look.view.x) };
        looks.push_back(std::move(look));
    }
    return looks;
}

Plan ViewpointPlanner::nextPocketLook(
    const cv::Mat& cells, const cv::Mat& inside, const GridGeometry& geometry, const Pose2D& robot)
{
    Plan plan;
    if (cells.empty() || inside.size() != cells.size())
    {
        plan.reason = "no map yet";
        return plan;
    }
    if (stuck(robot, plan))
    {
        return plan;
    }
    field_.compute(cells, geometry, params_.walkClearance(), robot.x, robot.y);
    if (!pocket_looks_)
    {
        pocket_looks_ = planPocketLooks(cells, inside, geometry);
    }

    const auto unknown_edge = [&](const PocketLook& look) {
        return std::ranges::count_if(look.edge, [&](const cv::Point2d& at) {
            const CellIndex cell = geometry.toCell(at.x, at.y);
            return geometry.contains(cell) && cells.at<std::uint8_t>(cell.y, cell.x) == kUnknown;
        });
    };
    const auto min_edge = geometry.cellsFor(params_.pocket_min_edge);
    std::erase_if(*pocket_looks_, [&](const PocketLook& look) {
        return unknown_edge(look) < min_edge;
    });
    std::vector<std::size_t> reachable;
    std::vector<Viewpoint>   stops;
    for (std::size_t i = 0; i < pocket_looks_->size(); ++i)
    {
        const Viewpoint& view = (*pocket_looks_)[i].view;
        if (field_.standable(view.x, view.y, params_.standClearance()))
        {
            reachable.push_back(i);
            stops.push_back(view);
        }
    }
    if (stops.empty())
    {
        pocket_looks_->clear();
        plan.status = PlanStatus::kDone;
        plan.reason = "every pocket inside the building has had its look";
        return plan;
    }

    // The first stop of the shortest walk through them all, not the nearest alone, which can cross
    // the whole map and back.
    const auto next = pocket_looks_->begin() +
                      static_cast<std::ptrdiff_t>(reachable[shortestWalkStart(stops, geometry)]);
    const double travel =
        field_.travelTo(geometry.index(geometry.toCell(next->view.x, next->view.y)));
    plan.status          = PlanStatus::kViewpoint;
    plan.viewpoint       = next->view;
    plan.viewpoint.gain  = static_cast<double>(unknown_edge(*next));
    const double arrival = arrivalYaw(robot, plan.viewpoint.x, plan.viewpoint.y);
    plan.viewpoint.cost  = (travel / params_.travel_speed) +
                          turnTime(arrival, plan.viewpoint.headings) + params_.dwell_time +
                          params_.goal_overhead;
    pocket_looks_->erase(next);
    plan.reason = std::format("{} more planned", pocket_looks_->size());
    issue(plan.viewpoint);
    return plan;
}

}  // namespace canopy
