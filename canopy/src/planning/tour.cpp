/**
 * @file tour.cpp
 * @brief The order to visit viewpoints in: the few that together see the most, and the first stop
 *        of the shortest walk through them.
 */

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy
{

std::optional<Viewpoint> ViewpointPlanner::tourStart(
    std::vector<Viewpoint> options, const GridGeometry& geometry,
    std::span<const double> worth) const
{
    // Greedy cover: each pick adds the most of what the ones before it leave unseen.
    std::vector<std::uint8_t> covered(2 * geometry.cellCount(), 0);
    std::vector<Viewpoint>    picks;
    while (static_cast<int>(picks.size()) < params_.tour_size && !options.empty())
    {
        double      best_added = 0.0;
        std::size_t best       = 0;
        for (std::size_t i = 0; i < options.size(); ++i)
        {
            double added = 0.0;
            for (const int target : options[i].predicted)
            {
                if (covered[static_cast<std::size_t>(target)] == 0)
                {
                    added += worth[static_cast<std::size_t>(target)];
                }
            }
            if (added > best_added)
            {
                best_added = added;
                best       = i;
            }
        }
        if (best_added < params_.min_viewpoint_gain)
        {
            break;
        }
        for (const int target : options[best].predicted)
        {
            covered[static_cast<std::size_t>(target)] = 1;
        }
        picks.push_back(std::move(options[best]));
        options.erase(options.begin() + static_cast<std::ptrdiff_t>(best));
    }
    if (picks.size() < 2)
    {
        return std::nullopt;
    }

    return std::move(picks[shortestWalkStart(picks, geometry)]);
}

std::size_t ViewpointPlanner::shortestWalkStart(
    const std::vector<Viewpoint>& stops, const GridGeometry& geometry) const
{
    // Walking distances: from the robot, already known, and between the stops.
    const std::size_t count = stops.size();
    std::vector<int>  cells(count);
    std::ranges::transform(stops, cells.begin(), [&geometry](const Viewpoint& v) {
        return geometry.index(geometry.toCell(v.x, v.y));
    });
    std::vector<double> start(count);
    std::vector<double> between(count * count);
    std::vector<float>  walks;
    for (std::size_t i = 0; i < count; ++i)
    {
        start[i] = field_.travelTo(cells[i]);
        field_.walksFrom(stops[i].x, stops[i].y, walks, cells);
        for (std::size_t j = 0; j < count; ++j)
        {
            between[(i * count) + j] = walks[static_cast<std::size_t>(cells[j])];
        }
    }
    const auto walk = [&](const std::vector<std::size_t>& order) {
        double total = start[order.front()];
        for (std::size_t k = 1; k < order.size(); ++k)
        {
            total += between[(order[k - 1] * count) + order[k]];
        }
        return total;
    };
    // Nearest first, then untangle crossings (2-opt on the open walk).
    std::vector<std::size_t> order;
    std::vector<bool>        placed(count, false);
    for (std::size_t k = 0; k < count; ++k)
    {
        std::size_t next    = count;
        double      nearest = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < count; ++j)
        {
            const double d = order.empty() ? start[j] : between[(order.back() * count) + j];
            if (!placed[j] && (next == count || d < nearest))
            {
                next    = j;
                nearest = d;
            }
        }
        placed[next] = true;
        order.push_back(next);
    }
    for (bool improved = true; improved;)
    {
        improved = false;
        for (std::size_t i = 0; i + 1 < count; ++i)
        {
            for (std::size_t j = i + 1; j < count; ++j)
            {
                std::vector<std::size_t> swapped = order;
                std::reverse(
                    swapped.begin() + static_cast<std::ptrdiff_t>(i),
                    swapped.begin() + static_cast<std::ptrdiff_t>(j) + 1);
                if (walk(swapped) < walk(order) - 1e-6)
                {
                    order    = std::move(swapped);
                    improved = true;
                }
            }
        }
    }
    return order.front();
}

}  // namespace canopy
