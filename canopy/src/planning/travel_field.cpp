/**
 * @file travel_field.cpp
 * @brief Clearance and walking distances over an occupancy grid.
 */

#include "canopy/planning/travel_field.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <opencv2/imgproc.hpp>
#include <queue>
#include <span>
#include <utility>

namespace canopy
{

namespace
{

constexpr float kUnreachable = std::numeric_limits<float>::infinity();

}  // namespace

void TravelField::compute(
    const cv::Mat& cells, const GridGeometry& geometry, double walk_clearance_m, double x, double y)
{
    geometry_ = geometry;
    // Clearance from what is known to be solid. Unknown space is not a wall: counted as one, no
    // pose near a frontier would ever be standable while SLAM is still growing the map.
    const cv::Mat not_occupied = cells != kOccupied;
    cv::distanceTransform(not_occupied, clearance_, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    clearance_ *= geometry.resolution;
    // Nav2 inflates every cell within the robot's radius to lethal, centre to centre; the margin in
    // walk_clearance_m keeps a doorway exactly twice that wide from being a path here and a wall
    // there.
    traversable_ = (clearance_ >= walk_clearance_m) & (cells == kFree);
    walksFrom(x, y, travel_);
}

void TravelField::walksFrom(
    double from_x, double from_y, std::vector<float>& distances, std::span<const int> until) const
{
    const GridGeometry& geometry = geometry_;
    distances.assign(geometry.cellCount(), kUnreachable);
    const CellIndex start = geometry.toCell(from_x, from_y);
    if (!geometry.contains(start))
    {
        return;
    }

    using Entry = std::pair<float, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
    const auto passable = [this](int x, int y) { return traversable_.at<std::uint8_t>(y, x) != 0; };

    const auto straight = static_cast<float>(geometry.resolution);
    const auto diagonal = static_cast<float>(geometry.resolution * std::numbers::sqrt2);

    // Standing a little too close to furniture still has to count as somewhere: seed from the
    // passable cells a metre's walk away, over any cell not an obstacle, never through a wall.
    const int          reach = geometry.cellsFor(1.0);
    const int          side  = (2 * reach) + 1;
    std::vector<float> walked(static_cast<std::size_t>(side) * side, kUnreachable);
    const auto         local = [&](int x, int y) {
        return (static_cast<std::size_t>(y - start.y + reach) * static_cast<std::size_t>(side)) +
               static_cast<std::size_t>(x - start.x + reach);
    };
    const auto open = [this](int x, int y) { return clearance_.at<float>(y, x) > 0.0F; };
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> near;
    walked[local(start.x, start.y)] = 0.0F;
    near.emplace(0.0F, geometry.index(start));
    while (!near.empty())
    {
        const auto [cost, index] = near.top();
        near.pop();
        const int x = index % geometry.width;
        const int y = index / geometry.width;
        if (cost > walked[local(x, y)])
        {
            continue;
        }
        if (passable(x, y) && cost < distances[static_cast<std::size_t>(index)])
        {
            distances[static_cast<std::size_t>(index)] = cost;
            queue.emplace(cost, index);
        }
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int nx = x + dx;
                const int ny = y + dy;
                if ((dx == 0 && dy == 0) || std::abs(nx - start.x) > reach ||
                    std::abs(ny - start.y) > reach || !geometry.contains(nx, ny) || !open(nx, ny) ||
                    (dx != 0 && dy != 0 && (!open(nx, y) || !open(x, ny))))
                {
                    continue;
                }
                const float next = cost + ((dx != 0 && dy != 0) ? diagonal : straight);
                if (next <= 1.0F && next < walked[local(nx, ny)])
                {
                    walked[local(nx, ny)] = next;
                    near.emplace(next, geometry.index(nx, ny));
                }
            }
        }
    }
    std::ptrdiff_t left = std::ssize(until);
    while (!queue.empty())
    {
        const auto [cost, index] = queue.top();
        queue.pop();
        if (cost > distances[static_cast<std::size_t>(index)])
        {
            continue;
        }
        // The nearest cell left has its distance for good.
        left -= std::ranges::count(until, index);
        if (left == 0 && !until.empty())
        {
            return;
        }
        const int x = index % geometry.width;
        const int y = index / geometry.width;
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                if ((dx == 0 && dy == 0) || !geometry.contains(x + dx, y + dy) ||
                    !passable(x + dx, y + dy))
                {
                    continue;
                }
                // No corner cutting between two blocked cells.
                if (dx != 0 && dy != 0 && (!passable(x + dx, y) || !passable(x, y + dy)))
                {
                    continue;
                }
                const int   next = geometry.index(x + dx, y + dy);
                const float step = (dx != 0 && dy != 0) ? diagonal : straight;
                if (cost + step < distances[static_cast<std::size_t>(next)])
                {
                    distances[static_cast<std::size_t>(next)] = cost + step;
                    queue.emplace(cost + step, next);
                }
            }
        }
    }
}

bool TravelField::standable(double x, double y, double min_clearance_m) const
{
    const CellIndex at = geometry_.toCell(x, y);
    return !clearance_.empty() && geometry_.contains(at) &&
           clearance_.at<float>(at.y, at.x) >= min_clearance_m &&
           std::isfinite(travel_[static_cast<std::size_t>(geometry_.index(at))]);
}

std::vector<CellIndex> TravelField::standsOnLattice(int step_cells, double min_clearance_m) const
{
    const auto open = [&](const cv::Point& at) {
        return traversable_.at<std::uint8_t>(at) != 0 &&
               clearance_.at<float>(at) >= min_clearance_m;
    };
    const auto most_open = [&](const cv::Rect& block) {
        std::optional<cv::Point> best;
        for (int y = block.y; y < block.br().y; ++y)
        {
            for (int x = block.x; x < block.br().x; ++x)
            {
                const cv::Point at(x, y);
                if (open(at) && (!best || clearance_.at<float>(at) > clearance_.at<float>(*best)))
                {
                    best = at;
                }
            }
        }
        return best;
    };
    std::vector<CellIndex> spots;
    const cv::Rect         map({ 0, 0 }, clearance_.size());
    for (int top = 0; top < map.height; top += step_cells)
    {
        for (int left = 0; left < map.width; left += step_cells)
        {
            const cv::Point middle(left + (step_cells / 2), top + (step_cells / 2));
            const auto      spot = map.contains(middle) && open(middle) ?
                                       std::optional(middle) :
                                       most_open(cv::Rect(left, top, step_cells, step_cells) & map);
            if (spot)
            {
                spots.push_back({ spot->x, spot->y });
            }
        }
    }
    return spots;
}

int TravelField::nearestStandable(
    const CellIndex& centre, int search_cells, int stand_back_cells, double min_clearance_m) const
{
    const GridGeometry& geometry   = geometry_;
    int                 goal       = -1;
    double              goal_error = 0.0;
    for (int dy = -search_cells; dy <= search_cells; ++dy)
    {
        for (int dx = -search_cells; dx <= search_cells; ++dx)
        {
            const int x = centre.x + dx;
            const int y = centre.y + dy;
            if (!geometry.contains(x, y) || clearance_.at<float>(y, x) < min_clearance_m ||
                (dx * dx) + (dy * dy) < stand_back_cells * stand_back_cells)
            {
                continue;
            }
            const int index = geometry.index(x, y);
            if (!reachable(index))
            {
                continue;
            }
            const double error = std::hypot(dx, dy);
            if (goal < 0 || error < goal_error)
            {
                goal       = index;
                goal_error = error;
            }
        }
    }
    return goal;
}

std::optional<OpenSpot> TravelField::mostOpenSpot(const cv::Mat& labels, int label) const
{
    std::optional<OpenSpot> best;
    if (clearance_.empty() || labels.rows != geometry_.height || labels.cols != geometry_.width)
    {
        return best;
    }
    for (int y = 0; y < geometry_.height; ++y)
    {
        const auto* row   = labels.ptr<int>(y);
        const auto* clear = clearance_.ptr<float>(y);
        for (int x = 0; x < geometry_.width; ++x)
        {
            if (row[x] == label && (!best || clear[x] > best->clearance_m) &&
                reachable(geometry_.index(x, y)))
            {
                best = OpenSpot{ .cell = { x, y }, .clearance_m = clear[x] };
            }
        }
    }
    return best;
}

std::optional<CellIndex> TravelField::spotBefore(
    const cv::Mat& labels, int label, double min_clearance_m, double within_m) const
{
    if (clearance_.empty() || labels.rows != geometry_.height || labels.cols != geometry_.width)
    {
        return std::nullopt;
    }
    // Outwards from the room, a cell at a time, over floor that belongs to any room.
    std::vector<int>       steps(static_cast<std::size_t>(labels.total()), -1);
    std::vector<CellIndex> edge;
    for (int y = 0; y < geometry_.height; ++y)
    {
        const auto* row = labels.ptr<int>(y);
        for (int x = 0; x < geometry_.width; ++x)
        {
            if (row[x] == label)
            {
                steps[static_cast<std::size_t>(geometry_.index(x, y))] = 0;
                edge.push_back({ x, y });
            }
        }
    }
    const int most = static_cast<int>(within_m / geometry_.resolution);
    for (std::size_t next = 0; next < edge.size(); ++next)
    {
        const CellIndex at   = edge[next];
        const int       here = geometry_.index(at);
        const int       step = steps[static_cast<std::size_t>(here)];
        if (step > most)
        {
            break;
        }
        if (clearance_.at<float>(at.y, at.x) >= min_clearance_m && reachable(here))
        {
            return at;
        }
        for (const auto& [dx, dy] : { std::pair{ 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } })
        {
            const CellIndex beside{ at.x + dx, at.y + dy };
            if (!geometry_.contains(beside) || labels.at<int>(beside.y, beside.x) <= 0)
            {
                continue;
            }
            int& taken = steps[static_cast<std::size_t>(geometry_.index(beside))];
            if (taken < 0)
            {
                taken = step + 1;
                edge.push_back(beside);
            }
        }
    }
    return std::nullopt;
}

}  // namespace canopy
