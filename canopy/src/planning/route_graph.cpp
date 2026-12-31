/**
 * @file route_graph.cpp
 * @brief Places spread over the open floor, joined by sight and then through the narrow ways.
 */

#include "canopy/planning/route_graph.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <queue>
#include <utility>

#include "canopy/detail/disjoint_sets.hpp"

namespace canopy
{
namespace
{

constexpr std::array<CellIndex, 8> kAround{
    { { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 }, { 1, 1 }, { 1, -1 }, { -1, 1 }, { -1, -1 } }
};

/// The free floor, by how far each cell is from the nearest that is not free.
class Floor
{
public:
    Floor(const cv::Mat& cells, const GridGeometry& geometry)
      : geometry_(geometry)
    {
        cv::Mat free = cells == kFree;
        // What lies beyond the map is not known to be floor.
        cv::rectangle(free, cv::Rect(0, 0, free.cols, free.rows), cv::Scalar(0));
        cv::distanceTransform(free, clearance_, cv::DIST_L2, cv::DIST_MASK_PRECISE);
        clearance_ *= geometry.resolution;
    }

    [[nodiscard]] const GridGeometry& geometry() const { return geometry_; }
    [[nodiscard]] const cv::Mat&      clearance() const { return clearance_; }

    [[nodiscard]] float at(int index) const { return clearance_.ptr<float>()[index]; }

    /// The cells @p metres wide or more to either side, the widest first.
    [[nodiscard]] std::vector<int> widestFirst(double metres) const
    {
        std::vector<int> cells;
        for (int index = 0; index < static_cast<int>(clearance_.total()); ++index)
        {
            if (at(index) >= metres)
            {
                cells.push_back(index);
            }
        }
        std::ranges::stable_sort(cells, std::ranges::greater{}, [this](int index) {
            return at(index);
        });
        return cells;
    }

    /// The least clearance on the straight line between two cells, m.
    [[nodiscard]] float along(int from, int to) const
    {
        cv::LineIterator line(clearance_, pointOf(from), pointOf(to), 8);
        float            least = std::numeric_limits<float>::infinity();
        for (int n = 0; n < line.count; ++n, ++line)
        {
            least = std::min(least, clearance_.at<float>(line.pos()));
        }
        return least;
    }

    [[nodiscard]] cv::Point pointOf(int index) const
    {
        return { index % geometry_.width, index / geometry_.width };
    }

    /// Calls @p visit with each neighbour of cell @p index that is @p metres clear.
    template <typename Visit>
    void aroundOf(int index, double metres, const Visit& visit) const
    {
        const cv::Point here = pointOf(index);
        for (const CellIndex& step : kAround)
        {
            const CellIndex next{ here.x + step.x, here.y + step.y };
            if (geometry_.contains(next) && at(geometry_.index(next)) >= metres)
            {
                visit(geometry_.index(next));
            }
        }
    }

private:
    GridGeometry geometry_;
    cv::Mat      clearance_;  // CV_32F, m
};

/// Lanes while they are laid: places by cell.
struct Draft
{
    std::vector<int>       places;
    std::vector<RouteLane> lanes;

    void join(const Floor& floor, std::size_t from, std::size_t to)
    {
        lanes.push_back({ .from      = static_cast<int>(from),
                          .to        = static_cast<int>(to),
                          .clearance = floor.along(places[from], places[to]) });
    }
};

/// Adds the widest of the cells @p order that are not @p taken, at least @p spacing cells apart.
void spread(
    const Floor& floor, const std::vector<int>& order, int spacing, cv::Mat& taken, Draft& draft)
{
    for (const int index : order)
    {
        if (taken.ptr<std::uint8_t>()[index] == 0)
        {
            draft.places.push_back(index);
            cv::circle(taken, floor.pointOf(index), spacing, cv::Scalar(255), cv::FILLED);
        }
    }
}

/// The floor that is a walk of more than @p reach cells from every place, 0, and all else, 255.
cv::Mat withinReach(const Floor& floor, const std::vector<int>& places, double radius, int reach)
{
    cv::Mat          near(floor.clearance().size(), CV_8UC1, cv::Scalar(0));
    std::vector<int> edge = places;
    std::vector<int> next;
    auto* const      seen = near.ptr<std::uint8_t>();
    for (const int index : places)
    {
        seen[index] = 255;
    }
    for (int step = 0; step < reach && !edge.empty(); ++step)
    {
        next.clear();
        for (const int index : edge)
        {
            floor.aroundOf(index, radius, [&](int beside) {
                if (seen[beside] == 0)
                {
                    seen[beside] = 255;
                    next.push_back(beside);
                }
            });
        }
        std::swap(edge, next);
    }
    return near;
}

/// Lanes between the places within @p reach cells that see each other @p needed m clear.
void joinBySight(const Floor& floor, int reach, double needed, Draft& draft)
{
    for (std::size_t from = 0; from < draft.places.size(); ++from)
    {
        const cv::Point here = floor.pointOf(draft.places[from]);
        for (std::size_t to = from + 1; to < draft.places.size(); ++to)
        {
            const cv::Point apart = floor.pointOf(draft.places[to]) - here;
            if ((apart.x * apart.x) + (apart.y * apart.y) <= reach * reach &&
                floor.along(draft.places[from], draft.places[to]) >= needed)
            {
                draft.join(floor, from, to);
            }
        }
    }
}

/// Lanes along @p path, from the place at its first cell to the one at its last, each as long as it
/// sees and @p reach cells allow.
void layAlong(
    const Floor& floor, const std::vector<int>& path, std::size_t first, std::size_t last,
    int reach, double radius, Draft& draft)
{
    float narrowest = std::numeric_limits<float>::infinity();
    for (const int index : path)
    {
        narrowest = std::min(narrowest, floor.at(index));
    }
    // A cell less than the way's own room: the path follows the middle of the floor cell by cell,
    // and a straight lane may cut its corners by that.
    const double needed = std::max(radius, narrowest - floor.geometry().resolution);
    std::size_t  from   = first;
    std::size_t  at     = 0;
    while (at + 1 < path.size())
    {
        std::size_t     far  = at + 1;
        const cv::Point here = floor.pointOf(path[at]);
        for (std::size_t n = far + 1; n < path.size(); ++n)
        {
            const cv::Point apart = floor.pointOf(path[n]) - here;
            if ((apart.x * apart.x) + (apart.y * apart.y) <= reach * reach &&
                floor.along(path[at], path[n]) >= needed)
            {
                far = n;
            }
        }
        std::size_t to = last;
        if (far + 1 < path.size())
        {
            to = draft.places.size();
            draft.places.push_back(path[far]);
        }
        draft.join(floor, from, to);
        from = to;
        at   = far;
    }
}

/**
 * @brief Joins the parts that lanes by sight leave apart, each two through the widest way between.
 * @details The floor is flooded from every place at once, the widest cells first, so where the
 * floods of two parts first meet is the narrowest point of the widest way from one to the other.
 */
void joinThroughNarrows(const Floor& floor, double radius, int reach, Draft& draft)
{
    const std::size_t    cells = floor.clearance().total();
    std::vector<int>     owner(cells, -1);  // The place that each cell's flood came from,
    std::vector<int>     came(cells, -1);   // and through which cell.
    std::vector<bool>    done(cells, false);
    detail::DisjointSets parts(draft.places.size());
    std::priority_queue<std::pair<float, int>> widest;
    for (const RouteLane& lane : draft.lanes)
    {
        parts.join(static_cast<std::size_t>(lane.from), static_cast<std::size_t>(lane.to));
    }
    const auto slot = [](int index) { return static_cast<std::size_t>(index); };
    for (std::size_t place = 0; place < draft.places.size(); ++place)
    {
        const int index    = draft.places[place];
        owner[slot(index)] = static_cast<int>(place);
        widest.emplace(floor.at(index), index);
    }
    std::vector<std::pair<int, int>> meetings;
    while (!widest.empty())
    {
        const float width = widest.top().first;
        const int   index = widest.top().second;
        widest.pop();
        done[slot(index)] = true;
        floor.aroundOf(index, radius, [&](int beside) {
            if (owner[slot(beside)] < 0)
            {
                owner[slot(beside)] = owner[slot(index)];
                came[slot(beside)]  = index;
                widest.emplace(std::min(width, floor.at(beside)), beside);
            }
            else if (
                done[slot(beside)] &&
                parts.join(slot(owner[slot(beside)]), slot(owner[slot(index)])))
            {
                meetings.emplace_back(index, beside);
            }
        });
    }
    for (const auto& [here, there] : meetings)
    {
        std::vector<int> path;
        for (int index = here; index >= 0; index = came[slot(index)])
        {
            path.push_back(index);
        }
        std::ranges::reverse(path);
        for (int index = there; index >= 0; index = came[slot(index)])
        {
            path.push_back(index);
        }
        layAlong(floor, path, slot(owner[slot(here)]), slot(owner[slot(there)]), reach, radius, draft);
    }
}

/// The largest part of the network by its places, map frame.
RouteGraph largestPart(const Floor& floor, const Draft& draft)
{
    detail::DisjointSets parts(draft.places.size());
    for (const RouteLane& lane : draft.lanes)
    {
        parts.join(static_cast<std::size_t>(lane.from), static_cast<std::size_t>(lane.to));
    }
    std::vector<int> size(draft.places.size(), 0);
    for (std::size_t place = 0; place < size.size(); ++place)
    {
        ++size[parts.of(place)];
    }
    RouteGraph graph;
    const auto largest = static_cast<std::size_t>(std::ranges::max_element(size) - size.begin());
    std::vector<int> renumbered(draft.places.size(), -1);
    for (std::size_t place = 0; place < draft.places.size(); ++place)
    {
        if (parts.of(place) == largest)
        {
            const cv::Point cell = floor.pointOf(draft.places[place]);
            renumbered[place]    = static_cast<int>(graph.places.size());
            graph.places.emplace_back(
                floor.geometry().centreX(cell.x),
                floor.geometry().centreY(cell.y));
        }
    }
    for (const RouteLane& lane : draft.lanes)
    {
        const int from = renumbered[static_cast<std::size_t>(lane.from)];
        const int to   = renumbered[static_cast<std::size_t>(lane.to)];
        if (from >= 0 && to >= 0)
        {
            graph.lanes.push_back({ .from = from, .to = to, .clearance = lane.clearance });
        }
    }
    return graph;
}

}  // namespace

RouteGraph
layRoutes(const cv::Mat& cells, const GridGeometry& geometry, const RouteGraphParams& params)
{
    const Floor  floor(cells, geometry);
    const double open    = params.robot_radius + params.margin;
    const int    spacing = std::max(1, geometry.cellsFor(params.spacing));
    const int    reach   = std::max(spacing + 1, geometry.cellsFor(params.reach));
    Draft        draft;
    cv::Mat      taken(cells.size(), CV_8UC1, cv::Scalar(0));
    spread(floor, floor.widestFirst(open), spacing, taken, draft);
    // Narrow rooms and dead ends that no open place is near get places as well.
    taken = withinReach(floor, draft.places, params.robot_radius, reach);
    spread(floor, floor.widestFirst(params.robot_radius), spacing, taken, draft);
    if (draft.places.empty())
    {
        return {};
    }
    joinBySight(floor, reach, open, draft);
    joinThroughNarrows(floor, params.robot_radius, reach, draft);
    return largestPart(floor, draft);
}

}  // namespace canopy
