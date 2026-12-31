#ifndef CANOPY__PLANNING__TRAVEL_FIELD_HPP_
#define CANOPY__PLANNING__TRAVEL_FIELD_HPP_

/**
 * @file travel_field.hpp
 * @brief Where a robot can stand on an occupancy grid, and how far it walks to each cell.
 */

#include <cmath>
#include <cstddef>
#include <opencv2/core.hpp>
#include <optional>
#include <span>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{

/// A cell to stand on and how far it is from anything occupied.
struct OpenSpot
{
    CellIndex cell;
    double    clearance_m = 0.0;
};

/**
 * @class TravelField
 * @brief Clearance from obstacles, and the walking distance from one spot to every cell.
 *
 * Walks go over known free cells with the walking clearance, never through unknown space. A start
 * a little too close to furniture still counts: walks begin at the cells with the clearance
 * within a metre's walk of it, over any cell that is not an obstacle.
 */
class TravelField
{
public:
    /**
     * @brief Computes the clearance of @p cells and each cell's walking distance from (@p x, @p y).
     *
     * @param cells            Occupancy grid, CV_8U.
     * @param geometry         The grid of @p cells.
     * @param walk_clearance_m Clearance from occupied cells a cell needs to be walked over, m.
     * @param x                Where the walks start, map frame, m.
     * @param y                Where the walks start, map frame, m.
     */
    void compute(
        const cv::Mat& cells, const GridGeometry& geometry, double walk_clearance_m, double x,
        double y);

    /**
     * @brief The walking distance from (@p from_x, @p from_y) to every cell, over the cells
     *        compute() found walkable.
     *
     * @param from_x    Where the walks start, map frame, m.
     * @param from_y    Where the walks start, map frame, m.
     * @param distances Set to one distance per cell index, m; infinity where unreachable.
     * @param until     The cells whose distances are asked for: the walk ends once it has them all,
     *                  and any other cell's distance may then be missing or too long. All cells
     *                  when empty.
     */
    void walksFrom(
        double from_x, double from_y, std::vector<float>& distances,
        std::span<const int> until = {}) const;

    /// Distance to the nearest occupied cell, m, CV_32F; empty before compute().
    [[nodiscard]] const cv::Mat& clearance() const { return clearance_; }

    /// Walking distance from the start per cell index, m; infinity where unreachable.
    [[nodiscard]] const std::vector<float>& travel() const { return travel_; }

    /// Walking distance from the start to cell @p index, m; infinity where unreachable.
    [[nodiscard]] float travelTo(int index) const
    {
        return travel_[static_cast<std::size_t>(index)];
    }

    /// Whether cell @p index can be walked to from the start.
    [[nodiscard]] bool reachable(int index) const { return std::isfinite(travelTo(index)); }

    /**
     * @brief Whether a robot may stand at (@p x, @p y): on the grid, @p min_clearance_m clear of
     *        occupied cells and reachable from the start. False before compute().
     */
    [[nodiscard]] bool standable(double x, double y, double min_clearance_m) const;

    /**
     * @brief Where to stand all over the map: one spot for each block of a lattice.
     * @details A block's spot is its middle or, where that is too close to something, its most open
     * cell, so that an aisle the lattice's middles miss has spots as well.
     *
     * @param step_cells      Side of a block, at least 1.
     * @param min_clearance_m Clearance from occupied cells each spot has, no less than what
     *                        compute() took for walking, m.
     * @return The free cells, in rows; reachable from the start or not.
     */
    [[nodiscard]] std::vector<CellIndex>
    standsOnLattice(int step_cells, double min_clearance_m) const;

    /**
     * @brief The reachable cell nearest @p centre with @p min_clearance_m: within @p search_cells
     * of it along each axis, and at least @p stand_back_cells from it.
     * @return Its cell index, or -1 when there is none.
     */
    [[nodiscard]] int nearestStandable(
        const CellIndex& centre, int search_cells, int stand_back_cells,
        double min_clearance_m) const;

    /**
     * @brief The reachable cell of one room farthest from anything occupied.
     * @param labels Room labels, CV_32S, on the field's grid.
     * @param label  The room's label.
     * @return The cell and its clearance; none when no cell of the room is reachable.
     */
    [[nodiscard]] std::optional<OpenSpot> mostOpenSpot(const cv::Mat& labels, int label) const;

    /**
     * @brief Where to look into a room from that nobody can stand in: the reachable cell with
     *        @p min_clearance_m nearest to it over the floor of the rooms, so on its open side.
     * @param labels   Room labels, CV_32S, on the field's grid.
     * @param label    The room's label.
     * @param within_m Farthest from the room, m.
     * @return The cell; none when no such cell is that near.
     */
    [[nodiscard]] std::optional<CellIndex>
    spotBefore(const cv::Mat& labels, int label, double min_clearance_m, double within_m) const;

private:
    GridGeometry       geometry_;
    cv::Mat            clearance_;    // CV_32F, m
    cv::Mat            traversable_;  // CV_8U
    std::vector<float> travel_;
};

}  // namespace canopy

#endif  // CANOPY__PLANNING__TRAVEL_FIELD_HPP_
