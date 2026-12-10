#ifndef CANOPY__PLANNING__UNKNOWN_SPACE_HPP_
#define CANOPY__PLANNING__UNKNOWN_SPACE_HPP_

/**
 * @file unknown_space.hpp
 * @brief Where the known map ends: frontiers to explore, and pockets of unknown inside the
 *        building to look into.
 */

#include <opencv2/core.hpp>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{

/// A run of free cells beside unknown ones.
struct Frontier
{
    int       size       = 0;  ///< Cells.
    int       opens_onto = 0;  ///< Cells of the largest unknown region it borders.
    CellIndex anchor;          ///< Its own cell nearest its centroid.
};

/// The unknown regions inside the building, and where they meet free floor.
struct Pockets
{
    cv::Mat                labels;  ///< CV_32S, the pocket at each cell; 0 outside every pocket.
    std::vector<cv::Point> edge;  ///< Cells of pockets big enough to look into, beside free floor.
};

/**
 * @brief @p cells with the gaps between LiDAR beams closed: unknown cells inside a closing of the
 *        free space become free, and walls stay where they are.
 *
 * @param cells    Occupancy grid, CV_8U.
 * @param geometry The grid of @p cells.
 * @param gap_m    Widest gap closed, m; at least one cell.
 */
[[nodiscard]] cv::Mat
closeBeamGaps(const cv::Mat& cells, const GridGeometry& geometry, double gap_m);

/// 255 on the free cells of @p known with an unknown 4-neighbour, else 0; the outermost ring is 0.
[[nodiscard]] cv::Mat frontierCells(const cv::Mat& known);

/**
 * @brief Clears the frontier cells whose unknown neighbour a point of @p trail had in plain view:
 *        within @p radius_m, across free cells all the way. What stays unknown from there is
 *        shadow the sensor cannot reach, not a way on.
 *
 * @param frontier CV_8U frontier cells, as frontierCells() gives them; cleared in place.
 * @param known    The occupancy grid the frontier was found on.
 * @param geometry The grid of both.
 * @param trail    Where the robot looked from, map frame, m.
 * @param radius_m Farthest a trail point sees, m.
 */
void dropSeenFrontier(
    cv::Mat& frontier, const cv::Mat& known, const GridGeometry& geometry,
    const std::vector<cv::Point2d>& trail, double radius_m);

/// The 8-connected runs of @p frontier cells, in label order, measured against the unknown of
/// @p known.
[[nodiscard]] std::vector<Frontier> findFrontiers(const cv::Mat& frontier, const cv::Mat& known);

/**
 * @brief The 4-connected unknown regions of @p cells inside @p inside, and their cells beside free
 *        floor.
 *
 * @param cells       Occupancy grid, CV_8U.
 * @param inside      CV_8U on the same grid, non-zero inside the building.
 * @param geometry    The grid of both.
 * @param min_area_m2 Pockets smaller than this give no edge, m2.
 */
[[nodiscard]] Pockets findPockets(
    const cv::Mat& cells, const cv::Mat& inside, const GridGeometry& geometry, double min_area_m2);

/**
 * @brief Indices into @p pockets' edge of the cells in plain view from @p from: at most
 *        @p reach_cells away, the line to each crossing free floor and ending in its pocket.
 */
[[nodiscard]] std::vector<int>
edgeInView(const cv::Mat& cells, const Pockets& pockets, const cv::Point& from, int reach_cells);

}  // namespace canopy

#endif  // CANOPY__PLANNING__UNKNOWN_SPACE_HPP_
