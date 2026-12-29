#ifndef CANOPY__ROOMS__ROOM_SEGMENTATION_HPP_
#define CANOPY__ROOMS__ROOM_SEGMENTATION_HPP_

/**
 * @file room_segmentation.hpp
 * @brief Splits an occupancy grid into rooms at its doorways.
 *
 * A room is a peak of the clearance map, the distance from each free cell to the nearest obstacle,
 * that stays separate from its neighbours over a clear range of heights: its middle stands well
 * above the doorway it drains through. Free cells are added highest clearance first; each new
 * peak starts a component, and where two components meet the younger one dies (the elder rule
 * of 0-dimensional persistence). A component becomes a room when its peak stands at least
 * min_persistence above the pinch where it died, and that pinch is a doorway: no wider than
 * max_doorway_width, or narrow against the room itself (max_pinch_ratio). The second test is
 * what keeps a table from splitting a room: the gap beside it is wide and nearly as open as the
 * room. Cells follow steepest ascent to their peak, so neighbouring rooms meet at the doorway.
 * Hydra detects rooms from the same clearance idea with a threshold sweep.
 *
 * A corridor that opens into a room at its own width has no pinch to find. So, last, the parts
 * of a region too narrow for a disc of corridor_width, and long and thin besides, are split off:
 * morphological opening, then a shape test. Run it on a grid of walls only (see the node), or
 * the passage between a table and a counter reads as a corridor too. Floor the split cuts off
 * from its region, such as the corridor's side of a door, becomes a region of its own, and one
 * smaller than min_room_area joins the neighbour it shares most border with.
 *
 * Outlines an operator drew, such as from the building's floor plan, come before all of that: each
 * is a room, fitted to the walls near its lines.
 *
 * @see Hydra, MIT SPARK: https://github.com/MIT-SPARK/Hydra
 */

#include <Eigen/Core>
#include <cstddef>
#include <opencv2/core.hpp>
#include <optional>
#include <span>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{

struct RoomSegmentationParams
{
    double min_persistence   = 0.15;   ///< Peak height above its doorway for a room, m.
    double min_peak          = 0.80;   ///< A room is at least 1.6 m across somewhere, m.
    double max_doorway_width = 1.5;    ///< Widest opening that always separates rooms, m.
    double max_pinch_ratio   = 0.7;    ///< Wider openings separate below this share of the peak.
    double min_room_area     = 2.0;    ///< Smaller regions merge into a neighbour, m^2.
    double min_doorway_width = 0.5;    ///< Narrower contacts between regions are map noise, m.
    double outline_tolerance = 0.075;  ///< Polygon simplification, m.
    double corridor_width    = 2.4;    ///< Narrower strips of a region can be corridors, m.
    double corridor_aspect   = 3.5;    ///< Least length over width for a strip to be one.
    double min_corridor_area = 4.0;    ///< m^2.
    double drawn_slack       = 0.45;   ///< A wall stands within this of where it was drawn, m.
    /// Divide the free space into rooms. Off, it is one room: a site hall, which columns and
    /// stacked material would cut into rooms nobody means.
    bool split = true;
};

/// The corners of a room, map frame, m.
using RoomOutline = std::vector<Eigen::Vector2d>;

/// Where one region touches another.
struct RegionContact
{
    int    to_label = 0;    ///< Label of the region on the other side.
    double x        = 0.0;  ///< Map-frame centre of the contact, m.
    double y        = 0.0;
    double width    = 0.0;  ///< Clear width at its widest point, m.
};

struct Region
{
    int    label      = 0;    ///< Value of its cells in Segmentation::labels.
    double area       = 0.0;  ///< m^2.
    double centroid_x = 0.0;  ///< Map frame, m.
    double centroid_y = 0.0;
    double length     = 0.0;  ///< Long side of its minimum-area rectangle, m.
    double width      = 0.0;  ///< Short side, m.

    std::vector<cv::Point2d>   outline;  ///< Map frame, counter-clockwise.
    std::vector<RegionContact> contacts;
    std::optional<std::size_t> drawn;  ///< Which of the drawn outlines it fills.
};

/// A straight line that parts the room it runs through, where no wall does.
struct RoomCut
{
    Eigen::Vector2d at     = Eigen::Vector2d::Zero();  ///< A point of it in the room, map frame, m.
    Eigen::Vector2d across = Eigen::Vector2d::UnitX();  ///< A unit vector square to it.

    friend bool operator==(const RoomCut&, const RoomCut&) = default;
};

struct Segmentation
{
    cv::Mat             labels;   ///< CV_32S; 0 outside every room, else the region's label.
    std::vector<Region> regions;  ///< regions[i].label == i + 1.
};

/**
 * @brief Sets furniture standing clear of the walls free, so that only walls divide rooms.
 *
 * A blob with no wall-height return is furniture (a coffee table and a TV cabinet make no
 * doorway); blobs reaching the grid's edge stay, as that unknown is the outside.
 *
 * @param cells CV_8U Cell values.
 * @param walls CV_8U, non-zero where the LiDAR hit wall height.
 * @return @p cells with those blobs free.
 */
[[nodiscard]] cv::Mat clearFreestanding(const cv::Mat& cells, const cv::Mat& walls);

/**
 * @brief Segments the free space of @p cells into rooms.
 *
 * @param cells    CV_8U Cell image, from classifyOccupancy().
 * @param geometry Placement of @p cells.
 * @param params   Thresholds.
 * @param cuts     Lines that part rooms no wall parts, each the room it lies in.
 * @param drawn    Outlines of rooms, which hold over everything else.
 * @return Regions labelled 1..n; unknown and occupied cells stay 0.
 */
Segmentation segmentRooms(
    const cv::Mat& cells, const GridGeometry& geometry, const RoomSegmentationParams& params,
    std::span<const RoomCut> cuts = {}, std::span<const RoomOutline> drawn = {});

/// The label at @p at, map frame, or the nearest one within @p reach_m of it: furniture and walls
/// stand outside every room. 0 for none.
[[nodiscard]] int labelNear(
    const cv::Mat& labels, const GridGeometry& geometry, const Eigen::Vector2d& at, double reach_m);

/**
 * @brief Pairs each current region with the previous region it continues.
 *
 * Greedy by overlap: a previous region continues at most one current region.
 *
 * @param previous       CV_32S labels of the earlier segmentation, same geometry as @p current.
 * @param previous_count Highest label in @p previous.
 * @param current        CV_32S labels of the new segmentation.
 * @param current_count  Highest label in @p current.
 * @param min_iou        Least intersection over union for two regions to be the same room.
 * @return For each current label l, element l - 1 is the previous label it continues, or 0.
 */
std::vector<int> matchRegions(
    const cv::Mat& previous, int previous_count, const cv::Mat& current, int current_count,
    double min_iou);

/**
 * @brief Re-grids a label image onto another geometry, nearest cell; unmapped cells become 0.
 */
cv::Mat resampleLabels(const cv::Mat& labels, const GridGeometry& from, const GridGeometry& to);

/**
 * @brief Gives each stretch of free floor outside every room to the room it borders most: floor
 *        that was unknown when the rooms were cut, such as behind a wardrobe, and is free in the
 *        floor plan. Floor bordering no room stays 0.
 *
 * @param labels CV_32S room labels, 0 outside every room.
 * @param cells  CV_8U Cell values on the same grid.
 */
[[nodiscard]] cv::Mat claimUnlabelledFloor(const cv::Mat& labels, const cv::Mat& cells);

}  // namespace canopy

#endif  // CANOPY__ROOMS__ROOM_SEGMENTATION_HPP_
