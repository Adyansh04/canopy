#ifndef CANOPY__ROOMS__DETAIL__SEGMENTATION_STEPS_HPP_
#define CANOPY__ROOMS__DETAIL__SEGMENTATION_STEPS_HPP_

/**
 * @file segmentation_steps.hpp
 * @brief The steps of room segmentation, for its own sources. Not part of the public API.
 */

#include <array>
#include <opencv2/core.hpp>
#include <span>
#include <vector>

#include "canopy/rooms/room_segmentation.hpp"

namespace canopy::detail
{

/// A cell's four neighbours, as (dx, dy).
inline constexpr std::array<std::array<int, 2>, 4> kNeighbours4{
    { { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } }
};

/**
 * Labels each free cell with the persistent clearance peak it climbs to. Components and their
 * persistence come from union-find; ownership follows steepest ascent, so a cell by a wall
 * belongs to the room it is in even when that room merged with a neighbour at a higher level.
 * Returns the number of rooms.
 */
int persistenceLabels(
    const cv::Mat& cells, const cv::Mat& clearance, const RoomSegmentationParams& params,
    cv::Mat& labels);

/// Merges regions under @p min_cells into the neighbour they share most border with; those whose
/// label lies in @p kept stay whatever their size.
void mergeSmallRegions(cv::Mat& labels, int count, int min_cells, cv::Range kept = {});

/// Splits off the corridors: stretches of free space no disc of the corridor width fits in,
/// when they are long and thin. Over all free space at once, since a hallway can have been
/// claimed piecewise by the rooms along it. Returns the new label count.
int splitCorridors(
    cv::Mat& labels, int count, const cv::Mat& clearance, const GridGeometry& geometry,
    const RoomSegmentationParams& params);

/// Gives each piece of a region that is cut off from the rest of it a label of its own, or, under
/// @p min_cells, the label of the region it shares most border with (0 if none); the largest
/// piece keeps the region's label. Returns the new label count.
int separatePieces(cv::Mat& labels, int count, int min_cells);

/**
 * Gives the floor in each of @p drawn a label of its own, @p count + 1 and on, whatever regions the
 * walls made of it. A wall may stand up to @p slack_m from where it was drawn: the room ends at the
 * wall, not at the line, and where no wall is it ends at the line. A room with no floor on the map
 * gets no cell. Returns the new label count.
 */
int applyOutlines(
    cv::Mat& labels, int count, const cv::Mat& cells, const GridGeometry& geometry,
    std::span<const RoomOutline> drawn, double slack_m);

/// Renumbers labels 1..n in scan order, dropping empty ones. Element l is the new number of label
/// l, 0 for an empty one.
std::vector<int> compactLabels(cv::Mat& labels, int count);

/// The outline of region @p label: its largest contour, simplified to @p tolerance, m, and
/// counter-clockwise in the map frame.
std::vector<cv::Point2d>
outlineOf(const cv::Mat& labels, int label, const GridGeometry& geometry, double tolerance);

/// Contacts between regions: each connected run of cells where two labels touch.
void findContacts(
    const cv::Mat& labels, const cv::Mat& clearance, const GridGeometry& geometry, double min_width,
    std::vector<Region>& regions);

}  // namespace canopy::detail

#endif  // CANOPY__ROOMS__DETAIL__SEGMENTATION_STEPS_HPP_
