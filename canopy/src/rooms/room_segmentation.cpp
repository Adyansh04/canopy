/**
 * @file room_segmentation.cpp
 * @brief Rooms from a map of walls: the segmentation's entry points and the floor it leaves unlabelled.
 */

#include "canopy/rooms/room_segmentation.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <unordered_map>
#include <utility>

#include "canopy/rooms/detail/segmentation_steps.hpp"

namespace canopy
{

using detail::applyOutlines;
using detail::compactLabels;
using detail::findContacts;
using detail::mergeSmallRegions;
using detail::outlineOf;
using detail::persistenceLabels;
using detail::separatePieces;
using detail::splitCorridors;

namespace
{

/// Distance from each free cell to the nearest cell that is not free, m. Unknown counts as an
/// obstacle: a room is only as big as the part of it that has been seen.
cv::Mat clearanceOf(const cv::Mat& cells, double resolution)
{
    cv::Mat free_mask = (cells == kFree);
    cv::Mat distance;
    cv::distanceTransform(free_mask, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    distance *= resolution;
    return distance;
}

/// A line may be given by a point on furniture: the room this near it counts, m.
constexpr double kNearRoomM = 1.5;

/// Gives the far side of each cut a label of its own; returns the highest label then.
int applyCuts(cv::Mat& labels, int count, const GridGeometry& geometry, std::span<const RoomCut> cuts)
{
    for (const RoomCut& cut : cuts)
    {
        const int room = labelNear(labels, geometry, cut.at, kNearRoomM);
        if (room == 0)
        {
            continue;
        }
        ++count;
        for (int y = 0; y < labels.rows; ++y)
        {
            int* row = labels.ptr<int>(y);
            for (int x = 0; x < labels.cols; ++x)
            {
                const Eigen::Vector2d offset =
                    Eigen::Vector2d(geometry.centreX(x), geometry.centreY(y)) - cut.at;
                if (row[x] == room && offset.dot(cut.across) > 0.0)
                {
                    row[x] = count;
                }
            }
        }
    }
    return count;
}

}  // namespace

int labelNear(
    const cv::Mat& labels, const GridGeometry& geometry, const Eigen::Vector2d& at, double reach_m)
{
    const CellIndex middle = geometry.toCell(at.x(), at.y());
    const int       reach  = geometry.cellsFor(reach_m);
    int             label  = 0;
    int             least  = std::numeric_limits<int>::max();
    // Outwards, a square of cells at a time: none on a square is nearer than its half side.
    for (int half = 0; half <= reach && half * half < least; ++half)
    {
        for (int dy = -half; dy <= half; ++dy)
        {
            // The whole of its upper and lower sides, and between them its two ends.
            const int step = std::abs(dy) == half ? 1 : 2 * half;
            for (int dx = -half; dx <= half; dx += step)
            {
                const CellIndex cell{ middle.x + dx, middle.y + dy };
                const int       away = (dx * dx) + (dy * dy);
                if (away < least && geometry.contains(cell) && labels.at<int>(cell.y, cell.x) > 0)
                {
                    label = labels.at<int>(cell.y, cell.x);
                    least = away;
                }
            }
        }
    }
    return label;
}

cv::Mat clearFreestanding(const cv::Mat& cells, const cv::Mat& walls)
{
    cv::Mat   blobs = cells != kFree;
    cv::Mat   labels;
    const int count = cv::connectedComponents(blobs, labels, 8, CV_32S);
    // A blob stays if it holds a wall return or reaches the edge.
    std::vector<std::uint8_t> keep(static_cast<std::size_t>(count), 0);
    for (int y = 0; y < labels.rows; ++y)
    {
        const auto* row  = labels.ptr<int>(y);
        const auto* wall = walls.ptr<std::uint8_t>(y);
        const bool  edge = y == 0 || y + 1 == labels.rows;
        for (int x = 0; x < labels.cols; ++x)
        {
            if (row[x] > 0 && (wall[x] != 0 || edge || x == 0 || x + 1 == labels.cols))
            {
                keep[static_cast<std::size_t>(row[x])] = 1;
            }
        }
    }
    cv::Mat out = cells.clone();
    for (int y = 0; y < labels.rows; ++y)
    {
        const int* row  = labels.ptr<int>(y);
        auto*      cell = out.ptr<std::uint8_t>(y);
        for (int x = 0; x < labels.cols; ++x)
        {
            if (row[x] > 0 && keep[static_cast<std::size_t>(row[x])] == 0)
            {
                cell[x] = kFree;
            }
        }
    }
    return out;
}

Segmentation segmentRooms(
    const cv::Mat& cells, const GridGeometry& geometry, const RoomSegmentationParams& params,
    std::span<const RoomCut> cuts, std::span<const RoomOutline> drawn)
{
    Segmentation result;
    const double cell_area      = geometry.resolution * geometry.resolution;
    const int    min_room_cells = std::max(1, static_cast<int>(params.min_room_area / cell_area));

    const cv::Mat clearance = clearanceOf(cells, geometry.resolution);
    int           count     = 0;
    if (params.split)
    {
        count = persistenceLabels(cells, clearance, params, result.labels);
        mergeSmallRegions(result.labels, count, min_room_cells);
        count = splitCorridors(result.labels, count, clearance, geometry, params);
        count = applyCuts(result.labels, count, geometry, cuts);
    }
    else
    {
        result.labels = cv::Mat::zeros(cells.size(), CV_32S);
        result.labels.setTo(1, cells == kFree);
        count = 1;
    }
    const int first_drawn = count + 1;
    if (!drawn.empty())
    {
        count = applyOutlines(result.labels, count, cells, geometry, drawn, params.drawn_slack);
    }
    if (params.split)
    {
        // A corridor's floor at a door can stay with the room the corridor left, cut off from it.
        count = separatePieces(result.labels, count, min_room_cells);
    }
    if (!drawn.empty())
    {
        // What the outlines left over of a region is no room, unless it is large.
        const cv::Range theirs(first_drawn, first_drawn + static_cast<int>(drawn.size()));
        mergeSmallRegions(result.labels, count, min_room_cells, theirs);
    }
    const std::vector<int> relabel = compactLabels(result.labels, count);

    result.regions.resize(static_cast<std::size_t>(*std::ranges::max_element(relabel)));
    for (std::size_t slot = 0; slot < drawn.size(); ++slot)
    {
        if (const int label = relabel[static_cast<std::size_t>(first_drawn) + slot]; label > 0)
        {
            result.regions[static_cast<std::size_t>(label - 1)].drawn = slot;
        }
    }
    std::vector<double> sum_x(result.regions.size(), 0.0);
    std::vector<double> sum_y(result.regions.size(), 0.0);
    std::vector<int>    cell_count(result.regions.size(), 0);
    for (int y = 0; y < cells.rows; ++y)
    {
        const int* row = result.labels.ptr<int>(y);
        for (int x = 0; x < cells.cols; ++x)
        {
            if (row[x] == 0)
            {
                continue;
            }
            const auto slot = static_cast<std::size_t>(row[x] - 1);
            sum_x[slot] += geometry.centreX(x);
            sum_y[slot] += geometry.centreY(y);
            ++cell_count[slot];
        }
    }
    for (std::size_t slot = 0; slot < result.regions.size(); ++slot)
    {
        Region&    region   = result.regions[slot];
        const auto cells_in = static_cast<double>(std::max(cell_count[slot], 1));
        region.label        = static_cast<int>(slot) + 1;
        region.area         = cell_count[slot] * cell_area;
        region.centroid_x   = sum_x[slot] / cells_in;
        region.centroid_y   = sum_y[slot] / cells_in;
        region.outline = outlineOf(result.labels, region.label, geometry, params.outline_tolerance);

        std::vector<cv::Point2f> points(region.outline.begin(), region.outline.end());
        if (points.size() >= 3)
        {
            const cv::RotatedRect box = cv::minAreaRect(points);
            region.length             = std::max(box.size.width, box.size.height);
            region.width              = std::min(box.size.width, box.size.height);
        }
    }
    findContacts(result.labels, clearance, geometry, params.min_doorway_width, result.regions);
    return result;
}

cv::Mat claimUnlabelledFloor(const cv::Mat& labels, const cv::Mat& cells)
{
    cv::Mat claimed = labels.clone();
    if (labels.size() != cells.size())
    {
        return claimed;
    }
    cv::Mat   pockets;
    const int count = cv::connectedComponents((cells == kFree) & (labels == 0), pockets, 4, CV_32S);
    // Per pocket, how many floor cells of each room border it.
    std::vector<std::unordered_map<int, int>> borders(static_cast<std::size_t>(count));
    for (int y = 0; y < labels.rows; ++y)
    {
        for (int x = 0; x < labels.cols; ++x)
        {
            const int pocket = pockets.at<int>(y, x);
            if (pocket == 0)
            {
                continue;
            }
            for (const auto& [nx, ny] :
                 { std::pair{ x + 1, y }, { x - 1, y }, { x, y + 1 }, { x, y - 1 } })
            {
                if (nx >= 0 && ny >= 0 && nx < labels.cols && ny < labels.rows &&
                    labels.at<int>(ny, nx) > 0 && cells.at<std::uint8_t>(ny, nx) == kFree)
                {
                    ++borders[static_cast<std::size_t>(pocket)][labels.at<int>(ny, nx)];
                }
            }
        }
    }
    std::vector<int> owner(static_cast<std::size_t>(count), 0);
    for (std::size_t pocket = 1; pocket < borders.size(); ++pocket)
    {
        int most = 0;
        for (const auto& [room, cells_along] : borders[pocket])
        {
            if (cells_along > most || (cells_along == most && room < owner[pocket]))
            {
                most          = cells_along;
                owner[pocket] = room;
            }
        }
    }
    for (int y = 0; y < labels.rows; ++y)
    {
        for (int x = 0; x < labels.cols; ++x)
        {
            const int pocket = pockets.at<int>(y, x);
            if (pocket > 0 && owner[static_cast<std::size_t>(pocket)] > 0)
            {
                claimed.at<int>(y, x) = owner[static_cast<std::size_t>(pocket)];
            }
        }
    }
    return claimed;
}

}  // namespace canopy
