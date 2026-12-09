/**
 * @file unknown_space.cpp
 * @brief Frontiers and pockets: where the known map ends.
 */

#include "canopy/planning/unknown_space.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <utility>
#include <vector>

namespace canopy
{

cv::Mat closeBeamGaps(const cv::Mat& cells, const GridGeometry& geometry, double gap_m)
{
    // A young SLAM map is known only along each beam a few metres out: close the gaps between
    // beams, never over a wall, or every gap is a frontier and none is a place to go.
    cv::Mat   known     = cells.clone();
    cv::Mat   free_mask = cells == kFree;
    const int gap       = std::max(1, geometry.cellsFor(gap_m));
    cv::morphologyEx(
        free_mask,
        free_mask,
        cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size((2 * gap) + 1, (2 * gap) + 1)));
    known.setTo(kFree, free_mask & (cells == kUnknown));
    return known;
}

cv::Mat frontierCells(const cv::Mat& known)
{
    cv::Mat frontier = cv::Mat::zeros(known.size(), CV_8UC1);
    for (int y = 1; y + 1 < known.rows; ++y)
    {
        for (int x = 1; x + 1 < known.cols; ++x)
        {
            if (known.at<std::uint8_t>(y, x) != kFree)
            {
                continue;
            }
            if (known.at<std::uint8_t>(y, x + 1) == kUnknown ||
                known.at<std::uint8_t>(y, x - 1) == kUnknown ||
                known.at<std::uint8_t>(y + 1, x) == kUnknown ||
                known.at<std::uint8_t>(y - 1, x) == kUnknown)
            {
                frontier.at<std::uint8_t>(y, x) = 255;
            }
        }
    }
    return frontier;
}

void dropSeenFrontier(
    cv::Mat& frontier, const cv::Mat& known, const GridGeometry& geometry,
    const std::vector<cv::Point2d>& trail, double radius_m)
{
    std::vector<cv::Point> stood;
    for (const cv::Point2d& point : trail)
    {
        const CellIndex cell = geometry.toCell(point.x, point.y);
        if (geometry.contains(cell) && known.at<std::uint8_t>(cell.y, cell.x) == kFree)
        {
            stood.emplace_back(cell.x, cell.y);
        }
    }
    const double reach = radius_m / geometry.resolution;
    // Free all the way to the unknown cell itself: the frontier cell being visible is not
    // enough, the unknown beside it may be round a door frame.
    const auto in_view = [&](const cv::Point& from, const cv::Point& to) {
        if (std::hypot(to.x - from.x, to.y - from.y) > reach)
        {
            return false;
        }
        cv::LineIterator line(known, from, to, 8);
        for (int i = 0; i + 1 < line.count; ++i, ++line)
        {
            if (**line != kFree)
            {
                return false;
            }
        }
        return true;
    };
    for (int y = 1; y + 1 < frontier.rows; ++y)
    {
        auto* row = frontier.ptr<std::uint8_t>(y);
        for (int x = 1; x + 1 < frontier.cols; ++x)
        {
            if (row[x] == 0)
            {
                continue;
            }
            for (const cv::Point& from : stood)
            {
                if (std::abs(x - from.x) > reach + 1 || std::abs(y - from.y) > reach + 1)
                {
                    continue;
                }
                const bool seen = std::ranges::any_of(
                    std::array{ cv::Point(x + 1, y),
                                cv::Point(x - 1, y),
                                cv::Point(x, y + 1),
                                cv::Point(x, y - 1) },
                    [&](const cv::Point& next) {
                        return known.at<std::uint8_t>(next) == kUnknown && in_view(from, next);
                    });
                if (seen)
                {
                    row[x] = 0;
                    break;
                }
            }
        }
    }
}

std::vector<Frontier> findFrontiers(const cv::Mat& frontier, const cv::Mat& known)
{
    cv::Mat   labels;
    cv::Mat   stats;
    cv::Mat   centroids;
    const int found =
        cv::connectedComponentsWithStats(frontier, labels, stats, centroids, 8, CV_32S);
    std::vector<Frontier> frontiers(static_cast<std::size_t>(found));
    for (int component = 1; component < found; ++component)
    {
        frontiers[static_cast<std::size_t>(component)].size =
            stats.at<int>(component, cv::CC_STAT_AREA);
    }
    // How much unknown each frontier opens onto: a pocket behind a sofa is a small region shut in
    // by furniture and walls, a doorway into an unexplored room joins the unknown beyond it.
    cv::Mat   unknown_labels;
    cv::Mat   unknown_stats;
    cv::Mat   unknown_centroids;
    const int unknown_regions = cv::connectedComponentsWithStats(
        known == kUnknown,
        unknown_labels,
        unknown_stats,
        unknown_centroids,
        4,
        CV_32S);
    for (int y = 1; y + 1 < labels.rows; ++y)
    {
        for (int x = 1; x + 1 < labels.cols; ++x)
        {
            const int component = labels.at<int>(y, x);
            if (component == 0)
            {
                continue;
            }
            for (const auto& [nx, ny] :
                 { std::pair{ x + 1, y }, { x - 1, y }, { x, y + 1 }, { x, y - 1 } })
            {
                const int region = unknown_labels.at<int>(ny, nx);
                if (region > 0 && region < unknown_regions)
                {
                    int& area = frontiers[static_cast<std::size_t>(component)].opens_onto;
                    area      = std::max(area, unknown_stats.at<int>(region, cv::CC_STAT_AREA));
                }
            }
        }
    }
    // Each frontier's own cell nearest its centroid: the centroid of a curved frontier can lie out
    // in the unknown, where nothing stands.
    std::vector<double> anchor_error(
        static_cast<std::size_t>(found),
        std::numeric_limits<double>::infinity());
    for (int y = 0; y < labels.rows; ++y)
    {
        for (int x = 0; x < labels.cols; ++x)
        {
            const int component = labels.at<int>(y, x);
            if (component == 0)
            {
                continue;
            }
            const double error = std::hypot(
                x - centroids.at<double>(component, 0),
                y - centroids.at<double>(component, 1));
            if (error < anchor_error[static_cast<std::size_t>(component)])
            {
                anchor_error[static_cast<std::size_t>(component)]     = error;
                frontiers[static_cast<std::size_t>(component)].anchor = { x, y };
            }
        }
    }
    frontiers.erase(frontiers.begin());  // The background.
    return frontiers;
}

Pockets findPockets(
    const cv::Mat& cells, const cv::Mat& inside, const GridGeometry& geometry, double min_area_m2)
{
    Pockets pockets;
    cv::Mat stats;
    cv::Mat centroids;
    cv::connectedComponentsWithStats(
        (cells == kUnknown) & (inside != 0),
        pockets.labels,
        stats,
        centroids,
        4,
        CV_32S);
    const double cell_area = geometry.resolution * geometry.resolution;
    for (int y = 0; y < cells.rows; ++y)
    {
        for (int x = 0; x < cells.cols; ++x)
        {
            const int pocket = pockets.labels.at<int>(y, x);
            if (pocket == 0 || stats.at<int>(pocket, cv::CC_STAT_AREA) * cell_area < min_area_m2)
            {
                continue;
            }
            for (const auto& [nx, ny] :
                 { std::pair{ x + 1, y }, { x - 1, y }, { x, y + 1 }, { x, y - 1 } })
            {
                if (geometry.contains(nx, ny) && cells.at<std::uint8_t>(ny, nx) == kFree)
                {
                    pockets.edge.emplace_back(x, y);
                    break;
                }
            }
        }
    }
    return pockets;
}

std::vector<int>
edgeInView(const cv::Mat& cells, const Pockets& pockets, const cv::Point& from, int reach_cells)
{
    std::vector<int> sees;
    for (std::size_t i = 0; i < pockets.edge.size(); ++i)
    {
        const cv::Point target = pockets.edge[i];
        if (((target.x - from.x) * (target.x - from.x)) +
                ((target.y - from.y) * (target.y - from.y)) >
            reach_cells * reach_cells)
        {
            continue;
        }
        const int        pocket = pockets.labels.at<int>(target);
        cv::LineIterator line(cells, from, target, 8);
        for (int j = 0; j < line.count; ++j, ++line)
        {
            const cv::Point at = line.pos();
            if (cells.at<std::uint8_t>(at) == kFree)
            {
                continue;
            }
            if (pockets.labels.at<int>(at) == pocket)
            {
                sees.push_back(static_cast<int>(i));
            }
            break;
        }
    }
    return sees;
}

}  // namespace canopy
