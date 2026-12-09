/**
 * @file room_regions.cpp
 * @brief Tidying the regions: small ones merged, corridors split off, labels made compact.
 */

#include <algorithm>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <unordered_map>

#include "canopy/rooms/detail/segmentation_steps.hpp"
#include "canopy/rooms/room_segmentation.hpp"

namespace canopy::detail
{

void mergeSmallRegions(cv::Mat& labels, int count, int min_cells)
{
    const int rows = labels.rows;
    const int cols = labels.cols;
    for (;;)
    {
        std::vector<int>                      area(static_cast<std::size_t>(count) + 1, 0);
        std::unordered_map<std::int64_t, int> border;
        const auto                            key = [count](int a, int b) {
            return (static_cast<std::int64_t>(a) * (count + 1)) + b;
        };
        for (int y = 0; y < rows; ++y)
        {
            const int* row = labels.ptr<int>(y);
            const int* up  = y + 1 < rows ? labels.ptr<int>(y + 1) : nullptr;
            for (int x = 0; x < cols; ++x)
            {
                const int a = row[x];
                ++area[static_cast<std::size_t>(a)];
                if (a == 0)
                {
                    continue;
                }
                if (x + 1 < cols && row[x + 1] > 0 && row[x + 1] != a)
                {
                    ++border[key(a, row[x + 1])];
                    ++border[key(row[x + 1], a)];
                }
                if (up != nullptr && up[x] > 0 && up[x] != a)
                {
                    ++border[key(a, up[x])];
                    ++border[key(up[x], a)];
                }
            }
        }

        int smallest = 0;
        for (int label = 1; label <= count; ++label)
        {
            const auto label_area = area[static_cast<std::size_t>(label)];
            if (label_area > 0 && label_area < min_cells &&
                (smallest == 0 || label_area < area[static_cast<std::size_t>(smallest)]))
            {
                smallest = label;
            }
        }
        if (smallest == 0)
        {
            return;
        }
        int into        = 0;
        int into_border = 0;
        for (int other = 1; other <= count; ++other)
        {
            const auto found = border.find(key(smallest, other));
            if (found != border.end() && found->second > into_border)
            {
                into        = other;
                into_border = found->second;
            }
        }
        // A pocket that touches no other region is clutter, not a room.
        labels.setTo(into, labels == smallest);
    }
}

int splitCorridors(
    cv::Mat& labels, int count, const cv::Mat& clearance, const GridGeometry& geometry,
    const RoomSegmentationParams& params)
{
    const double  radius = 0.5 * params.corridor_width;
    const int     reach  = std::max(1, geometry.cellsFor(radius));
    const cv::Mat disc =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size((2 * reach) + 1, (2 * reach) + 1));
    const double cell_area = geometry.resolution * geometry.resolution;

    const cv::Mat free_space = labels > 0;
    const cv::Mat centres    = free_space & (clearance >= radius);
    cv::Mat       wide;
    cv::dilate(centres, wide, disc);
    const cv::Mat narrow = free_space & ~wide;

    cv::Mat   parts;
    cv::Mat   stats;
    cv::Mat   centroids;
    const int found = cv::connectedComponentsWithStats(narrow, parts, stats, centroids, 4, CV_32S);
    int       next  = count + 1;
    for (int part = 1; part < found; ++part)
    {
        if (stats.at<int>(part, cv::CC_STAT_AREA) * cell_area < params.min_corridor_area)
        {
            continue;
        }
        const cv::Mat          mask = parts == part;
        std::vector<cv::Point> points;
        cv::findNonZero(mask, points);
        const cv::RotatedRect box    = cv::minAreaRect(points);
        const double          length = std::max(box.size.width, box.size.height);
        const double          width  = std::max(1.0F, std::min(box.size.width, box.size.height));
        if (length / width < params.corridor_aspect)
        {
            continue;
        }
        // A region the corridor takes most of was the corridor already: it goes with it whole.
        std::vector<int> taken(static_cast<std::size_t>(next), 0);
        std::vector<int> area(static_cast<std::size_t>(next), 0);
        for (int y = 0; y < labels.rows; ++y)
        {
            const auto* row      = labels.ptr<int>(y);
            const auto* part_row = mask.ptr<std::uint8_t>(y);
            for (int x = 0; x < labels.cols; ++x)
            {
                if (row[x] > 0 && row[x] < next)
                {
                    ++area[static_cast<std::size_t>(row[x])];
                    taken[static_cast<std::size_t>(row[x])] += static_cast<int>(part_row[x] != 0);
                }
            }
        }
        const int corridor = next++;
        labels.setTo(corridor, mask);
        for (int label = 1; label < corridor; ++label)
        {
            const auto slot = static_cast<std::size_t>(label);
            if (area[slot] > 0 && taken[slot] * 10 >= area[slot] * 7)
            {
                labels.setTo(corridor, labels == label);
            }
        }
    }
    return next - 1;
}

int compactLabels(cv::Mat& labels, int count)
{
    std::vector<int> relabel(static_cast<std::size_t>(count) + 1, 0);
    int              next = 0;
    for (int y = 0; y < labels.rows; ++y)
    {
        int* row = labels.ptr<int>(y);
        for (int x = 0; x < labels.cols; ++x)
        {
            const int value = row[x];
            if (value == 0)
            {
                continue;
            }
            int& mapped = relabel[static_cast<std::size_t>(value)];
            if (mapped == 0)
            {
                mapped = ++next;
            }
            row[x] = mapped;
        }
    }
    return next;
}

}  // namespace canopy::detail
