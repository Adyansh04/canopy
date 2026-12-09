/**
 * @file room_outlines.cpp
 * @brief Each room's outline, and where rooms touch.
 */

#include <algorithm>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <unordered_map>
#include <unordered_set>

#include "canopy/rooms/detail/segmentation_steps.hpp"
#include "canopy/rooms/room_segmentation.hpp"

namespace canopy::detail
{

std::vector<cv::Point2d>
outlineOf(const cv::Mat& labels, int label, const GridGeometry& geometry, double tolerance)
{
    const cv::Mat                       mask = labels == label;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
    {
        return {};
    }
    const auto largest =
        std::max_element(contours.begin(), contours.end(), [](const auto& a, const auto& b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    std::vector<cv::Point> simplified;
    cv::approxPolyDP(*largest, simplified, tolerance / geometry.resolution, true);

    std::vector<cv::Point2d> outline;
    outline.reserve(simplified.size());
    for (const cv::Point& point : simplified)
    {
        outline.emplace_back(geometry.centreX(point.x), geometry.centreY(point.y));
    }
    double twice_area = 0.0;
    for (std::size_t i = 0; i < outline.size(); ++i)
    {
        const cv::Point2d& a = outline[i];
        const cv::Point2d& b = outline[(i + 1) % outline.size()];
        twice_area += (a.x * b.y) - (b.x * a.y);
    }
    if (twice_area < 0.0)
    {
        std::reverse(outline.begin(), outline.end());
    }
    return outline;
}

void findContacts(
    const cv::Mat& labels, const cv::Mat& clearance, const GridGeometry& geometry, double min_width,
    std::vector<Region>& regions)
{
    const int rows = labels.rows;
    const int cols = labels.cols;

    // Boundary cells per ordered pair (a < b), both sides included.
    std::unordered_map<std::int64_t, std::vector<int>> boundaries;
    const auto                                         key = [](int a, int b) {
        return (static_cast<std::int64_t>(std::min(a, b)) << 32) | std::max(a, b);
    };
    for (int y = 0; y < rows; ++y)
    {
        const int* row = labels.ptr<int>(y);
        for (int x = 0; x < cols; ++x)
        {
            const int a = row[x];
            if (a == 0)
            {
                continue;
            }
            for (const auto& [dx, dy] : kNeighbours4)
            {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx < 0 || ny < 0 || nx >= cols || ny >= rows)
                {
                    continue;
                }
                const int b = labels.at<int>(ny, nx);
                if (b > 0 && b != a)
                {
                    boundaries[key(a, b)].push_back((y * cols) + x);
                }
            }
        }
    }

    for (auto& [pair, cells] : boundaries)
    {
        const int a = static_cast<int>(pair >> 32);
        const int b = static_cast<int>(pair & 0xFFFFFFFF);
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        std::unordered_set<int> pending(cells.begin(), cells.end());

        while (!pending.empty())
        {
            // Single linkage over a few cells: a jagged boundary through one doorway is one run.
            constexpr int    kLink = 3;
            std::vector<int> run{ *pending.begin() };
            pending.erase(pending.begin());
            for (std::size_t head = 0; head < run.size(); ++head)
            {
                const int x = run[head] % cols;
                const int y = run[head] / cols;
                for (int dy = -kLink; dy <= kLink; ++dy)
                {
                    for (int dx = -kLink; dx <= kLink; ++dx)
                    {
                        if (x + dx < 0 || x + dx >= cols || y + dy < 0 || y + dy >= rows)
                        {
                            continue;
                        }
                        const auto found = pending.find(((y + dy) * cols) + x + dx);
                        if (found != pending.end())
                        {
                            run.push_back(*found);
                            pending.erase(found);
                        }
                    }
                }
            }

            double sum_x         = 0.0;
            double sum_y         = 0.0;
            double max_clearance = 0.0;
            for (const int index : run)
            {
                sum_x += geometry.centreX(index % cols);
                sum_y += geometry.centreY(index / cols);
                max_clearance =
                    std::max(max_clearance, static_cast<double>(clearance.ptr<float>(0)[index]));
            }
            // The clearance at the middle of an opening is half its width.
            const double width = 2.0 * max_clearance;
            if (width < min_width)
            {
                continue;
            }
            const auto count = static_cast<double>(run.size());
            regions[static_cast<std::size_t>(a - 1)].contacts.push_back(
                { b, sum_x / count, sum_y / count, width });
            regions[static_cast<std::size_t>(b - 1)].contacts.push_back(
                { a, sum_x / count, sum_y / count, width });
        }
    }
    for (Region& region : regions)
    {
        std::sort(region.contacts.begin(), region.contacts.end(), [](const auto& l, const auto& r) {
            return l.to_label != r.to_label ? l.to_label < r.to_label : l.x < r.x;
        });
    }
}

}  // namespace canopy::detail
