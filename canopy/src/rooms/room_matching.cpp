/**
 * @file room_matching.cpp
 * @brief Keeping rooms' identities across re-segmentation and map growth.
 */

#include <algorithm>
#include <cstdint>

#include "canopy/rooms/room_segmentation.hpp"

namespace canopy
{

std::vector<int> matchRegions(
    const cv::Mat& previous, int previous_count, const cv::Mat& current, int current_count,
    double min_iou)
{
    std::vector<int> match(static_cast<std::size_t>(current_count), 0);
    if (previous.empty() || previous.size() != current.size() || previous_count == 0)
    {
        return match;
    }

    const auto       stride = static_cast<std::size_t>(current_count) + 1;
    std::vector<int> overlap((static_cast<std::size_t>(previous_count) + 1) * stride, 0);
    std::vector<int> previous_area(static_cast<std::size_t>(previous_count) + 1, 0);
    std::vector<int> current_area(stride, 0);
    for (int y = 0; y < current.rows; ++y)
    {
        const int* before = previous.ptr<int>(y);
        const int* after  = current.ptr<int>(y);
        for (int x = 0; x < current.cols; ++x)
        {
            const auto p = static_cast<std::size_t>(std::clamp(before[x], 0, previous_count));
            const auto c = static_cast<std::size_t>(std::clamp(after[x], 0, current_count));
            ++previous_area[p];
            ++current_area[c];
            ++overlap[(p * stride) + c];
        }
    }

    struct Pair
    {
        double iou;
        int    previous_label;
        int    current_label;
    };
    std::vector<Pair> pairs;
    for (int p = 1; p <= previous_count; ++p)
    {
        for (int c = 1; c <= current_count; ++c)
        {
            const int shared =
                overlap[(static_cast<std::size_t>(p) * stride) + static_cast<std::size_t>(c)];
            if (shared == 0)
            {
                continue;
            }
            const int unite = previous_area[static_cast<std::size_t>(p)] +
                              current_area[static_cast<std::size_t>(c)] - shared;
            const double iou = static_cast<double>(shared) / unite;
            if (iou >= min_iou)
            {
                pairs.push_back({ iou, p, c });
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        return a.iou > b.iou;
    });
    std::vector<bool> taken(static_cast<std::size_t>(previous_count) + 1, false);
    for (const Pair& pair : pairs)
    {
        auto& slot = match[static_cast<std::size_t>(pair.current_label - 1)];
        if (slot != 0 || taken[static_cast<std::size_t>(pair.previous_label)])
        {
            continue;
        }
        slot                                                 = pair.previous_label;
        taken[static_cast<std::size_t>(pair.previous_label)] = true;
    }
    return match;
}

cv::Mat resampleLabels(const cv::Mat& labels, const GridGeometry& from, const GridGeometry& to)
{
    // remapLayer's rule, which regrids the coverage and structure layers too, and its size guard.
    const std::vector<int> flat(labels.begin<int>(), labels.end<int>());
    std::vector<int>       out = remapLayer(flat, from, to, 0);
    return cv::Mat(to.height, to.width, CV_32S, out.data()).clone();
}

}  // namespace canopy
