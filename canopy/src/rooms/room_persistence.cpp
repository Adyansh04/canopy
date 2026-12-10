/**
 * @file room_persistence.cpp
 * @brief Regions that persist as the clearance threshold falls: one seed per room.
 */

#include <algorithm>
#include <array>
#include <cstdint>

#include "canopy/rooms/detail/segmentation_steps.hpp"
#include "canopy/rooms/room_segmentation.hpp"

namespace canopy::detail
{

int persistenceLabels(
    const cv::Mat& cells, const cv::Mat& clearance, const RoomSegmentationParams& params,
    cv::Mat& labels)
{
    const int         cols      = cells.cols;
    const int         rows      = cells.rows;
    const std::size_t total     = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const auto*       occupancy = cells.ptr<std::uint8_t>(0);
    const auto*       height    = clearance.ptr<float>(0);

    std::vector<int> order;
    order.reserve(total);
    for (int index = 0; index < rows * cols; ++index)
    {
        if (occupancy[index] == kFree)
        {
            order.push_back(index);
        }
    }
    // Ties by index keep the result independent of the sort's stability.
    std::sort(order.begin(), order.end(), [height](int a, int b) {
        return height[a] != height[b] ? height[a] > height[b] : a < b;
    });

    struct Peak
    {
        float birth;
        float death       = 0.0F;
        int   absorbed_by = -1;
    };
    std::vector<Peak> peaks;
    std::vector<int>  parent(total, -1);   // Union-find over added cells; -1 not yet added.
    std::vector<int>  peak_at(total, -1);  // The peak a root cell stands for.
    std::vector<int>  owner(total, -1);    // The peak a cell climbs to.
    const auto        find = [&parent](int cell) {
        while (parent[static_cast<std::size_t>(cell)] != cell)
        {
            auto& up = parent[static_cast<std::size_t>(cell)];
            up       = parent[static_cast<std::size_t>(up)];
            cell     = up;
        }
        return cell;
    };

    for (const int cell : order)
    {
        const auto slot = static_cast<std::size_t>(cell);
        const int  x    = cell % cols;
        const int  y    = cell / cols;

        std::array<int, 4> roots{};
        std::size_t        root_count = 0;
        int                uphill     = -1;
        std::array<int, 4> neighbours{};
        std::array<int, 4> neighbour_roots{};
        std::size_t        neighbour_count = 0;
        for (const auto& [dx, dy] : kNeighbours4)
        {
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= cols || ny >= rows ||
                parent
                        [(static_cast<std::size_t>(ny) * static_cast<std::size_t>(cols)) +
                         static_cast<std::size_t>(nx)] < 0)
            {
                continue;
            }
            const int neighbour = (ny * cols) + nx;
            if (uphill < 0 || height[neighbour] > height[uphill] ||
                (height[neighbour] == height[uphill] && neighbour < uphill))
            {
                uphill = neighbour;
            }
            const int root                     = find(neighbour);
            neighbours[neighbour_count]        = neighbour;
            neighbour_roots[neighbour_count++] = root;
            if (std::find(
                    roots.begin(),
                    roots.begin() + static_cast<std::ptrdiff_t>(root_count),
                    root) == roots.begin() + static_cast<std::ptrdiff_t>(root_count))
            {
                roots[root_count++] = root;
            }
        }

        if (root_count == 0)
        {
            parent[slot]  = cell;
            peak_at[slot] = static_cast<int>(peaks.size());
            owner[slot]   = peak_at[slot];
            peaks.push_back({ height[cell] });
            continue;
        }

        // The elder rule: the component with the higher peak survives the meeting.
        int elder = roots[0];
        for (std::size_t i = 1; i < root_count; ++i)
        {
            if (peaks[static_cast<std::size_t>(peak_at[static_cast<std::size_t>(roots[i])])].birth >
                peaks[static_cast<std::size_t>(peak_at[static_cast<std::size_t>(elder)])].birth)
            {
                elder = roots[i];
            }
        }
        parent[slot] = elder;
        owner[slot]  = owner[static_cast<std::size_t>(uphill)];
        for (std::size_t i = 0; i < root_count; ++i)
        {
            if (roots[i] == elder)
            {
                continue;
            }
            // A dropped peak joins the survivor's neighbouring cell of highest clearance, not
            // whichever component its own neighbour merged into higher up (that could be across
            // a doorway). Two peaks dying at one cell would otherwise each take the other, and
            // the floor draining into them would belong to no room.
            int across = -1;
            for (std::size_t n = 0; n < neighbour_count; ++n)
            {
                if (neighbour_roots[n] == elder &&
                    (across < 0 || height[neighbours[n]] > height[across]))
                {
                    across = neighbours[n];
                }
            }
            Peak& younger =
                peaks[static_cast<std::size_t>(peak_at[static_cast<std::size_t>(roots[i])])];
            younger.death                              = height[cell];
            younger.absorbed_by                        = owner[static_cast<std::size_t>(across)];
            parent[static_cast<std::size_t>(roots[i])] = elder;
        }
    }

    std::vector<int> label_of(peaks.size(), 0);
    int              count = 0;
    for (std::size_t peak = 0; peak < peaks.size(); ++peak)
    {
        const Peak& candidate = peaks[peak];
        const bool  doorway   = candidate.death <= 0.5 * params.max_doorway_width ||
                             candidate.death <= params.max_pinch_ratio * candidate.birth;
        if (candidate.birth >= params.min_peak &&
            candidate.birth - candidate.death >= params.min_persistence && doorway)
        {
            label_of[peak] = ++count;
        }
    }
    // A dropped peak joins the first kept peak along its chain. Chains point at components that
    // were already alive, so they end; the step cap only guards against a logic error.
    for (std::size_t peak = 0; peak < peaks.size(); ++peak)
    {
        int         next  = static_cast<int>(peak);
        std::size_t steps = 0;
        while (next >= 0 && label_of[static_cast<std::size_t>(next)] == 0 && steps++ < peaks.size())
        {
            next = peaks[static_cast<std::size_t>(next)].absorbed_by;
        }
        if (next >= 0)
        {
            label_of[peak] = label_of[static_cast<std::size_t>(next)];
        }
    }

    labels   = cv::Mat::zeros(rows, cols, CV_32S);
    int* out = labels.ptr<int>(0);
    for (const int cell : order)
    {
        out[cell] = label_of[static_cast<std::size_t>(owner[static_cast<std::size_t>(cell)])];
    }
    return count;
}

}  // namespace canopy::detail
