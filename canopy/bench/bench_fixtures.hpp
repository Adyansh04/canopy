/**
 * @file bench_fixtures.hpp
 * @brief Inputs the benchmarks share: the example apartment's map and synthetic depth frames.
 */

#ifndef CANOPY__BENCH__BENCH_FIXTURES_HPP_
#define CANOPY__BENCH__BENCH_FIXTURES_HPP_

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <span>
#include <string>
#include <vector>

#include "canopy/map/grid.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy::bench
{

inline constexpr double kResolution = 0.05;  // m, as the maps were saved.

/// The apartment's scan map as Cell values, row 0 at the map's bottom edge.
inline cv::Mat apartment()
{
    const cv::Mat image =
        cv::imread(std::string(CANOPY_BENCH_MAPS) + "/apartment.pgm", cv::IMREAD_GRAYSCALE);
    cv::Mat cells(image.size(), CV_8UC1, cv::Scalar(kUnknown));
    cells.setTo(kFree, image >= 250);
    cells.setTo(kOccupied, image <= 50);
    cv::flip(cells, cells, 0);
    return cells;
}

inline GridGeometry geometryOf(const cv::Mat& cells)
{
    return { kResolution, 0.0, 0.0, cells.cols, cells.rows };
}

/// The free cell farthest from anything else: a spot in the middle of the largest room, m.
inline Eigen::Vector2d openestSpot(const cv::Mat& cells, const GridGeometry& geometry)
{
    cv::Mat distance;
    cv::distanceTransform(cells == kFree, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    cv::Point best;
    cv::minMaxLoc(distance, nullptr, nullptr, nullptr, &best);
    return { geometry.origin_x + ((best.x + 0.5) * geometry.resolution),
             geometry.origin_y + ((best.y + 0.5) * geometry.resolution) };
}

/// A head camera 1.21 m up, pitched 47.6 degrees down, looking along +x from a spot, with the
/// depth of the floor it sees.
struct FloorView
{
    Intrinsics         intrinsics{ 433.0, 433.0, 424.0, 240.0, 848, 480 };
    Eigen::Isometry3d  pose = Eigen::Isometry3d::Identity();
    std::vector<float> depth;

    explicit FloorView(const Eigen::Vector2d& at)
    {
        const double          pitch = 0.8307767;
        const Eigen::Vector3d forward(std::cos(pitch), 0.0, -std::sin(pitch));
        const Eigen::Vector3d right(0.0, -1.0, 0.0);
        pose.linear().col(0) = right;
        pose.linear().col(1) = forward.cross(right);
        pose.linear().col(2) = forward;
        pose.translation()   = Eigen::Vector3d(at.x(), at.y(), 1.21);
        depth.assign(
            static_cast<std::size_t>(intrinsics.width) * intrinsics.height,
            std::numeric_limits<float>::quiet_NaN());
        for (int v = 0; v < intrinsics.height; ++v)
        {
            for (int u = 0; u < intrinsics.width; ++u)
            {
                const Eigen::Vector3d ray(
                    (u - intrinsics.cx) / intrinsics.fx,
                    (v - intrinsics.cy) / intrinsics.fy,
                    1.0);
                const double down = (pose.linear() * ray).z();
                // Depth along the optical axis to the floor; above the horizon nothing returns.
                if (down < -1e-3)
                {
                    depth[(static_cast<std::size_t>(v) * intrinsics.width) + u] =
                        static_cast<float>(pose.translation().z() / -down);
                }
            }
        }
    }

    /// Brings the regions @p rois forward by @p nearer_m, so their pixels land on things that
    /// stand above the floor rather than on the floor itself.
    void standUp(std::span<const cv::Rect> rois, float nearer_m)
    {
        for (const cv::Rect& roi : rois)
        {
            for (int v = roi.y; v < roi.y + roi.height; ++v)
            {
                for (int u = roi.x; u < roi.x + roi.width; ++u)
                {
                    float& d = depth[(static_cast<std::size_t>(v) * intrinsics.width) + u];
                    d        = std::max(0.3F, d - nearer_m);
                }
            }
        }
    }

    [[nodiscard]] DepthImage image() const
    {
        return { depth.data(),
                 intrinsics.width,
                 intrinsics.height,
                 static_cast<std::size_t>(intrinsics.width) };
    }
};

/// Eight 96 x 72 px regions across the lower frame, as a detector returns for a cluttered view.
inline std::vector<cv::Rect> clutterRois()
{
    std::vector<cv::Rect> rois;
    for (int i = 0; i < 8; ++i)
    {
        rois.emplace_back(40 + ((i % 4) * 200), 260 + ((i / 4) * 100), 96, 72);
    }
    return rois;
}

/// One filled mask per region of @p rois, all labelled @p label; @p filled holds the pixels.
inline std::vector<MaskInput> masksOver(
    std::span<const cv::Rect> rois, const std::vector<std::uint8_t>& filled,
    const std::string& label)
{
    std::vector<MaskInput> masks;
    masks.reserve(rois.size());
    for (const cv::Rect& roi : rois)
    {
        masks.push_back({ .label  = label,
                          .score  = 0.8F,
                          .x      = roi.x,
                          .y      = roi.y,
                          .width  = roi.width,
                          .height = roi.height,
                          .mask   = filled.data() });
    }
    return masks;
}

}  // namespace canopy::bench

#endif  // CANOPY__BENCH__BENCH_FIXTURES_HPP_
