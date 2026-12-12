/**
 * @file box_sampling.cpp
 * @brief A box's faces as points.
 */

#include "canopy/observations/box_sampling.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace canopy
{

std::span<const Eigen::Vector3f>
sampleBox(const OrientedBox& box, double spacing, ObservationBatch& batch)
{
    const Eigen::Vector3f size = box.size.cwiseMax(0.0F);
    std::array<int, 3>    steps{};
    for (int axis = 0; axis < 3; ++axis)
    {
        steps[static_cast<std::size_t>(axis)] =
            std::max(1, static_cast<int>(std::ceil(size[axis] / std::max(spacing, 1e-3))));
    }
    const auto [nx, ny, nz] = steps;
    // Two faces across each pair of axes, a grid of (n + 1) x (m + 1) points on each.
    const auto side = [](int steps_along) { return static_cast<std::size_t>(steps_along) + 1; };
    const std::size_t count =
        2 * ((side(nx) * side(ny)) + (side(nx) * side(nz)) + (side(ny) * side(nz)));
    const std::span<Eigen::Vector3f> points = batch.allocatePoints(count);
    const Eigen::Matrix3f            rotation =
        Eigen::AngleAxisf(box.yaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    const Eigen::Vector3f low = -0.5F * size;
    const Eigen::Vector3f step(
        size.x() / static_cast<float>(nx),
        size.y() / static_cast<float>(ny),
        size.z() / static_cast<float>(nz));
    std::size_t next = 0;
    // Each face: two axes run over the grid, the third sits at either end.
    const auto face = [&](int a, int b, int c) {
        const auto sa = steps[static_cast<std::size_t>(a)];
        const auto sb = steps[static_cast<std::size_t>(b)];
        for (const float end : { low[c], -low[c] })
        {
            for (int i = 0; i <= sa; ++i)
            {
                for (int j = 0; j <= sb; ++j)
                {
                    Eigen::Vector3f local;
                    local[a]       = low[a] + (static_cast<float>(i) * step[a]);
                    local[b]       = low[b] + (static_cast<float>(j) * step[b]);
                    local[c]       = end;
                    points[next++] = box.centre + (rotation * local);
                }
            }
        }
    };
    face(0, 1, 2);
    face(0, 2, 1);
    face(1, 2, 0);
    return points;
}

}  // namespace canopy
