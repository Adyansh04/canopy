/**
 * @file cloud_box.cpp
 * @brief How many points of a cloud lie in a box.
 */

#include "canopy_perception/cloud_box.hpp"

#include <cmath>

namespace canopy_perception
{

int countPointsInBox(
    std::span<const std::array<float, 3>> points, const OrientedBox& box, double margin_m,
    double floor_clearance_m)
{
    // The box's axes in the frame are the columns of its rotation: a point's coordinates along
    // them are dot products with its offset from the centre.
    const auto [w, x, y, z] = box.rotation;
    const std::array<double, 3> along{ 1.0 - (2.0 * ((y * y) + (z * z))),
                                       2.0 * ((x * y) + (w * z)),
                                       2.0 * ((x * z) - (w * y)) };
    const std::array<double, 3> across{ 2.0 * ((x * y) - (w * z)),
                                        1.0 - (2.0 * ((x * x) + (z * z))),
                                        2.0 * ((y * z) + (w * x)) };
    const std::array<double, 3> up{ 2.0 * ((x * z) + (w * y)),
                                    2.0 * ((y * z) - (w * x)),
                                    1.0 - (2.0 * ((x * x) + (y * y))) };

    const double half_x = (0.5 * box.size[0]) + margin_m;
    const double half_y = (0.5 * box.size[1]) + margin_m;
    const double top    = (0.5 * box.size[2]) + margin_m;
    const double bottom = (-0.5 * box.size[2]) + floor_clearance_m;

    int inside = 0;
    for (const auto& point : points)
    {
        const double dx = static_cast<double>(point[0]) - box.centre[0];
        const double dy = static_cast<double>(point[1]) - box.centre[1];
        const double dz = static_cast<double>(point[2]) - box.centre[2];
        const double u  = (dx * along[0]) + (dy * along[1]) + (dz * along[2]);
        const double v  = (dx * across[0]) + (dy * across[1]) + (dz * across[2]);
        const double h  = (dx * up[0]) + (dy * up[1]) + (dz * up[2]);
        if (std::abs(u) <= half_x && std::abs(v) <= half_y && h >= bottom && h <= top)
        {
            ++inside;
        }
    }
    return inside;
}

}  // namespace canopy_perception
