#ifndef CANOPY_PERCEPTION__CLOUD_BOX_HPP_
#define CANOPY_PERCEPTION__CLOUD_BOX_HPP_

/**
 * @file cloud_box.hpp
 * @brief How many points of a cloud lie in a box, so a stand-in detector reports only what a
 *        LiDAR actually hits.
 */

#include <array>
#include <span>

namespace canopy_perception
{

/// A box in some frame: its centre, its orientation and its full widths.
struct OrientedBox
{
    std::array<double, 3> centre{};                        ///< m.
    std::array<double, 4> rotation{ 1.0, 0.0, 0.0, 0.0 };  ///< Unit quaternion: w, x, y, z.
    std::array<double, 3> size{};                          ///< Full widths along its own axes, m.
};

/**
 * @brief Counts the points that lie in @p box.
 * @details The box grows by @p margin_m on every side but its bottom, since LiDAR returns lie on
 * its surface. Its lowest @p floor_clearance_m does not count, so the floor under a table is not
 * the table.
 * @param points            x, y, z of each point, in the frame @p box is given in, m.
 * @param box               The box.
 * @param margin_m          How far outside a side or the top a point may lie and still count, m.
 * @param floor_clearance_m Height above the box's bottom below which points do not count, m.
 * @return The number of points in the box.
 */
[[nodiscard]] int countPointsInBox(
    std::span<const std::array<float, 3>> points, const OrientedBox& box, double margin_m,
    double floor_clearance_m);

}  // namespace canopy_perception

#endif  // CANOPY_PERCEPTION__CLOUD_BOX_HPP_
