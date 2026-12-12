#ifndef CANOPY__OBSERVATIONS__BOX_SAMPLING_HPP_
#define CANOPY__OBSERVATIONS__BOX_SAMPLING_HPP_

/**
 * @file box_sampling.hpp
 * @brief Points for a detection that came as a box alone, so fusion handles it like any other.
 */

#include <Eigen/Core>
#include <cmath>
#include <span>

#include "canopy/observations/observation.hpp"

namespace canopy
{

/// Box sides above this are a detector's fault, not furniture, m.
inline constexpr float kMaxBoxSideM = 30.0F;

/**
 * @brief Whether a detector's box can be sampled: finite, every side above zero and at most
 * kMaxBoxSideM.
 *
 * @param box The box as the detector reported it.
 * @return False for a box to drop, whose sampling would be undefined or unbounded.
 */
[[nodiscard]] inline bool usableBox(const OrientedBox& box)
{
    return box.size.allFinite() && box.centre.allFinite() && std::isfinite(box.yaw) &&
           (box.size.array() > 0.0F).all() && (box.size.array() <= kMaxBoxSideM).all();
}

/**
 * @brief Points over the six faces of @p box, a grid on each with at most @p spacing between
 *        neighbours, held by @p batch.
 *
 * @param box     The box, map frame.
 * @param spacing The widest gap between points, m; the object map's voxel keeps every face whole.
 * @param batch   Holds the points until it is cleared.
 * @return The points, map frame, m.
 */
[[nodiscard]] std::span<const Eigen::Vector3f>
sampleBox(const OrientedBox& box, double spacing, ObservationBatch& batch);

}  // namespace canopy

#endif  // CANOPY__OBSERVATIONS__BOX_SAMPLING_HPP_
