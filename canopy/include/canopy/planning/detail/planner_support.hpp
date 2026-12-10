#ifndef CANOPY__PLANNING__DETAIL__PLANNER_SUPPORT_HPP_
#define CANOPY__PLANNING__DETAIL__PLANNER_SUPPORT_HPP_

/**
 * @file planner_support.hpp
 * @brief Angles and limits the viewpoint planner's sources share. Not part of the public API.
 */

#include <cmath>
#include <cstddef>
#include <numbers>

#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy::detail
{

inline constexpr double kTwoPi = 2.0 * std::numbers::pi;

/// A frontier reached twice and still open is dropped; its failures count within this, m.
inline constexpr double kExhaustedFrontierRadius = 0.75;

/// Issued viewpoints kept for their reports: only the recent past is ever reported on.
inline constexpr std::size_t kIssuedKept = 16;

/// @p angle wrapped to [-pi, pi], rad.
inline double wrapAngle(double angle) { return std::remainder(angle, kTwoPi); }

/// The yaw the robot arrives at (@p x, @p y) with: facing along its walk, or as it stands, rad.
inline double arrivalYaw(const Pose2D& robot, double x, double y)
{
    return std::hypot(x - robot.x, y - robot.y) > 0.3 ? std::atan2(y - robot.y, x - robot.x) :
                                                        robot.yaw;
}

}  // namespace canopy::detail

#endif  // CANOPY__PLANNING__DETAIL__PLANNER_SUPPORT_HPP_
