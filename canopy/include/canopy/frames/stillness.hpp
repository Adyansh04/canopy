#pragma once

#include <deque>

namespace canopy
{

/// One odometry sample: when it was taken, where the base was and how it was moving.
struct MotionSample
{
    double stamp_s = 0.0;
    double x       = 0.0;  ///< m, odometry frame
    double y       = 0.0;  ///< m, odometry frame
    double yaw     = 0.0;  ///< rad
    double vx      = 0.0;  ///< m/s, base frame
    double vy      = 0.0;  ///< m/s, base frame
    double wz      = 0.0;  ///< rad/s
};

/**
 * @brief Whether the base was still over the window before a frame.
 *
 * Judged on the window as a whole, so a base that sways where it stands, as a legged robot's does,
 * still counts: the mean velocity, and the furthest the base strayed from its pose at the frame,
 * must both stay within the limits. Walking or turning moves the base past them within the window.
 *
 * @param samples Odometry, oldest first.
 * @param stamp_s The frame's stamp.
 * @param window_s How long the base must have been still before the frame.
 * @param max_speed_mps Mean speed limit; the base may stray max_speed_mps * window_s metres from
 *        its pose at the frame.
 * @param max_turn_rate_rad_s Mean turn-rate limit; the base may turn max_turn_rate_rad_s * window_s.
 * @return False as well when the samples do not cover the window.
 */
[[nodiscard]] bool stillOver(
    const std::deque<MotionSample>& samples, double stamp_s, double window_s, double max_speed_mps,
    double max_turn_rate_rad_s);

/**
 * @brief Whether a frame taken while the base moved is steady enough to show what is gone and
 *        what is new, though not where things are to the voxel.
 *
 * The base turned no faster than the limit at any sample over the window before the frame, and an
 * odometry sample lies close to the frame's stamp, so the frame's pose spans a short interpolation.
 *
 * @param samples Odometry, oldest first.
 * @param stamp_s The frame's stamp.
 * @param window_s How far before the frame the turn rate is checked.
 * @param max_turn_rate_rad_s Turn-rate limit, at every sample of the window.
 * @param max_gap_s Furthest the nearest odometry sample may be from the frame's stamp.
 * @return False as well when no sample lies in the window.
 */
[[nodiscard]] bool steadyOver(
    const std::deque<MotionSample>& samples, double stamp_s, double window_s,
    double max_turn_rate_rad_s, double max_gap_s);

}  // namespace canopy
