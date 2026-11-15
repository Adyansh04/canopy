/**
 * @file keyframes.hpp
 * @brief When a camera frame becomes a keyframe: a camera holding still on a view it has not
 *        given yet.
 *
 * A keyframe is the one frame of a view that is segmented and lifted into the map, however long
 * the detector takes: a robot that turns, tilts or walks on gives a new view, one that stands
 * gives none until the view is old.
 */

#ifndef CANOPY__KEYFRAMES_HPP_
#define CANOPY__KEYFRAMES_HPP_

#include <Eigen/Geometry>
#include <optional>
#include <span>

namespace canopy
{

/// How far apart two views are.
struct ViewChange
{
    double turn_rad = 0.0;  ///< Angle between the optical axes (z of each frame), rad.
    double move_m   = 0.0;  ///< Distance between the cameras, m.
};

/// When a still frame starts a new view.
struct KeyframeRule
{
    double min_turn_rad = 0.17;  ///< The optical axis turned this far since the last one, rad.
    double min_move_m   = 0.3;   ///< Or the camera moved this far, m.
    double period_s     = 20.0;  ///< Or the last keyframe is this old: a view looked at again, s.
};

/**
 * @brief The change from one camera pose to another.
 *
 * @param[in] a The first optical frame (z forward) in some frame.
 * @param[in] b The second, in the same frame.
 * @return The angle between their optical axes and the distance between them.
 */
[[nodiscard]] ViewChange viewChange(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b);

/**
 * @brief Whether a camera held its view over a window: every pose within the limits of the last.
 *
 * @param[in] poses        The camera's poses over the window, oldest first, newest last.
 * @param[in] max_turn_rad Largest turn of the optical axis allowed, rad.
 * @param[in] max_move_m   Largest move allowed, m.
 * @return True when every pose is within both limits of the newest; false for fewer than two.
 */
[[nodiscard]] bool
viewHeld(std::span<const Eigen::Isometry3d> poses, double max_turn_rad, double max_move_m);

/**
 * @brief Whether a still frame is a keyframe.
 *
 * @param[in] last_view  The last keyframe's camera pose, none before the first.
 * @param[in] last_s     The last keyframe's stamp, s.
 * @param[in] view       This frame's camera pose, in the same frame as @p last_view.
 * @param[in] stamp_s    This frame's stamp, s.
 * @param[in] rule       When a view is new.
 * @return True for the first frame, a new view, or a view not given for @p rule.period_s.
 */
[[nodiscard]] bool isNewView(
    const std::optional<Eigen::Isometry3d>& last_view, double last_s, const Eigen::Isometry3d& view,
    double stamp_s, const KeyframeRule& rule);

}  // namespace canopy

#endif  // CANOPY__KEYFRAMES_HPP_
