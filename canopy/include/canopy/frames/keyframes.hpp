/**
 * @file keyframes.hpp
 * @brief When a camera frame becomes a keyframe: a camera holding still on a view it has not
 *        given yet.
 *
 * A keyframe is the one frame of a view that is segmented and lifted into the map, however long
 * the detector takes: a robot that turns, tilts or walks on gives a new view, one that stands
 * gives none until the view is old.
 */

#ifndef CANOPY__FRAMES__KEYFRAMES_HPP_
#define CANOPY__FRAMES__KEYFRAMES_HPP_

#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <deque>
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
    /// The optical axis differs this much from every recent keyframe's, rad.
    double min_turn_rad = 0.17;
    double min_move_m   = 0.3;  ///< Or the camera moved this far, m.
    /// Or the last keyframe is this old: a view looked at again, s. Short enough for a consumer
    /// of the stills that reads only recent ones (a robot standing still keeps being seen).
    double period_s = 5.0;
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

/// A keyframe's view: where its camera was, and when.
struct KeptView
{
    Eigen::Isometry3d pose    = Eigen::Isometry3d::Identity();
    double            stamp_s = 0.0;  ///< s.
};

/**
 * @brief Whether a still frame is a keyframe: a view none of the recent keyframes gave.
 *
 * Looking up and back down gives the level view once, not twice.
 *
 * @param[in] recent  The camera's keyframes, any order; those older than @p rule.period_s count
 *                    as not given.
 * @param[in] view    This frame's camera pose, in the same frame as the kept ones.
 * @param[in] stamp_s This frame's stamp, s.
 * @param[in] rule    When a view is new.
 * @return True when no recent keyframe is within both of the rule's limits of @p view.
 */
[[nodiscard]] bool isNewView(
    std::span<const KeptView> recent, const Eigen::Isometry3d& view, double stamp_s,
    const KeyframeRule& rule);

/**
 * @brief Whether a still frame is a keyframe, a forced one included.
 *
 * @param[in] forced True for the first still frame of a second look: the view it turns in place
 *                   to may be one the rule has already given, and its glimpse is not retried.
 * @return True when @p forced, or isNewView().
 */
[[nodiscard]] bool isKeyframe(
    std::span<const KeptView> recent, const Eigen::Isometry3d& view, double stamp_s,
    const KeyframeRule& rule, bool forced);

/**
 * @brief The stamps at which a camera's pose is read to judge it held: the start, middle and end
 *        of the settle window.
 *
 * @param[in] stamp_s  The frame's stamp, s.
 * @param[in] settle_s The window, s.
 * @return Nothing when the window starts before time zero: simulated time begins at 0, and a
 *         negative stamp is no time at all.
 */
[[nodiscard]] std::optional<std::array<double, 3>> settleStamps(double stamp_s, double settle_s);

/**
 * @brief Erases the entries of @p kept whose stamp is more than @p max_age_s before @p now_s.
 *
 * @tparam T An element with a stamp_s member, s.
 * @return How many were erased.
 */
template <typename T>
std::size_t eraseOlder(std::deque<T>& kept, double now_s, double max_age_s)
{
    return std::erase_if(kept, [&](const T& entry) { return now_s - entry.stamp_s > max_age_s; });
}

}  // namespace canopy

#endif  // CANOPY__FRAMES__KEYFRAMES_HPP_
