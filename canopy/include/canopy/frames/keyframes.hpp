/**
 * @file keyframes.hpp
 * @brief When a camera frame becomes a keyframe: a camera holding still on a view it has not
 *        given yet.
 *
 * A keyframe is the one frame of a view that is segmented and lifted into the map, however long
 * the detector takes: a robot that turns, tilts or walks on gives a new view, one that stands
 * gives none until the view is old, or shows something that another look has to settle.
 */

#ifndef CANOPY__FRAMES__KEYFRAMES_HPP_
#define CANOPY__FRAMES__KEYFRAMES_HPP_

#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <deque>
#include <optional>
#include <span>
#include <vector>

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
    /// And none sooner than this after the last keyframe, whatever the view, s.
    double min_gap_s = 0.0;
    /// Further frames of a view whose last one left something in doubt, at most; 0 for none.
    int max_rechecks = 0;
    /// How long after that frame the next one is, s: far enough apart to count as two looks.
    double recheck_gap_s = 1.0;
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
    const std::deque<KeptView>& recent, const Eigen::Isometry3d& view, double stamp_s,
    const KeyframeRule& rule);

/**
 * @class KeyframeChooser
 * @brief Picks which of one camera's still frames are keyframes.
 * @details A frame is one when the rule calls its view new, when something asks for it (a second
 * look, a task), or when the last keyframe of the same view left something in doubt: an object
 * seen once, or one whose place it saw through. Such a view is looked at again, up to the rule's
 * max_rechecks, until nothing in it is in doubt, so that a short stop settles what changed.
 */
class KeyframeChooser
{
public:
    /**
     * @brief Whether the still frame seen from @p view is a keyframe.
     * @param view    The camera's pose in the map.
     * @param stamp_s The frame's stamp, s.
     * @param rule    When a view is new, how far apart keyframes are, and how often one is rechecked.
     * @param forced  Something asks for this frame: it is one whatever the rule says.
     */
    [[nodiscard]] bool
    due(const Eigen::Isometry3d& view, double stamp_s, const KeyframeRule& rule, bool forced) const;

    /// Counts the frame as given: the same view is not new again until the rule's period is over.
    void take(const Eigen::Isometry3d& view, double stamp_s, const KeyframeRule& rule);

    /**
     * @brief Takes what the detections of a keyframe left of the view.
     * @param stamp_s  The keyframe's stamp, s; one older than the newest says nothing any more.
     * @param in_doubt Whether something in it is in doubt, so that another look should follow.
     * @param rule     The rule it was taken by.
     */
    void judge(double stamp_s, bool in_doubt, const KeyframeRule& rule);

    /**
     * @brief Another sensor left something in the last keyframe's view in doubt.
     * @details The view is looked at again, as if the keyframe itself had left it so, once
     * recheck_gap_s has passed since. A rule without rechecks ignores it.
     * @param stamp_s When, s.
     * @param rule    The rule keyframes are taken by.
     */
    void doubt(double stamp_s, const KeyframeRule& rule);

private:
    /// Whether the frame is the recheck the last keyframe of this view asked for.
    [[nodiscard]] bool
    recheck(const Eigen::Isometry3d& view, double stamp_s, const KeyframeRule& rule) const;

    static constexpr std::size_t kRecentViews = 16;

    std::deque<KeptView>  recent_;        // The newest keyframes, oldest first.
    std::optional<double> recheck_at_;    // From when the last view is looked at again, s.
    int                   rechecks_ = 0;  // Of the last view, taken so far.
};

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
