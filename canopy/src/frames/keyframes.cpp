/**
 * @file keyframes.cpp
 * @brief The keyframe rules.
 */

#include "canopy/frames/keyframes.hpp"

#include <algorithm>
#include <cmath>

namespace canopy
{

ViewChange viewChange(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b)
{
    const double cosine = std::clamp(a.linear().col(2).dot(b.linear().col(2)), -1.0, 1.0);
    return { .turn_rad = std::acos(cosine), .move_m = (a.translation() - b.translation()).norm() };
}

bool viewHeld(std::span<const Eigen::Isometry3d> poses, double max_turn_rad, double max_move_m)
{
    if (poses.size() < 2)
    {
        return false;
    }
    return std::ranges::all_of(poses, [&](const Eigen::Isometry3d& pose) {
        const ViewChange change = viewChange(pose, poses.back());
        return change.turn_rad <= max_turn_rad && change.move_m <= max_move_m;
    });
}

bool isNewView(
    std::span<const KeptView> recent, const Eigen::Isometry3d& view, double stamp_s,
    const KeyframeRule& rule)
{
    return std::ranges::none_of(recent, [&](const KeptView& kept) {
        const ViewChange change = viewChange(kept.pose, view);
        return change.turn_rad < rule.min_turn_rad && change.move_m < rule.min_move_m &&
               stamp_s - kept.stamp_s < rule.period_s;
    });
}

bool isKeyframe(
    std::span<const KeptView> recent, const Eigen::Isometry3d& view, double stamp_s,
    const KeyframeRule& rule, bool forced)
{
    return forced || isNewView(recent, view, stamp_s, rule);
}

std::optional<std::array<double, 3>> settleStamps(double stamp_s, double settle_s)
{
    if (stamp_s < settle_s)
    {
        return std::nullopt;
    }
    return std::array<double, 3>{ stamp_s - settle_s, stamp_s - (0.5 * settle_s), stamp_s };
}

}  // namespace canopy
