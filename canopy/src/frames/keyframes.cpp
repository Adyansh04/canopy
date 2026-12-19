/**
 * @file keyframes.cpp
 * @brief The keyframe rules.
 */

#include "canopy/frames/keyframes.hpp"

#include <algorithm>
#include <cmath>

namespace canopy
{
namespace
{

/// Whether two cameras give one view, by the rule's limits.
bool sameView(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b, const KeyframeRule& rule)
{
    const ViewChange change = viewChange(a, b);
    return change.turn_rad < rule.min_turn_rad && change.move_m < rule.min_move_m;
}

}  // namespace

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
    const std::deque<KeptView>& recent, const Eigen::Isometry3d& view, double stamp_s,
    const KeyframeRule& rule)
{
    return std::ranges::none_of(recent, [&](const KeptView& kept) {
        return sameView(kept.pose, view, rule) && stamp_s - kept.stamp_s < rule.period_s;
    });
}

bool KeyframeChooser::recheck(
    const Eigen::Isometry3d& view, double stamp_s, const KeyframeRule& rule) const
{
    return recheck_at_ && stamp_s >= *recheck_at_ && !recent_.empty() &&
           sameView(recent_.back().pose, view, rule);
}

bool KeyframeChooser::due(
    const Eigen::Isometry3d& view, double stamp_s, const KeyframeRule& rule, bool forced) const
{
    if (forced || recheck(view, stamp_s, rule))
    {
        return true;
    }
    const bool spaced = recent_.empty() || stamp_s - recent_.back().stamp_s >= rule.min_gap_s;
    return spaced && isNewView(recent_, view, stamp_s, rule);
}

void KeyframeChooser::take(const Eigen::Isometry3d& view, double stamp_s, const KeyframeRule& rule)
{
    rechecks_ = recheck(view, stamp_s, rule) ? rechecks_ + 1 : 0;
    recheck_at_.reset();
    recent_.push_back({ .pose = view, .stamp_s = stamp_s });
    if (recent_.size() > kRecentViews)
    {
        recent_.pop_front();
    }
}

void KeyframeChooser::judge(double stamp_s, bool in_doubt, const KeyframeRule& rule)
{
    if (recent_.empty() || stamp_s < recent_.back().stamp_s)
    {
        return;  // A newer keyframe is on its way to the detector.
    }
    recheck_at_.reset();
    if (in_doubt && rechecks_ < rule.max_rechecks)
    {
        recheck_at_ = stamp_s + rule.recheck_gap_s;
    }
}

void KeyframeChooser::doubt(double stamp_s, const KeyframeRule& rule)
{
    if (!recheck_at_ && !recent_.empty() && rule.max_rechecks > 0)
    {
        rechecks_   = 0;
        recheck_at_ = std::max(stamp_s, recent_.back().stamp_s + rule.recheck_gap_s);
    }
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
