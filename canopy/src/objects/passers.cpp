/**
 * @file passers.cpp
 * @brief Keeps one id for each of those passing, and lets go of them.
 */

#include "canopy/objects/passers.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace canopy
{

Passers::Passers(TargetTrackerParams params, double forget_s)
  : params_(params)
  , forget_s_(forget_s)
{
    // Forgotten before the tracker would take anybody for them.
    params_.lost_s = 2.0 * forget_s;
}

void Passers::take(
    double stamp_s, std::string_view label, RobotId robot, std::vector<Sighting> shown,
    const Eigen::Vector2d& viewer)
{
    const std::size_t known = seen_.size();
    for (Passer& passer : seen_)
    {
        const auto which =
            passer.label == label ? passer.tracker.take(stamp_s, shown, viewer) : std::nullopt;
        if (which)
        {
            passer.robot = robot;
            shown.erase(shown.begin() + static_cast<std::ptrdiff_t>(*which));
        }
    }
    for (const Sighting& sighting : shown)
    {
        // A frame that comes after a newer one, as another camera's may, shows them once more.
        const auto shows = [&](const Passer& passer) {
            return passer.label == label && stamp_s <= passer.tracker.seenAt() &&
                   (*passer.tracker.at() - sighting.at).norm() <= params_.gate_m;
        };
        if (std::ranges::any_of(std::span(seen_).first(known), shows))
        {
            continue;
        }
        Passer& passer = seen_.emplace_back(Passer{ .id      = ++last_id_,
                                                    .label   = std::string(label),
                                                    .robot   = robot,
                                                    .tracker = TargetTracker(params_) });
        passer.tracker.take(stamp_s, std::span(&sighting, 1), viewer);
    }
}

bool Passers::forget(double now_s)
{
    return std::erase_if(seen_, [&](const Passer& passer) {
               return now_s - passer.tracker.seenAt() > forget_s_;
           }) > 0;
}

}  // namespace canopy
