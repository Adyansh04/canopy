/**
 * @file target_tracker.cpp
 * @brief Picks the tracked thing among a frame's, by place first and colour second.
 */

#include "canopy/objects/target_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace canopy
{
namespace
{

/// Of a sighting's distance from where the target should be, how much its place and its speed take.
constexpr double kPlaceGain = 0.7;
constexpr double kSpeedGain = 0.3;

/// How much more its place takes for each second it was not seen: a speed soon says nothing.
constexpr double kPlaceGainPerS = 0.3;

/// Sightings nearer in time than this, as two cameras' may be, say nothing more of its speed, s.
constexpr double kLeastStep = 0.2;

/// What colours with nothing in common weigh, against a sighting at the edge of the gate.
constexpr double kColourWeight = 1.0;

/// How much of each sighting's colours the target's take on, as the light on it changes.
constexpr float kColourGain = 0.1F;

/// For a target lost, the distance from where it was that weighs as colours with nothing in common, m.
constexpr double kFarFromLost = 5.0;

}  // namespace

TargetTracker::TargetTracker(TargetTrackerParams params, std::optional<Eigen::Vector2d> start)
  : params_(params)
  , start_(std::move(start))
{}

std::optional<double>
TargetTracker::misfit(const Sighting& sighting, double since_s, const Eigen::Vector2d& viewer) const
{
    if (!at_)
    {
        return (sighting.at - start_.value_or(viewer)).norm();
    }
    const double unlike = colour_ && sighting.colour ?
                              kColourWeight * (1.0 - colourLikeness(*colour_, *sighting.colour)) :
                              0.0;
    if (since_s > params_.lost_s)
    {
        return ((sighting.at - *at_).norm() / kFarFromLost) + unlike;
    }
    const double off  = (sighting.at - (*at_ + (since_s * velocity_))).norm();
    const double gate = params_.gate_m + (params_.top_speed * since_s);
    return off <= gate ? std::optional((off / gate) + unlike) : std::nullopt;
}

std::optional<std::size_t>
TargetTracker::take(double stamp_s, std::span<const Sighting> shown, const Eigen::Vector2d& viewer)
{
    if (at_ && stamp_s <= seen_s_)
    {
        return std::nullopt;
    }
    std::optional<std::size_t> best;
    double                     least = 0.0;
    for (std::size_t slot = 0; slot < shown.size(); ++slot)
    {
        const auto off = misfit(shown[slot], stamp_s - seen_s_, viewer);
        if (off && (!best || *off < least))
        {
            best  = slot;
            least = *off;
        }
    }
    if (best)
    {
        moveTo(stamp_s, shown[*best]);
    }
    return best;
}

void TargetTracker::moveTo(double stamp_s, const Sighting& sighting)
{
    const double since_s = stamp_s - seen_s_;
    if (!at_ || since_s > params_.lost_s)
    {
        at_       = sighting.at;
        velocity_ = Eigen::Vector2d::Zero();
    }
    else
    {
        const Eigen::Vector2d expected = *at_ + (since_s * velocity_);
        const Eigen::Vector2d off      = sighting.at - expected;
        at_ = expected + (std::min(1.0, kPlaceGain + (kPlaceGainPerS * since_s)) * off);
        velocity_ += (kSpeedGain / std::max(since_s, kLeastStep)) * off;
        if (const double speed = velocity_.norm(); speed > params_.top_speed)
        {
            velocity_ *= params_.top_speed / speed;
        }
    }
    if (sighting.colour && colour_)
    {
        std::ranges::transform(
            *colour_,
            *sighting.colour,
            colour_->begin(),
            [](float kept, float now) { return kept + (kColourGain * (now - kept)); });
    }
    else if (sighting.colour)
    {
        colour_ = sighting.colour;
    }
    seen_s_ = stamp_s;
}

}  // namespace canopy
