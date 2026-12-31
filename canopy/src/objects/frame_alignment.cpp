/**
 * @file frame_alignment.cpp
 * @brief Finding the step and turn most things of a frame agree on.
 */

#include "canopy/objects/frame_alignment.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace canopy
{
namespace
{

/// Two things nearer each other than this say little about a turn, m.
constexpr double kLeastApartM = 0.4;

/// How well a thing's middle is known, m, and how far a pose is commonly turned, rad: their ratio
/// says how much of a turn things close together may claim.
constexpr double kMiddleNoiseM = 0.05;
constexpr double kCommonTurn   = 0.06;

struct Agreement
{
    std::vector<std::size_t> things;
    std::size_t              bases = 0;
    double                   off   = 0.0;  // The squares of how far each is off, summed, m^2.

    [[nodiscard]] bool betterThan(const Agreement& other) const
    {
        return things.size() != other.things.size() ? things.size() > other.things.size() :
                                                      off < other.off;
    }
};

Agreement
agreementOn(const Eigen::Isometry2d& shift, std::span<const SeenAndMapped> things, double agree_m)
{
    Agreement     agreement;
    std::set<int> bases;
    for (std::size_t at = 0; at < things.size(); ++at)
    {
        const double off = (shift * things[at].seen - things[at].mapped).norm();
        if (off <= agree_m)
        {
            agreement.things.push_back(at);
            agreement.off += off * off;
            bases.insert(things[at].base);
        }
    }
    agreement.bases = bases.size();
    return agreement;
}

/// The step and turn that take the things' seen places closest to their mapped ones.
Eigen::Isometry2d
fitted(std::span<const SeenAndMapped> things, const std::vector<std::size_t>& which)
{
    Eigen::Vector2d seen   = Eigen::Vector2d::Zero();
    Eigen::Vector2d mapped = Eigen::Vector2d::Zero();
    for (const std::size_t at : which)
    {
        seen += things[at].seen;
        mapped += things[at].mapped;
    }
    seen /= static_cast<double>(which.size());
    mapped /= static_cast<double>(which.size());
    // Things close together show a turn that is mostly noise, and it would swing what is far away.
    double along  = (kMiddleNoiseM / kCommonTurn) * (kMiddleNoiseM / kCommonTurn);
    double across = 0.0;
    for (const std::size_t at : which)
    {
        const Eigen::Vector2d a = things[at].seen - seen;
        const Eigen::Vector2d b = things[at].mapped - mapped;
        along += a.dot(b);
        across += (a.x() * b.y()) - (a.y() * b.x());
    }
    const Eigen::Rotation2Dd turn(std::atan2(across, along));
    return Eigen::Translation2d(mapped) * turn * Eigen::Translation2d(-seen);
}

}  // namespace

std::optional<Eigen::Isometry2d>
sharedShift(std::span<const SeenAndMapped> things, const AlignmentParams& params)
{
    if (static_cast<int>(things.size()) < params.min_things)
    {
        return std::nullopt;
    }
    std::vector<std::size_t> all(things.size());
    std::iota(all.begin(), all.end(), std::size_t{ 0 });
    const Agreement as_it_is = agreementOn(Eigen::Isometry2d::Identity(), things, params.agree_m);
    Agreement       best;
    const auto      consider = [&](const std::vector<std::size_t>& by) {
        Agreement agreement = agreementOn(fitted(things, by), things, params.agree_m);
        if (agreement.betterThan(best))
        {
            best = std::move(agreement);
        }
    };
    for (const std::size_t one : all)
    {
        consider({ one });
        for (std::size_t other = one + 1; other < things.size(); ++other)
        {
            if ((things[one].seen - things[other].seen).norm() >= kLeastApartM)
            {
                consider({ one, other });
            }
        }
    }
    if (static_cast<int>(best.things.size()) < params.min_things ||
        static_cast<int>(best.bases) < params.min_bases ||
        static_cast<double>(best.things.size()) <
            params.min_share * static_cast<double>(things.size()) ||
        best.things.size() <= as_it_is.things.size())
    {
        return std::nullopt;
    }
    const Eigen::Isometry2d shift = fitted(things, best.things);
    // How far it takes the things, not the map's origin, which may be a building away.
    Eigen::Vector2d middle = Eigen::Vector2d::Zero();
    for (const std::size_t at : best.things)
    {
        middle += things[at].seen / static_cast<double>(best.things.size());
    }
    const double step = (shift * middle - middle).norm();
    const double turn = std::abs(Eigen::Rotation2Dd(shift.linear()).smallestAngle());
    if (step > params.max_shift_m || turn > params.max_turn_rad ||
        (step < params.least_m && turn < params.least_m))
    {
        return std::nullopt;
    }
    return shift;
}

}  // namespace canopy
