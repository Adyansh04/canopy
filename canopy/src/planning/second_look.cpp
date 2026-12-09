/**
 * @file second_look.cpp
 * @brief Second looks at glimpsed objects.
 */

#include "canopy/planning/second_look.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace canopy
{

GlimpseGroup groupGlimpses(
    std::span<const Glimpse> glimpses, const Eigen::Vector2d& spot, const SecondLookLimits& limits)
{
    GlimpseGroup group;
    for (const Glimpse& glimpse : glimpses)
    {
        if ((glimpse.seen_from - spot).norm() > limits.same_spot_m)
        {
            continue;
        }
        group.ids.push_back(glimpse.id);
        const Eigen::Vector2d to      = glimpse.box_centre - spot;
        const double          heading = std::atan2(to.y(), to.x());
        if (std::ranges::none_of(group.headings_rad, [&](double other) {
                return std::abs(std::remainder(heading - other, 2.0 * std::numbers::pi)) <
                       limits.same_heading_rad;
            }))
        {
            group.headings_rad.push_back(heading);
        }
    }
    return group;
}

void LookLedger::claim(std::uint32_t viewpoint, std::span<const int> ids)
{
    looked_.insert(ids.begin(), ids.end());
    by_viewpoint_[viewpoint].assign(ids.begin(), ids.end());
}

void LookLedger::settle(std::uint32_t viewpoint, bool reached)
{
    const auto found = by_viewpoint_.find(viewpoint);
    if (found == by_viewpoint_.end())
    {
        return;
    }
    if (!reached)
    {
        for (const int id : found->second)
        {
            looked_.erase(id);
        }
    }
    by_viewpoint_.erase(found);
}

void LookLedger::clear()
{
    looked_.clear();
    by_viewpoint_.clear();
}

}  // namespace canopy
