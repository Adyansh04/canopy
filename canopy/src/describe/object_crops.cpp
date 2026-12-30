/**
 * @file object_crops.cpp
 * @brief The pictures a describer names an object from: its best view, and its other sides.
 */

#include "canopy/describe/object_crops.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace canopy
{

namespace
{

// A crop this much better than the one kept of its side is worth encoding.
constexpr double kBetter = 1.3;

/// Whether views from @p a and @p b show the same side. One from nobody knows where stands for all
/// of them: its object was described in an earlier session, and only a better view asks again.
[[nodiscard]] bool sameSide(double a, double b)
{
    return std::isnan(a) || std::isnan(b) ||
           std::abs(std::remainder(a - b, 2.0 * std::numbers::pi)) < ObjectCrops::kOtherSide;
}

}  // namespace

bool ObjectCrops::wants(int id, double score, double bearing) const
{
    const std::span<const ObjectCrop> kept = of(id);
    const auto shown = std::ranges::find_if(kept, [&](const ObjectCrop& crop) {
        return sameSide(crop.bearing, bearing);
    });
    if (shown != kept.end())
    {
        return score > kBetter * shown->score;
    }
    return kept.size() < kMostSides || score > kBetter * kept.back().score;
}

bool ObjectCrops::keep(int id, ObjectCrop crop)
{
    std::vector<ObjectCrop>& kept = crops_[id];
    const auto               same = [&crop](const ObjectCrop& other) {
        return sameSide(other.bearing, crop.bearing);
    };
    const bool new_side = std::ranges::none_of(kept, same);
    if (std::ranges::any_of(kept, [&](const ObjectCrop& other) {
            return same(other) && other.score > crop.score;
        }))
    {
        return false;
    }
    std::erase_if(kept, same);
    const auto at   = std::ranges::find_if(kept, [&crop](const ObjectCrop& other) {
        return other.score <= crop.score;
    });
    const auto rank = static_cast<std::size_t>(at - kept.begin());
    kept.insert(at, std::move(crop));
    kept.resize(std::min(kept.size(), kMostSides));
    return rank == 0 || (new_side && rank < kMostSides);
}

std::span<const ObjectCrop> ObjectCrops::of(int id) const
{
    const auto found = crops_.find(id);
    return found == crops_.end() ? std::span<const ObjectCrop>{} :
                                   std::span<const ObjectCrop>{ found->second };
}

void ObjectCrops::move(int from, int to)
{
    if (auto crops = crops_.extract(from))
    {
        crops.key() = to;
        crops_.insert(std::move(crops));
    }
}

Crops ObjectCrops::best() const
{
    Crops best;
    for (const auto& [id, crops] : crops_)
    {
        best.emplace(id, crops.front().jpeg);
    }
    return best;
}

}  // namespace canopy
