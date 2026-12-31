/**
 * @file expected_place.cpp
 * @brief How likely an object is at each of the places it is expected at.
 */

#include "canopy/objects/expected_place.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace canopy
{
namespace
{

constexpr std::array<std::pair<ExpectedPlace::Why, std::string_view>, 5> kWhyNames{ {
    { ExpectedPlace::Why::kPutDown, "put_down" },
    { ExpectedPlace::Why::kRodeAlong, "rode_along" },
    { ExpectedPlace::Why::kStoodHere, "stood_here" },
    { ExpectedPlace::Why::kTold, "told" },
    { ExpectedPlace::Why::kSeenThen, "seen_then" },
} };

/// What a place weighs against the rest of the building, which weighs 1.
double weightOf(const ExpectedPlace& place, double now, const ExpectationParams& params)
{
    const double usual       = place.why == ExpectedPlace::Why::kTold ? params.told_weight :
                               place.why == ExpectedPlace::Why::kSeenThen ?
                                                                        params.seen_weight :
                                                                        static_cast<double>(place.times);
    const double since_empty = std::max(0.0, now - place.last_empty);
    return usual * (1.0 - std::exp(-since_empty / std::max(params.return_s, 1e-9)));
}

bool samePlace(const ExpectedPlace& a, const ExpectedPlace& b, double reach_m)
{
    if (a.isGuess() || b.isGuess())
    {
        return a.isGuess() && b.isGuess();
    }
    if (a.why != b.why || a.room != b.room)
    {
        return false;
    }
    return !a.room.empty() || (a.box.centre - b.box.centre).norm() <= reach_m;
}

}  // namespace

std::string_view whyName(ExpectedPlace::Why why)
{
    const auto* found = std::ranges::find(kWhyNames, why, &decltype(kWhyNames)::value_type::first);
    return found == kWhyNames.end() ? std::string_view{} : found->second;
}

std::optional<ExpectedPlace::Why> whyNamed(std::string_view name)
{
    const auto* found =
        std::ranges::find(kWhyNames, name, &decltype(kWhyNames)::value_type::second);
    return found == kWhyNames.end() ? std::nullopt : std::optional(found->first);
}

std::vector<LikelyPlace> likelyPlaces(
    const std::vector<ExpectedPlace>& places, const Footprint& own, double belief, double now,
    const ExpectationParams& params)
{
    std::vector<LikelyPlace> likely;
    likely.reserve(places.size());
    double all = 1.0;
    for (const ExpectedPlace& place : places)
    {
        const bool here =
            place.isGuess() || (place.why == ExpectedPlace::Why::kStoodHere &&
                                (place.box.centre - own.centre).norm() <= params.reach_m);
        if (!here)
        {
            likely.push_back({ .place = &place, .share = weightOf(place, now, params) });
            all += likely.back().share;
        }
    }
    const double elsewhere = 1.0 - std::clamp(belief, 0.0, 1.0);
    for (LikelyPlace& at : likely)
    {
        at.share *= elsewhere / all;
    }
    std::ranges::stable_sort(likely, std::ranges::greater{}, &LikelyPlace::share);
    return likely;
}

void expectAt(
    std::vector<ExpectedPlace>& places, ExpectedPlace place, const ExpectationParams& params)
{
    const auto known = std::ranges::find_if(places, [&](const ExpectedPlace& other) {
        return samePlace(place, other, params.reach_m);
    });
    if (known != places.end())
    {
        place.times = place.isGuess() ? 1 : place.times + known->times;
        *known      = std::move(place);
        return;
    }
    const double now = place.since;
    places.push_back(std::move(place));
    if (static_cast<int>(places.size()) > std::max(params.max_places, 1))
    {
        // The new one stays, being what is known last, and so does a guess: it is where the object
        // is taken to be.
        places.erase(std::ranges::min_element(
            places.begin(),
            places.end() - 1,
            {},
            [&](const ExpectedPlace& other) {
                return other.isGuess() ? std::numeric_limits<double>::infinity() :
                                         weightOf(other, now, params);
            }));
    }
}

void settlePlaces(std::vector<ExpectedPlace>& places, double seen_s)
{
    std::erase_if(places, [seen_s](const ExpectedPlace& place) {
        return place.isGuess() ||
               (place.why != ExpectedPlace::Why::kStoodHere && place.since <= seen_s);
    });
}

}  // namespace canopy
