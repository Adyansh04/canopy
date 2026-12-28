#ifndef CANOPY__OBJECTS__EXPECTED_PLACE_HPP_
#define CANOPY__OBJECTS__EXPECTED_PLACE_HPP_

/**
 * @file expected_place.hpp
 * @brief Places an object may be at that no camera has shown it at since: where a hand put it down,
 *        where what it stood on was moved to, where it stood before, where a person said it is.
 */

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{

struct ExpectedPlace
{
    enum class Why : std::uint8_t
    {
        kPutDown,    ///< A robot's hand let go of it there.
        kRodeAlong,  ///< What it stood on was moved there.
        kStoodHere,  ///< It stood there before it was moved.
        kTold,       ///< A person said so.
        kSeenThen,   ///< An old picture shows it there.
    };

    Why       why     = Why::kStoodHere;
    int       support = 0;  ///< Id of the object it would stand on there, 0 for none known.
    int       times   = 1;  ///< How often it has stood there.
    Footprint box;          ///< Where it would stand, map frame: a support's whole top when that is
                            ///< all that is known, of no size when only `room` is.
    double z_min = 0.0;     ///< And between which heights, m.
    double z_max = 0.0;
    /// Where that stood when this place was worked out, for kRodeAlong: seen in part at first, a
    /// table turns out to stand a little elsewhere, and what rode along with it does too.
    std::optional<Eigen::Vector2d> support_at = std::nullopt;
    std::string                    room;  ///< The room's id, when nobody said where in it.
    double since = 0.0;  ///< When the reason came about, or it was last seen there, s.
    /// When a look last found the place empty, s.
    double      last_empty = -std::numeric_limits<double>::infinity();
    std::string detail;  ///< The robot that put it down, who said so, or the picture's id.

    /// Whether the object is taken to be there now, its own geometry moved there on this word
    /// alone. The other reasons name places to look at while it stays where it was last seen.
    [[nodiscard]] bool isGuess() const { return why == Why::kPutDown || why == Why::kRodeAlong; }

    friend bool operator==(const ExpectedPlace&, const ExpectedPlace&) = default;
};

/// "put_down", "rode_along", "stood_here", "told", "seen_then".
[[nodiscard]] std::string_view whyName(ExpectedPlace::Why why);

/// The reason a name names, for loading.
[[nodiscard]] std::optional<ExpectedPlace::Why> whyNamed(std::string_view name);

struct ExpectationParams
{
    /// An object is looked for this far around a place it is expected at, m; what is taken for
    /// something else, half as far around where a hand put it down.
    double reach_m = 0.5;
    /// The belief in an object where a robot put it down or it rode along to, until a camera has
    /// seen it there.
    double belief = 0.6;
    /// What a person's word weighs against one earlier stay at a place. The rest of the building
    /// together weighs as much as one stay.
    double told_weight = 3.0;
    /// The same for a picture from before.
    double seen_weight = 2.0;
    /// The most an object is believed where it was last seen once a person says it is elsewhere.
    double doubted = 0.1;
    /// A place found empty is as likely as before again after about this long, s: things are put
    /// back.
    double return_s = 14400.0;
    /// Places kept per object; the least likely goes first.
    int max_places = 5;
};

/// Something no object on the map is called, with the places it may be at: a person said so, or an
/// old picture shows it.
struct ToldThing
{
    std::string                words;
    std::vector<ExpectedPlace> places;

    friend bool operator==(const ToldThing&, const ToldThing&) = default;
};

/// A place and how likely the object is there now, 0 to 1.
struct LikelyPlace
{
    const ExpectedPlace* place = nullptr;
    double               share = 0.0;
};

/**
 * @brief Where an object may be if it is not where the map has it, likeliest first.
 * @details What is left of the belief in its own place is shared between these by how often it
 * stood there, or by a person's word, and the rest of the building. A look that found one empty
 * takes its share away, and time gives it back.
 *
 * @param places Its expected places. A guess is its own place, and is left out, as is one it stood
 *               at before within reach_m of @p own.
 * @param own    Where the map has it.
 * @param belief The belief, 0 to 1, that it is there.
 * @param now    The time, s.
 */
[[nodiscard]] std::vector<LikelyPlace> likelyPlaces(
    const std::vector<ExpectedPlace>& places, const Footprint& own, double belief, double now,
    const ExpectationParams& params);

/**
 * @brief Adds a place, or strengthens the one it repeats.
 * @details A guess replaces the one before it: an object is in one place. Another place of the same
 * reason within reach_m, or of the same room, is the same place: it is counted once more, takes the
 * new geometry and is no longer known to be empty. Past max_places the least likely goes.
 */
void expectAt(
    std::vector<ExpectedPlace>& places, ExpectedPlace place, const ExpectationParams& params);

/// Drops what a sighting of the object at @p seen_s settles: a guess, and what a person had said or
/// a picture shown before it. Where it has stood stays.
void settlePlaces(std::vector<ExpectedPlace>& places, double seen_s);

}  // namespace canopy

#endif  // CANOPY__OBJECTS__EXPECTED_PLACE_HPP_
