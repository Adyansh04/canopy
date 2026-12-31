/**
 * @file test_expected_place.cpp
 * @brief Where an object that is not where the map has it may be: shares, looks, time and repeats.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "canopy/objects/expected_place.hpp"

namespace canopy
{
namespace
{

constexpr double kNow = 1.0e6;

/// Where the object of these tests was last seen: away from every place it is expected at.
const Footprint kOwn{ { -5.0, -5.0 }, { 0.1, 0.1 }, 0.0 };

ExpectedPlace stoodAt(double x, double y, int times = 1)
{
    ExpectedPlace place;
    place.why        = ExpectedPlace::Why::kStoodHere;
    place.box.centre = { x, y };
    place.box.size   = { 0.1, 0.1 };
    place.times      = times;
    place.since      = kNow;
    return place;
}

ExpectedPlace toldIn(const std::string& room)
{
    ExpectedPlace place;
    place.why   = ExpectedPlace::Why::kTold;
    place.room  = room;
    place.since = kNow;
    return place;
}

double shareOf(const std::vector<LikelyPlace>& likely, const ExpectedPlace& place)
{
    for (const LikelyPlace& at : likely)
    {
        if (at.place == &place)
        {
            return at.share;
        }
    }
    return -1.0;
}

TEST(ExpectedPlaces, AnObjectThatIsWhereItWasSeenIsExpectedNowhereElse)
{
    const std::vector<ExpectedPlace> places{ stoodAt(1.0, 1.0, 5), toldIn("R2") };
    for (const LikelyPlace& at : likelyPlaces(places, kOwn, 1.0, kNow, {}))
    {
        EXPECT_DOUBLE_EQ(at.share, 0.0);
    }
}

TEST(ExpectedPlaces, TheUsualPlaceComesFirstAndAWordBeforeOneStay)
{
    const std::vector<ExpectedPlace> places{ stoodAt(1.0, 1.0), toldIn("R2"), stoodAt(4.0, 1.0, 6) };
    const auto likely = likelyPlaces(places, kOwn, 0.0, kNow, {});
    ASSERT_EQ(likely.size(), 3U);
    EXPECT_EQ(likely[0].place, &places[2]);
    EXPECT_EQ(likely[1].place, &places[1]);
    EXPECT_EQ(likely[2].place, places.data());
    // 6 stays, a word worth 3, 1 stay, and the rest of the building as 1.
    EXPECT_NEAR(likely[0].share, 6.0 / 11.0, 1e-9);
    double all = 0.0;
    for (const LikelyPlace& at : likely)
    {
        all += at.share;
    }
    EXPECT_LT(all, 1.0) << "it may be anywhere else, too";
}

TEST(ExpectedPlaces, AnEmptyLookTakesAPlacesShareAndTimeGivesItBack)
{
    std::vector<ExpectedPlace> places{ stoodAt(1.0, 1.0), stoodAt(4.0, 1.0) };
    const ExpectationParams    params;
    const double before  = shareOf(likelyPlaces(places, kOwn, 0.0, kNow, params), places[0]);
    places[0].last_empty = kNow;
    EXPECT_NEAR(shareOf(likelyPlaces(places, kOwn, 0.0, kNow, params), places[0]), 0.0, 1e-9);
    const double later =
        shareOf(likelyPlaces(places, kOwn, 0.0, kNow + params.return_s, params), places[0]);
    EXPECT_GT(later, 0.5 * before);
    EXPECT_LT(later, before);
    EXPECT_NEAR(
        shareOf(likelyPlaces(places, kOwn, 0.0, kNow + (20.0 * params.return_s), params), places[0]),
        before,
        1e-6);
}

TEST(ExpectedPlaces, AGuessIsTheObjectsOwnPlaceAndNoOther)
{
    std::vector<ExpectedPlace> places{ stoodAt(1.0, 1.0) };
    places[0].why = ExpectedPlace::Why::kRodeAlong;
    EXPECT_TRUE(places[0].isGuess());
    EXPECT_TRUE(likelyPlaces(places, kOwn, 0.2, kNow, {}).empty());

    // The next guess takes its place: an object is in one place.
    ExpectedPlace put = stoodAt(4.0, 1.0);
    put.why           = ExpectedPlace::Why::kPutDown;
    expectAt(places, put, {});
    ASSERT_EQ(places.size(), 1U);
    EXPECT_EQ(places[0].why, ExpectedPlace::Why::kPutDown);
    EXPECT_EQ(places[0].times, 1);
}

TEST(ExpectedPlaces, TheUsualPlaceItStandsAtIsNoOtherPlace)
{
    const std::vector<ExpectedPlace> places{ stoodAt(1.0, 1.0, 5), stoodAt(4.0, 1.0) };
    const auto likely = likelyPlaces(places, { { 1.1, 1.0 }, { 0.1, 0.1 }, 0.0 }, 0.0, kNow, {});
    ASSERT_EQ(likely.size(), 1U);
    EXPECT_EQ(likely[0].place, &places[1]);
}

TEST(ExpectedPlaces, ARepeatedPlaceIsCountedAndNoLongerEmpty)
{
    std::vector<ExpectedPlace> places;
    expectAt(places, stoodAt(1.0, 1.0), {});
    places[0].last_empty = kNow - 10.0;
    expectAt(places, stoodAt(1.3, 1.0), {});
    ASSERT_EQ(places.size(), 1U);
    EXPECT_EQ(places[0].times, 2);
    EXPECT_DOUBLE_EQ(places[0].box.centre.x(), 1.3);
    EXPECT_LT(places[0].last_empty, 0.0);
    expectAt(places, stoodAt(2.0, 1.0), {});
    EXPECT_EQ(places.size(), 2U);
    expectAt(places, toldIn("R2"), {});
    expectAt(places, toldIn("R2"), {});
    expectAt(places, toldIn("R3"), {});
    EXPECT_EQ(places.size(), 4U);
}

TEST(ExpectedPlaces, TheLeastLikelyGoesWhenThereAreTooManyNeverTheNewest)
{
    const ExpectationParams    params{ .max_places = 3 };
    std::vector<ExpectedPlace> places{ stoodAt(1.0, 1.0, 4),
                                       stoodAt(3.0, 1.0, 2),
                                       stoodAt(5.0, 1.0) };
    expectAt(places, stoodAt(7.0, 1.0), params);
    ASSERT_EQ(places.size(), 3U);
    EXPECT_DOUBLE_EQ(places[2].box.centre.x(), 7.0);
    EXPECT_DOUBLE_EQ(places[1].box.centre.x(), 3.0) << "two stays outweigh one";
}

TEST(ExpectedPlaces, NamesRoundTrip)
{
    for (const auto why : { ExpectedPlace::Why::kPutDown,
                            ExpectedPlace::Why::kRodeAlong,
                            ExpectedPlace::Why::kStoodHere,
                            ExpectedPlace::Why::kTold,
                            ExpectedPlace::Why::kSeenThen })
    {
        EXPECT_EQ(whyNamed(whyName(why)), why);
    }
    EXPECT_FALSE(whyNamed("guessed").has_value());
}

}  // namespace
}  // namespace canopy
