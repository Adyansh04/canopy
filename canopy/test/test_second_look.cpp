/**
 * @file test_second_look.cpp
 * @brief Which glimpses a second look shares a stop with, and which have had their look.
 */

#include <gmock/gmock.h>

#include <array>
#include <numbers>

#include "canopy/planning/second_look.hpp"

namespace canopy
{
namespace
{

TEST(SecondLook, GroupsGlimpsesSeenFromTheSpotAndSplitsHeadingsByDirection)
{
    const Eigen::Vector2d        spot(1.0, 1.0);
    const std::array<Glimpse, 4> glimpses{ {
        { .id = 1, .seen_from = { 1.0, 1.0 }, .box_centre = { 3.0, 1.0 } },
        { .id = 2, .seen_from = { 1.1, 1.0 }, .box_centre = { 3.0, 1.1 } },  // The same way.
        { .id = 3, .seen_from = { 1.0, 0.9 }, .box_centre = { 1.0, 3.0 } },  // A quarter turn.
        { .id = 4, .seen_from = { 2.0, 1.0 }, .box_centre = { 4.0, 1.0 } },  // Another stop.
    } };
    const GlimpseGroup           group = groupGlimpses(glimpses, spot, SecondLookLimits{});
    EXPECT_THAT(group.ids, testing::ElementsAre(1, 2, 3));
    ASSERT_EQ(group.headings_rad.size(), 2U);
    EXPECT_NEAR(group.headings_rad[0], 0.0, 1e-9);
    EXPECT_NEAR(group.headings_rad[1], std::numbers::pi / 2.0, 1e-9);
}

TEST(SecondLook, TakesTheLimitsFromItsParameters)
{
    const std::array<Glimpse, 1> glimpses{ { { .id = 1, .seen_from = { 1.5, 1.0 } } } };
    EXPECT_TRUE(groupGlimpses(glimpses, { 1.0, 1.0 }, SecondLookLimits{}).ids.empty());
    EXPECT_EQ(groupGlimpses(glimpses, { 1.0, 1.0 }, { .same_spot_m = 0.6 }).ids.size(), 1U);
}

TEST(SecondLook, ReleasesTheGlimpsesOfAStopThatWasNotReached)
{
    LookLedger               ledger;
    const std::array<int, 2> ids{ 4, 7 };
    ledger.claim(11, ids);
    EXPECT_TRUE(ledger.contains(4));
    ledger.settle(11, false);
    EXPECT_FALSE(ledger.contains(4));
    EXPECT_FALSE(ledger.contains(7));
}

TEST(SecondLook, KeepsTheGlimpsesOfAStopThatWasReached)
{
    LookLedger               ledger;
    const std::array<int, 1> ids{ 4 };
    ledger.claim(11, ids);
    ledger.settle(11, true);
    EXPECT_TRUE(ledger.contains(4));
    ledger.settle(11, false);  // A late duplicate report releases nothing.
    EXPECT_TRUE(ledger.contains(4));
}

TEST(SecondLook, AnotherStopsReportLeavesTheClaimAlone)
{
    LookLedger               ledger;
    const std::array<int, 1> ids{ 4 };
    ledger.claim(11, ids);
    ledger.settle(12, false);
    EXPECT_TRUE(ledger.contains(4));
}

}  // namespace
}  // namespace canopy
