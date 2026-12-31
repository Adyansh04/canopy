/**
 * @file test_move_matching.cpp
 * @brief Who went where: alone, in pairs, in doubt, and checked against trying every story.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <random>
#include <set>
#include <vector>

#include "canopy/objects/move_matching.hpp"

namespace canopy
{
namespace
{

using ::testing::ElementsAre;
using ::testing::IsEmpty;

constexpr double kMargin = 1.0;

TEST(MoveMatching, WhereNothingIsMissingNothingIsFound)
{
    EXPECT_THAT(weighMoves(0, 0, {}, kMargin), IsEmpty());
    const auto verdicts = weighMoves(0, 2, {}, kMargin);
    ASSERT_EQ(verdicts.size(), 2U);
    EXPECT_FALSE(verdicts[0].is);
    EXPECT_THAT(verdicts[0].may_be, IsEmpty());
}

TEST(MoveMatching, ALoneOneIsTheMissingOneUnlessNothingSpeaksForIt)
{
    EXPECT_EQ(weighMoves(1, 1, std::vector<MovePair>{ { 0, 0, 7.0 } }, kMargin)[0].is, 0U);
    EXPECT_FALSE(weighMoves(1, 1, std::vector<MovePair>{ { 0, 0, -2.0 } }, kMargin)[0].is);
    // Hardly more than nothing speaks for it: it may be, or not.
    const auto doubt = weighMoves(1, 1, std::vector<MovePair>{ { 0, 0, 0.5 } }, kMargin)[0];
    EXPECT_FALSE(doubt.is);
    EXPECT_THAT(doubt.may_be, ElementsAre(0U));
}

TEST(MoveMatching, TwoAreWeighedTogetherNotTheNearestFirst)
{
    // Missing 0 is 0.7 m from new 1 and missing 1 is 1.4 m; but 0 is all that new 0 can be.
    const std::vector<MovePair> pairs{ { 0, 0, 8.0 }, { 0, 1, 9.3 }, { 1, 1, 8.6 } };
    const auto                  verdicts = weighMoves(2, 2, pairs, kMargin);
    EXPECT_EQ(verdicts[0].is, 0U);
    EXPECT_EQ(verdicts[1].is, 1U);
}

TEST(MoveMatching, TwinsThatMayHaveChangedPlacesAreOneOfTwo)
{
    const std::vector<MovePair> pairs{ { 0, 0, 8.0 }, { 0, 1, 6.8 }, { 1, 0, 9.3 }, { 1, 1, 8.5 } };
    const auto                  verdicts = weighMoves(2, 2, pairs, kMargin);
    EXPECT_FALSE(verdicts[0].is);
    EXPECT_THAT(verdicts[0].may_be, ElementsAre(0U, 1U));
    EXPECT_THAT(verdicts[1].may_be, ElementsAre(1U, 0U));
    // A smaller margin settles it.
    EXPECT_EQ(weighMoves(2, 2, pairs, 0.2)[0].is, 0U);
}

TEST(MoveMatching, OneOfThreeNewOnesIsTheMissingOne)
{
    const std::vector<MovePair> pairs{ { 0, 0, 5.0 }, { 0, 1, 8.0 }, { 0, 2, 6.5 } };
    const auto                  verdicts = weighMoves(1, 3, pairs, kMargin);
    EXPECT_EQ(verdicts[1].is, 0U);
    for (const std::size_t other : { 0U, 2U })
    {
        EXPECT_FALSE(verdicts[other].is);
        EXPECT_THAT(verdicts[other].may_be, IsEmpty());
    }
}

/// The best worth with new thing @p on given to missing @p to, or to none, by trying every story.
double bruteForce(
    const std::vector<std::vector<double>>& worth, std::size_t on, std::optional<std::size_t> to)
{
    std::set<std::size_t>              taken;
    std::function<double(std::size_t)> best = [&](std::size_t found) -> double {
        if (found == worth[0].size())
        {
            return 0.0;
        }
        double most = found == on && to ? -1e9 : best(found + 1);
        for (std::size_t gone = 0; gone < worth.size(); ++gone)
        {
            const bool allowed = found != on || to == gone;
            if (allowed && worth[gone][found] > 0.0 && taken.insert(gone).second)
            {
                most = std::max(most, worth[gone][found] + best(found + 1));
                taken.erase(gone);
            }
        }
        return most;
    };
    return best(0);
}

TEST(MoveMatching, AgreesWithTryingEveryStory)
{
    std::mt19937                           random(7);
    std::uniform_real_distribution<double> metres(-3.0, 10.0);
    for (int round = 0; round < 200; ++round)
    {
        const std::size_t                gone  = 1 + (random() % 4);
        const std::size_t                found = 1 + (random() % 4);
        std::vector<std::vector<double>> worth(gone, std::vector<double>(found));
        std::vector<MovePair>            pairs;
        for (std::size_t g = 0; g < gone; ++g)
        {
            for (std::size_t f = 0; f < found; ++f)
            {
                worth[g][f] = metres(random);
                pairs.push_back({ g, f, worth[g][f] });
            }
        }
        const auto            verdicts = weighMoves(gone, found, pairs, kMargin);
        std::set<std::size_t> given;
        for (std::size_t f = 0; f < found; ++f)
        {
            std::vector<double> stories{ bruteForce(worth, f, std::nullopt) };
            for (std::size_t g = 0; g < gone; ++g)
            {
                stories.push_back(bruteForce(worth, f, g));
            }
            const auto best = std::ranges::max_element(stories);
            double     next = -1e9;
            for (auto story = stories.begin(); story != stories.end(); ++story)
            {
                next = story == best ? next : std::max(next, *story);
            }
            const auto one = static_cast<std::size_t>(best - stories.begin());
            if (one > 0 && *best - next >= kMargin)
            {
                EXPECT_EQ(verdicts[f].is, one - 1) << "round " << round;
                EXPECT_TRUE(given.insert(one - 1).second);
            }
            else
            {
                EXPECT_FALSE(verdicts[f].is) << "round " << round;
                EXPECT_EQ(verdicts[f].may_be.empty(), one == 0) << "round " << round;
            }
        }
    }
}

}  // namespace
}  // namespace canopy
