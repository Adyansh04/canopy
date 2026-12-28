/**
 * @file test_frame_alignment.cpp
 * @brief A pose that is off told apart from things that were moved.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <utility>
#include <vector>

#include "canopy/objects/frame_alignment.hpp"

namespace canopy
{
namespace
{

/// Six things on the floor and two tables, as a pose off by @p shift sees them.
std::vector<SeenAndMapped> seenWith(const Eigen::Isometry2d& shift)
{
    const std::vector<std::pair<Eigen::Vector2d, int>> places{
        { { 2.0, 1.0 }, 1 },  { { 2.4, 1.2 }, 1 }, { { 2.2, 0.8 }, 1 },
        { { 3.5, -0.5 }, 2 }, { { 1.0, 2.5 }, 3 }, { { 3.0, 2.0 }, 4 }
    };
    std::vector<SeenAndMapped> things;
    things.reserve(places.size());
    for (const auto& [place, base] : places)
    {
        things.push_back({ .seen = shift * place, .mapped = place, .base = base });
    }
    return things;
}

Eigen::Isometry2d stepAndTurn(double x, double y, double turn)
{
    // About the middle of the things, as a robot among them turns.
    const Eigen::Vector2d about(2.3, 1.2);
    return Eigen::Translation2d(about + Eigen::Vector2d(x, y)) * Eigen::Rotation2Dd(turn) *
           Eigen::Translation2d(-about);
}

TEST(FrameAlignment, APoseThatIsOffIsPutRight)
{
    const Eigen::Isometry2d off    = stepAndTurn(0.25, -0.2, 0.07);
    const auto              things = seenWith(off);
    const auto              shift  = sharedShift(things, {});
    ASSERT_TRUE(shift);
    for (const SeenAndMapped& thing : things)
    {
        EXPECT_LT((*shift * thing.seen - thing.mapped).norm(), 0.03);
    }
}

TEST(FrameAlignment, ThingsCloseTogetherClaimLittleOfATurn)
{
    // A few centimetres of noise on three things within a step of each other.
    std::vector<SeenAndMapped> things{ { { 0.0, 0.0 }, { 0.3, 0.05 }, 1 },
                                       { { 0.4, 0.0 }, { 0.7, 0.0 }, 2 },
                                       { { 0.2, 0.3 }, { 0.5, 0.3 }, 3 } };
    const auto                 shift = sharedShift(things, {});
    ASSERT_TRUE(shift);
    EXPECT_LT(std::abs(Eigen::Rotation2Dd(shift->linear()).smallestAngle()), 0.03);
}

TEST(FrameAlignment, OneThingMovedMeanwhileDoesNotSpoilIt)
{
    auto things = seenWith(stepAndTurn(0.25, -0.2, 0.07));
    things[4].seen += Eigen::Vector2d(0.5, 0.0);
    EXPECT_TRUE(sharedShift(things, {}));
    // With the pose right, it is that thing alone that has moved.
    things = seenWith(Eigen::Isometry2d::Identity());
    things[4].seen += Eigen::Vector2d(0.5, 0.0);
    EXPECT_FALSE(sharedShift(things, {}));
}

TEST(FrameAlignment, ATableMovedWithAllThatStandsOnItIsNoDrift)
{
    auto things = seenWith(Eigen::Isometry2d::Identity());
    for (SeenAndMapped& thing : things)
    {
        thing.seen += thing.base == 1 ? Eigen::Vector2d(0.4, 0.0) : Eigen::Vector2d::Zero();
    }
    EXPECT_FALSE(sharedShift(things, {}));
    // Nor when the picture shows nothing else.
    things.resize(3);
    EXPECT_FALSE(sharedShift(things, {}));
}

TEST(FrameAlignment, NoiseAndLeapsAreLeftAlone)
{
    EXPECT_FALSE(sharedShift(seenWith(Eigen::Isometry2d::Identity()), {}));
    EXPECT_FALSE(sharedShift(seenWith(stepAndTurn(0.02, 0.01, 0.0)), {}));
    EXPECT_FALSE(sharedShift(seenWith(stepAndTurn(1.5, 0.0, 0.0)), {}));
    EXPECT_FALSE(sharedShift(seenWith(stepAndTurn(0.0, 0.0, 0.5)), {}));
    EXPECT_FALSE(sharedShift({}, {}));
}

}  // namespace
}  // namespace canopy
