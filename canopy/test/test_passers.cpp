/**
 * @file test_passers.cpp
 * @brief Those passing keep one id from frame to frame, and are soon forgotten.
 */

#include <gmock/gmock.h>

#include <Eigen/Core>
#include <vector>

#include "canopy/objects/passers.hpp"

namespace canopy
{
namespace
{

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

const Eigen::Vector2d kViewer = Eigen::Vector2d::Zero();

Passers passers() { return { TargetTrackerParams{}, 5.0 }; }

Sighting at(double x, double y) { return { .at = { x, y }, .colour = std::nullopt }; }

std::vector<std::uint32_t> ids(const Passers& passing)
{
    std::vector<std::uint32_t> out;
    for (const Passer& passer : passing.seen())
    {
        out.push_back(passer.id);
    }
    return out;
}

TEST(Passers, SomebodyWalkingKeepsTheirIdAndHasASpeed)
{
    Passers passing = passers();
    for (int n = 0; n < 20; ++n)
    {
        passing.take(0.2 * n, "person", 0, { at(2.0 + (0.2 * n), 1.0) }, kViewer);
    }
    ASSERT_THAT(ids(passing), ElementsAre(1U));
    const TargetTracker& tracker = passing.seen().front().tracker;
    EXPECT_NEAR(tracker.at()->x(), 5.8, 0.1);
    EXPECT_NEAR(tracker.velocity().x(), 1.0, 0.15);
}

TEST(Passers, TwoBesideEachOtherAreTwoAndStayTwo)
{
    Passers passing = passers();
    for (int n = 0; n < 10; ++n)
    {
        passing.take(0.2 * n, "person", 0, { at(2.0, 0.1 * n), at(2.5, 0.1 * n) }, kViewer);
    }
    EXPECT_THAT(ids(passing), ElementsAre(1U, 2U));
}

TEST(Passers, SomebodyWhoComesUpToAnotherIsCounted)
{
    Passers passing = passers();
    passing.take(0.0, "person", 0, { at(2.0, 1.0) }, kViewer);
    passing.take(0.2, "person", 0, { at(2.0, 1.0), at(2.4, 1.0) }, kViewer);
    EXPECT_EQ(ids(passing).size(), 2U);
    // The same moment through another camera shows nobody new.
    passing.take(0.2, "person", 0, { at(2.0, 1.0), at(2.4, 1.0) }, kViewer);
    EXPECT_EQ(ids(passing).size(), 2U);
}

TEST(Passers, AFrameThatComesLateMakesNobodyNew)
{
    Passers passing = passers();
    passing.take(1.0, "person", 0, { at(2.0, 0.0) }, kViewer);
    // Another camera's, of the same moment, and one of a moment before.
    passing.take(1.0, "person", 1, { at(2.1, 0.0) }, kViewer);
    passing.take(0.8, "person", 1, { at(1.9, 0.0) }, kViewer);
    EXPECT_THAT(passing.seen(), SizeIs(1));
    // Somebody else in such a frame is somebody.
    passing.take(0.8, "person", 1, { at(4.0, 0.0) }, kViewer);
    EXPECT_THAT(passing.seen(), SizeIs(2));
}

TEST(Passers, KindsAreKeptApart)
{
    Passers passing = passers();
    passing.take(1.0, "person", 0, { at(2.0, 0.0) }, kViewer);
    passing.take(1.2, "dog", 0, { at(2.1, 0.0) }, kViewer);
    EXPECT_THAT(ids(passing), ElementsAre(1U, 2U));
}

TEST(Passers, OneNotSeenForAWhileIsForgottenAndComesBackAsAnother)
{
    Passers passing = passers();
    passing.take(1.0, "person", 0, { at(2.0, 0.0) }, kViewer);
    EXPECT_FALSE(passing.forget(6.0));
    EXPECT_TRUE(passing.forget(6.1));
    EXPECT_THAT(passing.seen(), IsEmpty());
    passing.take(7.0, "person", 0, { at(2.0, 0.0) }, kViewer);
    EXPECT_THAT(ids(passing), ElementsAre(2U));
}

}  // namespace
}  // namespace canopy
