/**
 * @file test_target_tracker.cpp
 * @brief A tracked thing is told from its likes, lost, and found again.
 */

#include <gtest/gtest.h>

#include <vector>

#include "canopy/objects/target_tracker.hpp"

namespace canopy
{
namespace
{

const Eigen::Vector2d kViewer(0.0, 0.0);

/// A thing all of one colour, by the bin that colour falls into.
Sighting seenAt(double x, double y, std::size_t colour = 0)
{
    ColourSignature signature{};
    signature.at(colour) = 1.0F;
    return { .at = { x, y }, .colour = signature };
}

TEST(TargetTracker, TheFirstSightingIsTheNearestToTheViewerOrToWhereItStood)
{
    const std::vector<Sighting> shown{ seenAt(4.0, 0.0), seenAt(1.5, 0.5), seenAt(3.0, -2.0) };
    EXPECT_EQ(TargetTracker({}).take(1.0, shown, kViewer), 1U);
    EXPECT_EQ(TargetTracker({}, Eigen::Vector2d(3.1, -2.0)).take(1.0, shown, kViewer), 2U);
    EXPECT_FALSE(TargetTracker({}).take(1.0, {}, kViewer));
}

TEST(TargetTracker, ItsPlaceAndSpeedFollowASteadyWalk)
{
    TargetTracker tracker({});
    for (int frame = 0; frame <= 40; ++frame)
    {
        const double t = 0.2 * frame;
        ASSERT_TRUE(tracker.take(100.0 + t, std::vector{ seenAt(1.0 + (0.5 * t), 0.0) }, kViewer));
    }
    EXPECT_NEAR(tracker.at()->x(), 5.0, 0.02);
    EXPECT_NEAR(tracker.velocity().x(), 0.5, 0.02);
    EXPECT_DOUBLE_EQ(tracker.seenAt(), 108.0);
}

TEST(TargetTracker, TwoThatCrossKeepApartByTheirWays)
{
    TargetTracker tracker({}, Eigen::Vector2d(0.0, 1.0));
    // One walks up the middle, the other down it; they pass 0.3 m from each other.
    for (int frame = 0; frame <= 50; ++frame)
    {
        const double                t = 0.1 * frame;
        const std::vector<Sighting> shown{ seenAt(5.0 - t, 1.3, 1), seenAt(t, 1.0, 0) };
        ASSERT_EQ(tracker.take(1.0 + t, shown, kViewer), 1U) << "at " << t << " s";
    }
}

TEST(TargetTracker, OneThatJumpsIsAnotherUntilTheTargetHasBeenGoneAWhile)
{
    TargetTracker tracker({ .gate_m = 0.6, .top_speed = 1.0, .lost_s = 3.0 });
    ASSERT_TRUE(tracker.take(10.0, std::vector{ seenAt(2.0, 0.0) }, kViewer));
    EXPECT_FALSE(tracker.take(10.5, std::vector{ seenAt(6.0, 0.0) }, kViewer));
    EXPECT_NEAR(tracker.at()->x(), 2.0, 1e-9);
    EXPECT_TRUE(tracker.take(13.5, std::vector{ seenAt(6.0, 0.0) }, kViewer));
    EXPECT_NEAR(tracker.at()->x(), 6.0, 1e-9);
    EXPECT_NEAR(tracker.velocity().norm(), 0.0, 1e-9);
}

TEST(TargetTracker, ALostTargetIsTakenUpByItsColours)
{
    TargetTracker tracker({});
    ASSERT_TRUE(tracker.take(1.0, std::vector{ seenAt(2.0, 0.0, 3) }, kViewer));
    // Another stands nearer to where it was.
    const std::vector<Sighting> shown{ seenAt(2.5, 0.0, 7), seenAt(5.0, 1.0, 3) };
    EXPECT_EQ(tracker.take(20.0, shown, kViewer), 1U);
}

TEST(TargetTracker, AnOlderFrameChangesNothing)
{
    TargetTracker tracker({});
    ASSERT_TRUE(tracker.take(5.0, std::vector{ seenAt(2.0, 0.0) }, kViewer));
    EXPECT_FALSE(tracker.take(5.0, std::vector{ seenAt(2.1, 0.0) }, kViewer));
    EXPECT_FALSE(tracker.take(4.9, std::vector{ seenAt(2.1, 0.0) }, kViewer));
    EXPECT_NEAR(tracker.at()->x(), 2.0, 1e-9);
}

TEST(TargetTracker, TwoCamerasAtOnceDoNotMakeItFast)
{
    const Eigen::Vector2d viewer = Eigen::Vector2d::Zero();
    TargetTracker         tracker{ TargetTrackerParams{} };
    const auto            sees = [&](double stamp_s, double x) {
        const Sighting sighting{ .at = { x, 0.0 }, .colour = std::nullopt };
        return tracker.take(stamp_s, std::span(&sighting, 1), viewer).has_value();
    };
    ASSERT_TRUE(sees(1.0, 2.0));
    // The other camera's frame of the same moment shows another side of it.
    ASSERT_TRUE(sees(1.0001, 2.1));
    EXPECT_LT(tracker.velocity().norm(), 0.2);
    // Unseen for a while, it is where it is seen, not where its speed took it.
    ASSERT_TRUE(sees(3.5, 2.6));
    EXPECT_NEAR(tracker.at()->x(), 2.6, 0.02);
}

}  // namespace
}  // namespace canopy
