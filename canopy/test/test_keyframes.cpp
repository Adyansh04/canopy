/**
 * @file test_keyframes.cpp
 * @brief The keyframe rules: view change, a camera holding its view, and when a frame is new.
 */

#include <gmock/gmock.h>

#include <deque>
#include <numbers>
#include <vector>

#include "canopy/frames/keyframes.hpp"

namespace canopy
{
namespace
{

constexpr double kDeg = std::numbers::pi / 180.0;

/// A camera at (x, y, 0.6) looking along the floor at @p yaw_rad, tilted down by @p down_rad.
Eigen::Isometry3d camera(double x, double y, double yaw_rad, double down_rad = 0.0)
{
    // Optical frame from a body frame (x forward, z up): z forward, x right, y down.
    Eigen::Matrix3d optical;
    optical << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translate(Eigen::Vector3d(x, y, 0.6));
    pose.rotate(Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()));
    pose.rotate(Eigen::AngleAxisd(down_rad, Eigen::Vector3d::UnitY()));
    pose.rotate(optical);
    return pose;
}

TEST(Keyframes, ViewChangeMeasuresTurnTiltAndMove)
{
    const ViewChange turned = viewChange(camera(0, 0, 0), camera(0, 0, 30 * kDeg));
    EXPECT_NEAR(turned.turn_rad, 30 * kDeg, 1e-9);
    EXPECT_NEAR(turned.move_m, 0.0, 1e-9);
    // A posture: the same heading, the nose 17 degrees up.
    EXPECT_NEAR(viewChange(camera(0, 0, 0), camera(0, 0, 0, -17 * kDeg)).turn_rad, 17 * kDeg, 1e-9);
    EXPECT_NEAR(viewChange(camera(0, 0, 0), camera(3, 4, 0)).move_m, 5.0, 1e-9);
}

TEST(Keyframes, ViewHeldOnlyWhenEveryPoseIsNearTheLast)
{
    const std::vector<Eigen::Isometry3d> still{ camera(0, 0, 0),
                                                camera(0.01, 0, 0.01),
                                                camera(0, 0, 0) };
    EXPECT_TRUE(viewHeld(still, 0.03, 0.05));
    // Half a second into the window the body was still tilting: not held.
    const std::vector<Eigen::Isometry3d> tilting{ camera(0, 0, 0, 0.3),
                                                  camera(0, 0, 0, 0.1),
                                                  camera(0, 0, 0) };
    EXPECT_FALSE(viewHeld(tilting, 0.03, 0.05));
    EXPECT_FALSE(viewHeld(std::vector<Eigen::Isometry3d>{ camera(0, 0, 0) }, 0.03, 0.05));
}

TEST(Keyframes, NewViewOnFirstTurnMoveOrAge)
{
    const KeyframeRule         rule;  // 0.17 rad, 0.3 m, 5 s
    const Eigen::Isometry3d    level = camera(0, 0, 0);
    const std::deque<KeptView> kept{ { .pose = level, .stamp_s = 5.0 } };
    EXPECT_TRUE(isNewView({}, level, 5.0, rule));
    EXPECT_FALSE(isNewView(kept, camera(0.1, 0, 5 * kDeg), 6.0, rule));
    EXPECT_TRUE(isNewView(kept, camera(0, 0, 12 * kDeg), 6.0, rule));
    EXPECT_TRUE(isNewView(kept, camera(0, 0, 0, 17 * kDeg), 6.0, rule));  // look down
    EXPECT_TRUE(isNewView(kept, camera(0.4, 0, 0), 6.0, rule));
    EXPECT_FALSE(isNewView(kept, level, 9.0, rule));
    EXPECT_TRUE(isNewView(kept, level, 11.0, rule));
}

TEST(Keyframes, DefaultPeriodKeepsAStandingRobotInsideACameraConsumersAge)
{
    // A consumer of the stills reads only recent ones.
    EXPECT_LE(KeyframeRule{}.period_s, 5.0);
}

TEST(KeyframeChooser, GivesAViewOnceAndAgainWhenItIsOldOrAskedFor)
{
    const KeyframeRule      rule;  // 0.17 rad, 0.3 m, 5 s
    const Eigen::Isometry3d level = camera(0, 0, 0);
    KeyframeChooser         chooser;
    ASSERT_TRUE(chooser.due(level, 5.0, rule, false));
    chooser.take(level, 5.0, rule);
    EXPECT_FALSE(chooser.due(camera(0, 0, 0.01), 6.0, rule, false));
    EXPECT_TRUE(chooser.due(camera(0, 0, 0.01), 6.0, rule, true));
    EXPECT_TRUE(chooser.due(camera(0, 0, 30 * kDeg), 6.0, rule, false));
    EXPECT_TRUE(chooser.due(level, 10.0, rule, false));
}

TEST(KeyframeChooser, KeepsKeyframesApartByTheGapWhateverTheView)
{
    const KeyframeRule rule{ .period_s = 60.0, .min_gap_s = 10.0 };
    KeyframeChooser    chooser;
    chooser.take(camera(0, 0, 0), 5.0, rule);
    // It turned to a table at once: the table waits for the gap, and is given if still in view.
    EXPECT_FALSE(chooser.due(camera(0, 0, 90 * kDeg), 8.0, rule, false));
    EXPECT_TRUE(chooser.due(camera(0, 0, 90 * kDeg), 15.0, rule, false));
    EXPECT_FALSE(chooser.due(camera(0, 0, 0), 64.0, rule, false));
    EXPECT_TRUE(chooser.due(camera(0, 0, 0), 65.0, rule, false));
}

TEST(KeyframeChooser, LooksAgainAtAViewInDoubtUntilItIsSettled)
{
    const KeyframeRule      rule{ .period_s      = 60.0,
                                  .min_gap_s     = 10.0,
                                  .max_rechecks  = 2,
                                  .recheck_gap_s = 1.0 };
    const Eigen::Isometry3d table = camera(0, 0, 0);
    KeyframeChooser         chooser;
    chooser.take(table, 5.0, rule);
    chooser.judge(5.0, true, rule);
    EXPECT_FALSE(chooser.due(table, 5.9, rule, false));
    ASSERT_TRUE(chooser.due(table, 6.0, rule, false));
    chooser.take(table, 6.0, rule);
    EXPECT_FALSE(chooser.due(table, 8.0, rule, false));  // Until its detections are in.
    chooser.judge(6.0, false, rule);
    EXPECT_FALSE(chooser.due(table, 20.0, rule, false));
}

TEST(KeyframeChooser, GivesUpOnAViewThatStaysInDoubt)
{
    const KeyframeRule      rule{ .period_s = 60.0, .min_gap_s = 10.0, .max_rechecks = 2 };
    const Eigen::Isometry3d table = camera(0, 0, 0);
    KeyframeChooser         chooser;
    double                  stamp = 5.0;
    chooser.take(table, stamp, rule);
    for (int recheck = 0; recheck < 2; ++recheck)
    {
        chooser.judge(stamp, true, rule);
        stamp += 1.0;
        ASSERT_TRUE(chooser.due(table, stamp, rule, false));
        chooser.take(table, stamp, rule);
    }
    chooser.judge(stamp, true, rule);
    EXPECT_FALSE(chooser.due(table, stamp + 5.0, rule, false));
    // The next time the view is due, it is looked into afresh.
    stamp += 60.0;
    ASSERT_TRUE(chooser.due(table, stamp, rule, false));
    chooser.take(table, stamp, rule);
    chooser.judge(stamp, true, rule);
    EXPECT_TRUE(chooser.due(table, stamp + 1.0, rule, false));
}

TEST(KeyframeChooser, ADoubtIsLeftBehindWithItsView)
{
    const KeyframeRule rule{ .period_s = 60.0, .min_gap_s = 10.0, .max_rechecks = 4 };
    KeyframeChooser    chooser;
    chooser.take(camera(0, 0, 0), 5.0, rule);
    chooser.judge(5.0, true, rule);
    // The robot turned away: no reason to look at once where nothing is in doubt.
    EXPECT_FALSE(chooser.due(camera(0, 0, 90 * kDeg), 7.0, rule, false));
    chooser.take(camera(0, 0, 90 * kDeg), 15.0, rule);
    // The slow detector's answer for the first view comes only now.
    chooser.judge(5.0, true, rule);
    EXPECT_FALSE(chooser.due(camera(0, 0, 90 * kDeg), 17.0, rule, false));
}

TEST(KeyframeChooser, TheDefaultRuleNeverRechecks)
{
    const KeyframeRule rule;
    KeyframeChooser    chooser;
    chooser.take(camera(0, 0, 0), 5.0, rule);
    chooser.judge(5.0, true, rule);
    EXPECT_FALSE(chooser.due(camera(0, 0, 0), 7.0, rule, false));
}

TEST(Keyframes, NoSettleWindowBeforeTimeZero)
{
    EXPECT_FALSE(settleStamps(0.4, 1.0).has_value());
    const auto stamps = settleStamps(3.0, 1.0);
    ASSERT_TRUE(stamps.has_value());
    EXPECT_THAT(*stamps, testing::ElementsAre(2.0, 2.5, 3.0));
}

TEST(Keyframes, ErasesOnlyWhatIsOlderThanTheAgeCap)
{
    std::deque<KeptView> kept{ { .stamp_s = 1.0 }, { .stamp_s = 50.0 }, { .stamp_s = 100.0 } };
    EXPECT_EQ(eraseOlder(kept, 120.0, 100.0), 1U);
    ASSERT_EQ(kept.size(), 2U);
    EXPECT_DOUBLE_EQ(kept.front().stamp_s, 50.0);
}

TEST(Keyframes, LookingUpAndBackGivesTheLevelViewOnce)
{
    const KeyframeRule         rule;
    const std::deque<KeptView> kept{ { .pose = camera(0, 0, 0), .stamp_s = 5.0 },
                                     { .pose = camera(0, 0, 0, -17 * kDeg), .stamp_s = 7.0 } };
    EXPECT_FALSE(isNewView(kept, camera(0, 0, 0.01), 9.0, rule));
    EXPECT_TRUE(isNewView(kept, camera(0, 0, 0, 17 * kDeg), 9.0, rule));
}

TEST(KeyframeChooser, LooksAgainWhereAnotherSensorLeftSomethingInDoubt)
{
    const KeyframeRule routine{ .period_s = 60.0, .min_gap_s = 10.0, .max_rechecks = 4 };
    const auto         view = Eigen::Isometry3d::Identity();
    KeyframeChooser    chooser;
    ASSERT_TRUE(chooser.due(view, 1.0, routine, false));
    chooser.take(view, 1.0, routine);
    chooser.judge(1.0, false, routine);
    // Too soon for a second look at the same thing.
    chooser.doubt(1.5, routine);
    EXPECT_FALSE(chooser.due(view, 1.8, routine, false));
    ASSERT_TRUE(chooser.due(view, 2.0, routine, false));
    chooser.take(view, 2.0, routine);
    // The camera found everything in place.
    chooser.judge(2.0, false, routine);
    EXPECT_FALSE(chooser.due(view, 5.0, routine, false));

    // While exploring, a view comes round often enough by itself.
    const KeyframeRule explore;
    chooser.doubt(5.0, explore);
    EXPECT_FALSE(chooser.due(view, 5.0, explore, false));
}

}  // namespace
}  // namespace canopy
