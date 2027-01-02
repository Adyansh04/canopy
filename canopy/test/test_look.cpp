/**
 * @file test_look.cpp
 * @brief The frames a look asked for now takes, and when it is done.
 */

#include <gmock/gmock.h>

#include <array>
#include <cstddef>

#include "canopy/frames/look.hpp"

namespace canopy
{
namespace
{

constexpr std::array<std::size_t, 1> kHead{ 0 };
constexpr std::array<std::size_t, 2> kBoth{ 0, 1 };

TEST(Look, TakesTwoFramesAGapApartAndIsDoneOnceBothAreFused)
{
    Look look(10.0, kHead, LookRule{});
    EXPECT_FALSE(look.wants(0, 9.9));  // Taken before it was asked for.
    ASSERT_TRUE(look.wants(0, 10.1));
    look.sent(0, 10.1);
    EXPECT_FALSE(look.wants(0, 10.6));
    ASSERT_TRUE(look.wants(0, 11.1));
    look.sent(0, 11.1);
    EXPECT_FALSE(look.wants(0, 13.0));
    look.fused(0, 10.1, true);
    EXPECT_FALSE(look.done());
    look.fused(0, 11.1, false);
    EXPECT_TRUE(look.done());
    EXPECT_EQ(look.frames(), 2);
}

TEST(Look, GoesOnWhileSomethingIsInDoubtAndStopsAtItsLimit)
{
    Look   look(10.0, kHead, LookRule{ .min_frames = 2, .max_frames = 4, .gap_s = 1.0 });
    double stamp = 10.0;
    for (int frame = 0; frame < 4; ++frame)
    {
        ASSERT_TRUE(look.wants(0, stamp)) << "frame " << frame;
        EXPECT_FALSE(look.done());
        look.sent(0, stamp);
        look.fused(0, stamp, true);
        stamp += 1.0;
    }
    EXPECT_FALSE(look.wants(0, stamp));
    EXPECT_TRUE(look.done());
}

TEST(Look, AsksForAThirdFrameOnlyOnceTheSecondIsFused)
{
    Look look(10.0, kHead, LookRule{});
    look.sent(0, 10.0);
    look.sent(0, 11.0);
    look.fused(0, 10.0, true);
    EXPECT_FALSE(look.wants(0, 12.5));
    look.fused(0, 11.0, true);
    EXPECT_TRUE(look.wants(0, 12.5));
}

TEST(Look, CountsADetectorThatReadsTheCameraItself)
{
    // Nothing is sent to it, and it answers twice a second.
    Look look(10.0, kHead, LookRule{});
    look.fused(0, 9.5, false);
    look.fused(0, 10.0, false);
    look.fused(0, 10.5, false);
    EXPECT_EQ(look.frames(), 1);
    EXPECT_TRUE(look.wants(0, 11.0));
    look.fused(0, 11.0, false);
    EXPECT_TRUE(look.done());
}

TEST(Look, NeedsDetectionsAtHandWhileFramesItSentStayUnanswered)
{
    Look look(10.0, kHead, LookRule{});
    look.sent(0, 10.0);
    look.sent(0, 11.0);
    EXPECT_FALSE(look.wants(0, 12.0));
    EXPECT_FALSE(look.needs(0, 9.9));  // Taken before it was asked for.
    ASSERT_TRUE(look.needs(0, 10.2));
    look.fused(0, 10.2, false);
    EXPECT_FALSE(look.needs(0, 10.7));
    ASSERT_TRUE(look.needs(0, 11.2));
    look.fused(0, 11.2, false);
    EXPECT_TRUE(look.done());
    EXPECT_FALSE(look.needs(0, 12.2));
    EXPECT_EQ(look.frames(0), 2);
    EXPECT_EQ(look.frames(1), 0);
}

TEST(Look, WaitsForEveryCameraItLooksThrough)
{
    Look look(10.0, kBoth, LookRule{});
    look.fused(0, 10.0, false);
    look.fused(0, 11.0, false);
    EXPECT_FALSE(look.done());
    EXPECT_FALSE(look.wants(0, 12.0));
    EXPECT_TRUE(look.wants(1, 12.0));
    EXPECT_THAT(look.waitingFor(), testing::ElementsAre(1U));
    EXPECT_FALSE(look.wants(7, 12.0));
    look.fused(7, 12.0, false);
    look.fused(1, 12.0, false);
    look.fused(1, 13.0, false);
    EXPECT_TRUE(look.done());
    EXPECT_THAT(look.waitingFor(), testing::IsEmpty());
}

TEST(StopLook, CountsAFrameForTheWayTheRobotFacesThere)
{
    const auto base = [](double x, double y, double yaw) {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.translate(Eigen::Vector3d(x, y, 0.0));
        pose.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
        return pose;
    };
    const Look each(10.0, kHead, LookRule{ .min_frames = 1, .max_frames = 1 });
    StopLook   stop({ .at = { 1.0, 2.0 }, .headings_rad = { 3.1, 1.5 } }, each);
    EXPECT_EQ(stop.from(base(0.4, 2.0, 3.1)), nullptr);  // On its way.
    EXPECT_EQ(stop.from(base(1.0, 2.0, 0.0)), nullptr);  // There, but not turned yet.
    Look* first = stop.from(base(1.1, 2.1, -3.1));       // Past half a turn is as near.
    ASSERT_NE(first, nullptr);
    first->sent(0, 11.0);
    first->fused(0, 11.0, false);
    EXPECT_EQ(stop.from(base(1.0, 2.0, 3.0)), first);
    EXPECT_TRUE(first->done());
    Look* second = stop.from(base(1.0, 2.0, 1.4));
    ASSERT_NE(second, nullptr);
    EXPECT_TRUE(second->wants(0, 11.5)) << "the first way's frame says nothing of this one";
    EXPECT_EQ(StopLook({}, each).from(base(0.0, 0.0, 0.0)), nullptr);
}

}  // namespace
}  // namespace canopy
