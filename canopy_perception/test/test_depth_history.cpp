/**
 * @file test_depth_history.cpp
 * @brief DepthHistory pairs a late mask with its own frame, and bounds what it holds.
 */

#include <gmock/gmock.h>

#include <memory>

#include "canopy_perception/depth_history.hpp"

namespace
{

using canopy_perception::DepthHistory;

sensor_msgs::msg::Image::SharedPtr frameAt(double stamp_s)
{
    auto frame              = std::make_shared<sensor_msgs::msg::Image>();
    frame->header.stamp.sec = static_cast<std::int32_t>(stamp_s);
    frame->header.stamp.nanosec =
        static_cast<std::uint32_t>((stamp_s - static_cast<std::int32_t>(stamp_s)) * 1e9);
    frame->width  = 848;
    frame->height = 480;
    return frame;
}

TEST(DepthHistory, FindsTheFrameForALateMask)
{
    DepthHistory history(3.0, 0.005);
    for (int tick = 0; tick <= 20; ++tick)
    {
        history.push(frameAt(100.0 + (0.1 * tick)));
    }

    const auto matched = history.at(100.5);

    ASSERT_NE(matched, nullptr) << "a mask 1.5 s behind the newest frame still has its own";
    EXPECT_NEAR(DepthHistory::stampSeconds(matched->header), 100.5, 1e-6);
}

TEST(DepthHistory, RefusesOutsideTolerance)
{
    DepthHistory history(3.0, 0.005);
    history.push(frameAt(100.0));

    EXPECT_EQ(history.at(100.02), nullptr);
    EXPECT_NE(history.at(100.002), nullptr);
}

TEST(DepthHistory, DropsFramesPastTheWindow)
{
    DepthHistory history(1.0, 0.005);
    history.push(frameAt(100.0));
    history.push(frameAt(100.5));
    history.push(frameAt(102.0));

    EXPECT_EQ(history.size(), 1U);
    EXPECT_EQ(history.at(100.0), nullptr);
    EXPECT_NE(history.at(102.0), nullptr);
}

TEST(DepthHistory, HoldsNoMoreThanItsFrameCapInsideTheWindow)
{
    DepthHistory history(10.0, 0.005, 2);
    history.push(frameAt(100.0));
    history.push(frameAt(100.1));
    history.push(frameAt(100.2));

    EXPECT_EQ(history.size(), 2U);
    EXPECT_EQ(history.at(100.0), nullptr) << "the oldest frame goes first";
    EXPECT_NE(history.at(100.2), nullptr);
}

TEST(DepthHistory, SpansItsWindowOnAFastCameraToo)
{
    // 30 Hz for 6 s into 64 frames at most one per 0.1 s: the oldest is still 6 s back.
    DepthHistory history(6.0, 0.1, 64, 0.1);
    int          kept = 0;
    for (int tick = 0; tick <= 180; ++tick)
    {
        kept += static_cast<int>(history.push(frameAt(100.0 + (tick / 30.0))));
    }
    EXPECT_LE(history.size(), 64U);
    EXPECT_EQ(kept, 61);
    ASSERT_NE(history.at(100.02), nullptr);  // A frame dropped beside a kept one: its neighbour.
    EXPECT_NE(history.at(105.95), nullptr);
}

TEST(DepthHistory, KeepsEveryFrameOfACameraOfItsOwnRateHoweverItJitters)
{
    DepthHistory history(6.0, 0.1, 64, 0.1);
    for (int tick = 0; tick < 50; ++tick)
    {
        const double jitter = tick % 2 == 0 ? 0.004 : -0.004;
        EXPECT_TRUE(history.push(frameAt(100.0 + (0.1 * tick) + jitter))) << tick;
    }
}

TEST(DepthHistory, MatchesAsCloselyAsAsked)
{
    DepthHistory history(6.0, 0.1, 64, 0.1);
    history.push(frameAt(100.0));
    EXPECT_NE(history.at(100.07), nullptr);
    EXPECT_EQ(history.at(100.07, 0.02), nullptr);
    EXPECT_NE(history.at(100.01, 0.02), nullptr);
}

TEST(DepthHistory, IsEmptyUntilSomethingArrives)
{
    const DepthHistory history(3.0, 0.005);

    EXPECT_EQ(history.at(100.0), nullptr);
    EXPECT_EQ(history.atOrBefore(100.0), nullptr);
}

TEST(DepthHistory, ReachesBackToTheNewestFrameNoLaterThanAsked)
{
    DepthHistory history(3.0, 0.005);
    history.push(frameAt(100.0));
    history.push(frameAt(100.5));
    history.push(frameAt(101.0));

    // Unlike at(), no tolerance: a stamp between two frames takes the earlier one.
    EXPECT_EQ(DepthHistory::stampSeconds(history.atOrBefore(100.7)->header), 100.5);
    EXPECT_EQ(DepthHistory::stampSeconds(history.atOrBefore(101.0)->header), 101.0);
    EXPECT_EQ(DepthHistory::stampSeconds(history.atOrBefore(400.0)->header), 101.0);
    // Older than everything held: the oldest stands in, so a mock answers from its first frames.
    EXPECT_EQ(DepthHistory::stampSeconds(history.atOrBefore(1.0)->header), 100.0);
}

}  // namespace
