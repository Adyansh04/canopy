/**
 * @file test_pending.cpp
 * @brief Messages that wait for their transform: a fast source is read as well as a slow one.
 */

#include <gtest/gtest.h>

#include <memory>
#include <vision_msgs/msg/detection3_d_array.hpp>

#include "canopy/node/sources/detail/pending.hpp"

namespace canopy::detail
{
namespace
{

using Boxes = vision_msgs::msg::Detection3DArray;

std::shared_ptr<const Boxes> stamped(double stamp_s)
{
    auto message          = std::make_shared<Boxes>();
    message->header.stamp = rclcpp::Time(static_cast<std::int64_t>(stamp_s * 1e9));
    return message;
}

double stampOf(const std::shared_ptr<const Boxes>& message)
{
    return message == nullptr ? -1.0 : rclcpp::Time(message->header.stamp).seconds();
}

TEST(Pending, GivesTheOldestOnceItIsDue)
{
    Pending<Boxes> pending(3);
    EXPECT_EQ(pending.take(100.0), nullptr);
    pending.push(stamped(1.0));
    pending.push(stamped(2.0));
    EXPECT_EQ(pending.take(0.9), nullptr);
    EXPECT_DOUBLE_EQ(stampOf(pending.take(5.0)), 1.0);
    EXPECT_DOUBLE_EQ(stampOf(pending.take(5.0)), 2.0);
    EXPECT_EQ(pending.take(5.0), nullptr);
}

TEST(Pending, AFastSourceIsStillRead)
{
    // 1000 Hz into a queue of 10 that is read 0.2 s behind: some of it comes through.
    Pending<Boxes> pending(10);
    int            read = 0;
    for (int ms = 0; ms < 1000; ++ms)
    {
        pending.push(stamped(ms * 1e-3));
        while (pending.take((ms * 1e-3) - 0.2) != nullptr)
        {
            ++read;
        }
    }
    EXPECT_GE(read, 30);
}

TEST(Pending, AClockThatStartsAgainDoesNotBlockIt)
{
    Pending<Boxes> pending(2);
    pending.push(stamped(500.0));
    pending.push(stamped(500.1));
    pending.push(stamped(0.1));
    EXPECT_DOUBLE_EQ(stampOf(pending.take(0.3)), 0.1);
}

}  // namespace
}  // namespace canopy::detail
