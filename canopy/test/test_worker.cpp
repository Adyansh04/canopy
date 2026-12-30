#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "canopy/node/detail/worker.hpp"

namespace canopy::detail
{
namespace
{

TEST(Worker, RunsJobsInTheOrderPosted)
{
    std::vector<int> order;
    std::mutex       mutex;
    {
        Worker worker("canopy_test", 100);
        for (int i = 0; i < 50; ++i)
        {
            ASSERT_TRUE(worker.post([&, i] {
                const std::lock_guard lock(mutex);
                order.push_back(i);
            }));
        }
    }
    ASSERT_EQ(order.size(), 50U);
    for (int i = 0; i < 50; ++i)
    {
        EXPECT_EQ(order[static_cast<std::size_t>(i)], i);
    }
}

TEST(Worker, RefusesJobsBeyondItsCapacity)
{
    std::promise<void> release;
    auto               gate = release.get_future().share();
    std::promise<void> started;  // Outlives the worker, whose thread may still be setting it.
    Worker             worker("canopy_test", 2);
    // The first job holds the thread, so the next two wait in the queue and fill it.
    ASSERT_TRUE(worker.post([&] {
        started.set_value();
        gate.wait();
    }));
    started.get_future().wait();
    EXPECT_TRUE(worker.post([] {}));
    EXPECT_TRUE(worker.post([] {}));
    EXPECT_EQ(worker.waiting(), 2U);
    EXPECT_FALSE(worker.post([] {}));
    release.set_value();
}

TEST(Worker, RunsWhatIsQueuedBeforeItStops)
{
    std::atomic<int> ran{ 0 };
    {
        Worker worker("canopy_test", 10);
        for (int i = 0; i < 5; ++i)
        {
            ASSERT_TRUE(worker.post([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                ++ran;
            }));
        }
    }
    EXPECT_EQ(ran.load(), 5);
}

TEST(Worker, AJobThatFailsEndsOnlyItself)
{
    std::atomic<int> ran{ 0 };
    Worker           worker("canopy_test", 10);
    ASSERT_TRUE(worker.post([] { throw std::runtime_error("no such picture"); }));
    ASSERT_TRUE(worker.post([&] { ++ran; }));
    worker.flush();
    EXPECT_EQ(ran.load(), 1);
}

TEST(Worker, RunsJobsOffTheCallersThread)
{
    std::promise<std::thread::id> where;
    {
        Worker worker("canopy_test", 1);
        ASSERT_TRUE(worker.post([&] { where.set_value(std::this_thread::get_id()); }));
    }
    EXPECT_NE(where.get_future().get(), std::this_thread::get_id());
}

}  // namespace
}  // namespace canopy::detail
