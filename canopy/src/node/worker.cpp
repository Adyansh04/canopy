#include "canopy/node/detail/worker.hpp"

#include <exception>
#include <future>
#include <rclcpp/logging.hpp>
#include <rcpputils/thread_name.hpp>
#include <utility>

namespace canopy::detail
{

Worker::Worker(std::string name, std::size_t capacity)
  : name_(std::move(name))
  , capacity_(capacity)
  , thread_([this](const std::stop_token& stop) { run(stop); })
{}

Worker::~Worker() = default;

bool Worker::post(Job job)
{
    {
        const std::lock_guard lock(mutex_);
        if (jobs_.size() >= capacity_)
        {
            return false;
        }
        jobs_.push_back(std::move(job));
    }
    ready_.notify_one();
    return true;
}

std::size_t Worker::waiting() const
{
    const std::lock_guard lock(mutex_);
    return jobs_.size();
}

void Worker::flush()
{
    std::promise<void> done;
    std::future<void>  finished = done.get_future();
    // Waits for room: a full queue empties as the thread runs it.
    while (!post([&done] { done.set_value(); }))
    {
        std::this_thread::yield();
    }
    finished.wait();
}

void Worker::run(const std::stop_token& stop)
{
    rcpputils::set_thread_name(name_);
    while (true)
    {
        Job job;
        {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, stop, [this] { return !jobs_.empty(); });
            // Stopping still runs what was queued: a save posted just before shutdown is kept.
            if (jobs_.empty())
            {
                return;
            }
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        try
        {
            job();
        }
        catch (const std::exception& error)
        {
            // Left to rise it would end the process, and the map since the last save with it.
            RCLCPP_ERROR(rclcpp::get_logger(name_), "a job failed: %s", error.what());
        }
    }
}

}  // namespace canopy::detail
