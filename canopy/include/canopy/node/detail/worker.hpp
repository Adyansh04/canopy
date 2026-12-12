/**
 * @file worker.hpp
 * @brief A thread that runs jobs one at a time, in the order they were posted.
 */

#ifndef CANOPY__NODE__DETAIL__WORKER_HPP_
#define CANOPY__NODE__DETAIL__WORKER_HPP_

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>

namespace canopy::detail
{

/**
 * @class Worker
 * @brief Runs posted jobs on a thread of its own, first in first out, with a bounded queue.
 * @details What a job touches belongs to the worker while the job runs: the node hands it copies,
 * or state only jobs reach, so nothing is shared under a lock beyond the queue itself. Destroying
 * the worker runs the jobs already queued, then joins the thread.
 */
class Worker
{
public:
    using Job = std::function<void()>;

    /**
     * @brief Starts the thread.
     * @param name     The thread's name in top, perf and traces; 15 characters at most show.
     * @param capacity How many jobs may wait; post() refuses more.
     */
    Worker(std::string name, std::size_t capacity);

    /// Runs the queued jobs, then joins the thread.
    ~Worker();

    Worker(const Worker&)            = delete;
    Worker& operator=(const Worker&) = delete;
    Worker(Worker&&)                 = delete;
    Worker& operator=(Worker&&)      = delete;

    /**
     * @brief Queues a job.
     * @param job The work; it runs on the worker's thread and must not throw.
     * @return False when the queue is full and the job was not queued.
     */
    [[nodiscard]] bool post(Job job);

    /// @return How many jobs wait, the running one not counted.
    [[nodiscard]] std::size_t waiting() const;

    /// Blocks until every job posted before the call has run. Never call it from a job.
    void flush();

private:
    void run(const std::stop_token& stop);

    std::string                 name_;
    std::size_t                 capacity_;
    mutable std::mutex          mutex_;  // Guards jobs_.
    std::condition_variable_any ready_;
    std::deque<Job>             jobs_;
    // Last, so the thread starts once everything it reads exists, and stops before it goes.
    std::jthread thread_;
};

}  // namespace canopy::detail

#endif  // CANOPY__NODE__DETAIL__WORKER_HPP_
