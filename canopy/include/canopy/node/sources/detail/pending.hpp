#ifndef CANOPY__NODE__SOURCES__DETAIL__PENDING_HPP_
#define CANOPY__NODE__SOURCES__DETAIL__PENDING_HPP_

/**
 * @file pending.hpp
 * @brief A source's messages that wait until their transform is there. Not part of the public API.
 */

#include <cstddef>
#include <deque>
#include <memory>
#include <rclcpp/time.hpp>
#include <utility>

namespace canopy::detail
{

/**
 * @class Pending
 * @brief Stamped messages, oldest first, up to a number.
 * @details Full, it leaves out what comes in: the oldest is the next to be read, and letting go of
 * that one instead would leave a fast source with none that ever is.
 */
template <class Message>
class Pending
{
public:
    explicit Pending(std::size_t most)
      : most_(most)
    {}

    void push(std::shared_ptr<const Message> message)
    {
        // The clock started again: what waits is of the time before.
        if (!waiting_.empty() && stampOf(*message) < stampOf(*waiting_.back()) - kSteppedBackS)
        {
            waiting_.clear();
        }
        if (waiting_.size() < most_)
        {
            waiting_.push_back(std::move(message));
        }
    }

    /// The oldest, taken out, when it was stamped by @p horizon, s; nullptr when none was.
    [[nodiscard]] std::shared_ptr<const Message> take(double horizon)
    {
        if (waiting_.empty() || stampOf(*waiting_.front()) > horizon)
        {
            return nullptr;
        }
        auto message = std::move(waiting_.front());
        waiting_.pop_front();
        return message;
    }

private:
    /// Messages of one source come out of order by less than this, s.
    static constexpr double kSteppedBackS = 1.0;

    [[nodiscard]] static double stampOf(const Message& message)
    {
        return rclcpp::Time(message.header.stamp).seconds();
    }

    std::size_t                                most_;
    std::deque<std::shared_ptr<const Message>> waiting_;
};

}  // namespace canopy::detail

#endif  // CANOPY__NODE__SOURCES__DETAIL__PENDING_HPP_
