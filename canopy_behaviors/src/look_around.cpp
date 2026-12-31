/**
 * @file look_around.cpp
 * @brief Turns through a viewpoint's headings with Nav2's spin action, dwelling at each.
 */

#include <behaviortree_cpp/decorators/loop_node.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <future>
#include <numbers>
#include <string>
#include <utility>

#include "canopy_behaviors/nodes.hpp"

namespace canopy_behaviors
{
namespace
{

// How long a halt waits for the answer to a turn just sent: a server that is up answers in
// milliseconds, and one that never answers must not hold up the halt.
constexpr std::chrono::milliseconds kTurnAnswerWait{ 500 };

std::chrono::steady_clock::duration seconds(double value)
{
    return std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(std::isfinite(value) ? std::max(value, 0.0) : 0.0));
}

template <typename T>
bool ready(const std::shared_future<T>& future)
{
    return future.valid() && future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

}  // namespace

LookAround::LookAround(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : BT::StatefulActionNode(name, config)
  , ros_(ros ? std::move(*ros) : rosHandleFrom(*config.blackboard))
  , group_(ros_.base->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false))
  , stop_(ros_, group_)
{
    executor_.add_callback_group(group_, ros_.base);
}

BT::PortsList LookAround::providedPorts()
{
    BT::PortsList ports = dwellPorts();
    ports.insert({
        BT::InputPort<BT::SharedQueue<double>>(
            "headings",
            "Map-frame yaws to face in turn, rad; the robot faces the first."),
        BT::InputPort<double>("turn_allowance_s", 15.0, "How long Nav2 may take for one turn, s."),
        BT::InputPort<std::string>("action_name", "spin", "Nav2's spin action."),
    });
    return ports;
}

void LookAround::dwell() { stop_.begin(looked_, dwell_s_, base_frame_); }

BT::NodeStatus LookAround::onStart()
{
    setFailureText({});
    const auto queue = getInput<BT::SharedQueue<double>>("headings");
    if (!queue || *queue == nullptr || (*queue)->empty())
    {
        RCLCPP_WARN(ros_.logging->get_logger(), "[%s] no headings", name().c_str());
        setFailureText("no headings");
        return BT::NodeStatus::FAILURE;
    }
    // Read, not consumed: a loop elsewhere may walk the same queue.
    headings_.assign((*queue)->begin(), (*queue)->end());
    dwell_s_                 = getInput<double>("dwell_s").value_or(2.0);
    looked_                  = getInput<std::string>("looked").value_or("");
    base_frame_              = getInput<std::string>("base_frame").value_or("");
    allowance_               = seconds(getInput<double>("turn_allowance_s").value_or(15.0));
    const std::string action = getInput<std::string>("action_name").value_or("spin");
    if (client_ == nullptr || action_ != action)
    {
        client_ = rclcpp_action::create_client<Spin>(
            ros_.base,
            ros_.graph,
            ros_.logging,
            ros_.waitables,
            action,
            group_);
        action_ = action;
    }
    goal_   = {};
    result_ = {};
    handle_ = nullptr;
    next_   = 1;
    dwell();
    return BT::NodeStatus::RUNNING;
}

BT::NodeStatus LookAround::onRunning()
{
    executor_.spin_some(std::chrono::nanoseconds(0));
    if (goal_.valid())
    {
        if (!ready(goal_))
        {
            return BT::NodeStatus::RUNNING;
        }
        handle_ = goal_.get();
        goal_   = {};
        if (handle_ == nullptr)
        {
            RCLCPP_WARN(ros_.logging->get_logger(), "[%s] the turn was refused", name().c_str());
            dwell();
            return BT::NodeStatus::RUNNING;
        }
        result_ = client_->async_get_result(handle_);
    }
    if (result_.valid())
    {
        if (!ready(result_))
        {
            return BT::NodeStatus::RUNNING;
        }
        if (result_.get().code != rclcpp_action::ResultCode::SUCCEEDED)
        {
            RCLCPP_WARN(
                ros_.logging->get_logger(),
                "[%s] a turn did not finish; looking from where it stopped",
                name().c_str());
        }
        result_ = {};
        handle_ = nullptr;
        dwell();
    }
    if (!stop_.over())
    {
        return BT::NodeStatus::RUNNING;
    }
    if (next_ >= headings_.size())
    {
        return BT::NodeStatus::SUCCESS;
    }
    return turnTo(next_++) ? BT::NodeStatus::RUNNING : BT::NodeStatus::FAILURE;
}

void LookAround::onHalted()
{
    // A turn sent but not yet answered is still taken and run: its answer gives what to cancel.
    if (goal_.valid() && executor_.spin_until_future_complete(goal_, kTurnAnswerWait) ==
                             rclcpp::FutureReturnCode::SUCCESS)
    {
        handle_ = goal_.get();
    }
    if (handle_ != nullptr)
    {
        try
        {
            client_->async_cancel_goal(handle_);
        }
        catch (const rclcpp_action::exceptions::UnknownGoalHandleError&)
        {
            // rclcpp forgets a goal once it ends: nothing is left to stop.
            RCLCPP_DEBUG(
                ros_.logging->get_logger(),
                "[%s] the turn ended as it was halted",
                name().c_str());
        }
    }
    goal_   = {};
    result_ = {};
    handle_ = nullptr;
}

bool LookAround::turnTo(std::size_t index)
{
    if (!client_->action_server_is_ready())
    {
        RCLCPP_WARN(
            ros_.logging->get_logger(),
            "[%s] %s is not there",
            name().c_str(),
            action_.c_str());
        setFailureText(action_ + " is not there");
        return false;
    }
    Spin::Goal goal;
    goal.target_yaw = static_cast<float>(
        std::remainder(headings_[index] - headings_[index - 1], 2.0 * std::numbers::pi));
    goal.time_allowance =
        rclcpp::Duration(std::chrono::duration_cast<std::chrono::nanoseconds>(allowance_));
    goal_ = client_->async_send_goal(goal);
    return true;
}

}  // namespace canopy_behaviors
