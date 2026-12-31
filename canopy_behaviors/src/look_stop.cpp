/**
 * @file look_stop.cpp
 * @brief Ends a stop to look on canopy's word, and the Dwell node that makes one.
 */

#include "canopy_behaviors/look_stop.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "canopy_behaviors/nodes.hpp"

namespace canopy_behaviors
{

LookStop::LookStop(RosHandle ros, rclcpp::CallbackGroup::SharedPtr group)
  : ros_(std::move(ros))
  , group_(std::move(group))
{}

void LookStop::begin(const std::string& topic, double longest_s, const std::string& base_frame)
{
    base_frame_ = base_frame;
    if (topic != topic_)
    {
        subscription_.reset();
        topic_ = topic;
    }
    if (subscription_ == nullptr && !topic.empty())
    {
        rclcpp::SubscriptionOptions options;
        options.callback_group = group_;
        subscription_          = rclcpp::create_subscription<std_msgs::msg::Header>(
            ros_.parameters,
            ros_.topics,
            topic,
            rclcpp::QoS(1).reliable(),
            [this](const std_msgs::msg::Header& looked) {
                const bool own = base_frame_.empty() || looked.frame_id == base_frame_;
                looked_ = looked_ || (own && rclcpp::Time(looked.stamp, RCL_ROS_TIME) >= since_);
            },
            options);
    }
    since_ = rclcpp::Time(ros_.clock->get_clock()->now().nanoseconds(), RCL_ROS_TIME);
    until_ =
        Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(
                           std::isfinite(longest_s) ? std::max(longest_s, 0.0) : 0.0));
    looked_ = false;
}

Dwell::Dwell(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : BT::StatefulActionNode(name, config)
  , ros_(ros ? std::move(*ros) : rosHandleFrom(*config.blackboard))
  , group_(ros_.base->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false))
  , stop_(ros_, group_)
{
    executor_.add_callback_group(group_, ros_.base);
}

BT::PortsList Dwell::providedPorts() { return dwellPorts(); }

BT::NodeStatus Dwell::onStart()
{
    stop_.begin(
        getInput<std::string>("looked").value_or(""),
        getInput<double>("dwell_s").value_or(2.0),
        getInput<std::string>("base_frame").value_or(""));
    return onRunning();
}

BT::NodeStatus Dwell::onRunning()
{
    executor_.spin_some(std::chrono::nanoseconds(0));
    return stop_.over() ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
}

BT::PortsList dwellPorts()
{
    return {
        BT::InputPort<double>(
            "dwell_s",
            2.0,
            "How long to stand at a heading at most, s; less once canopy has a still view."),
        BT::InputPort<std::string>(
            "looked",
            "/canopy/looked",
            "canopy's topic that says so; empty to stand the whole time."),
        BT::InputPort<std::string>(
            "base_frame",
            "",
            "This robot's base frame, when several robots share canopy's map; empty for one."),
    };
}

}  // namespace canopy_behaviors
