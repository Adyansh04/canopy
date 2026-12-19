/**
 * @file with_pace.cpp
 * @brief The decorator that holds canopy's pace while its child runs.
 */

#include <algorithm>
#include <memory>
#include <string>
#include <utility>

#include "canopy_behaviors/nodes.hpp"

namespace canopy_behaviors
{

WithPace::WithPace(
    const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
  : BT::DecoratorNode(name, config)
  , ros_(ros ? std::move(*ros) : rosHandleFrom(*config.blackboard))
  , group_(ros_.base->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false))
{
    executor_.add_callback_group(group_, ros_.base);
}

BT::PortsList WithPace::providedPorts()
{
    return {
        BT::InputPort<std::string>(
            "pace",
            "How often canopy looks meanwhile: explore for closely, routine for now and then."),
        BT::InputPort<std::string>(
            "robot",
            "",
            "The robot it is for when canopy serves several; empty with one."),
        BT::InputPort<double>(
            "hold_s",
            30.0,
            "How long canopy holds it after the tree last asked, s."),
        BT::InputPort<std::string>("service_name", "/canopy/set_pace", "The service to call."),
    };
}

BT::NodeStatus WithPace::tick()
{
    if (status() == BT::NodeStatus::IDLE)
    {
        pace_ = getInput<std::string>("pace").value_or("");
        if (pace_ != SetPace::Request::EXPLORE && pace_ != SetPace::Request::ROUTINE)
        {
            const std::string why = "pace is explore or routine, not '" + pace_ + "'";
            RCLCPP_WARN(ros_.logging->get_logger(), "[%s] %s", name().c_str(), why.c_str());
            setFailureText(why);
            return BT::NodeStatus::FAILURE;
        }
        setFailureText({});
        robot_             = getInput<std::string>("robot").value_or("");
        hold_s_            = std::max(1.0, getInput<double>("hold_s").value_or(30.0));
        const auto service = getInput<std::string>("service_name").value_or("/canopy/set_pace");
        if (client_ == nullptr || client_->get_service_name() != service)
        {
            client_ = rclcpp::create_client<SetPace>(
                ros_.base,
                ros_.graph,
                ros_.services,
                service,
                rclcpp::ServicesQoS(),
                group_);
        }
        ask_at_ = Clock::now();
        setStatus(BT::NodeStatus::RUNNING);
    }
    executor_.spin_some(std::chrono::nanoseconds(0));
    if (asked_ && asked_->future.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
    {
        if (const auto answer = asked_->future.get(); !answer->success)
        {
            RCLCPP_WARN(
                ros_.logging->get_logger(),
                "[%s] %s",
                name().c_str(),
                answer->message.c_str());
        }
        asked_.reset();
    }
    if (Clock::now() >= ask_at_)
    {
        const bool there = client_->service_is_ready();
        if (there)
        {
            ask(pace_, hold_s_);
            held_ = true;
        }
        // Renewed well before it runs out; a canopy that comes up later is asked soon after.
        ask_at_ = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                     std::chrono::duration<double>(there ? 0.5 * hold_s_ : 1.0));
    }
    const BT::NodeStatus child = child_node_->executeTick();
    if (BT::isStatusCompleted(child) || child == BT::NodeStatus::SKIPPED)
    {
        resetChild();
        letGo();
    }
    return child;
}

void WithPace::halt()
{
    letGo();
    BT::DecoratorNode::halt();
}

void WithPace::ask(const std::string& pace, double for_s)
{
    auto request   = std::make_shared<SetPace::Request>();
    request->robot = robot_;
    request->pace  = pace;
    request->for_s = static_cast<float>(for_s);
    if (asked_)
    {
        client_->remove_pending_request(asked_->request_id);
    }
    asked_.emplace(client_->async_send_request(request));
}

void WithPace::letGo()
{
    if (std::exchange(held_, false))
    {
        ask(SetPace::Request::AUTO, 0.0);
    }
}

}  // namespace canopy_behaviors
