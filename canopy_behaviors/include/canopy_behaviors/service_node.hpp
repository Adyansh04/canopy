#ifndef CANOPY_BEHAVIORS__SERVICE_NODE_HPP_
#define CANOPY_BEHAVIORS__SERVICE_NODE_HPP_

/**
 * @file service_node.hpp
 * @brief A tree node that calls one ROS service without blocking the tick.
 */

#include <behaviortree_cpp/action_node.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <future>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <string>
#include <utility>

#include "canopy_behaviors/explained.hpp"
#include "canopy_behaviors/ros_handle.hpp"

namespace canopy_behaviors
{

/**
 * @class ServiceNode
 * @brief Calls a service and turns its answer into the node's status, a tick at a time.
 * @details The client lives in a callback group of its own, spun by the node itself on each tick,
 * so the runner need not spin anything. The request goes out once the server is there; until
 * `timeout_s` from the first tick the node waits for the server, for the answer and for each
 * retry judge() asks for. A server that is not there is waited for no longer than
 * `server_timeout_s`, for a tree that goes on without it. A halt forgets the pending request.
 *
 * Ports of every service node: `service_name`, `timeout_s` and `server_timeout_s` (in) and
 * `message` (out, the answer's text or why there was none).
 *
 * @tparam ServiceT The service type.
 */
template <typename ServiceT>
class ServiceNode : public BT::StatefulActionNode, public Explained
{
public:
    using Request  = typename ServiceT::Request;
    using Response = typename ServiceT::Response;

    /**
     * @param name    The node's name in the tree.
     * @param config  Its ports and blackboard.
     * @param ros     The node to make the client on; when empty, the one under the root
     *                blackboard's `node`.
     */
    ServiceNode(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros)
      : BT::StatefulActionNode(name, config)
      , ros_(ros ? std::move(*ros) : rosHandleFrom(*config.blackboard))
      , group_(ros_.base->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false))
    {
        executor_.add_callback_group(group_, ros_.base);
    }

    /// The ports every service node has, with the default service name, and @p more.
    static BT::PortsList basicPorts(const std::string& default_service, BT::PortsList more)
    {
        more.insert(
            BT::InputPort<std::string>("service_name", default_service, "The service to call."));
        more.insert(BT::InputPort<double>(
            "timeout_s",
            30.0,
            "How long to wait for the server, its answer and any retries, s; the node fails "
            "then."));
        more.insert(BT::InputPort<double>(
            "server_timeout_s",
            0.0,
            "How long to wait for a server that is not there, s; 0 for timeout_s."));
        more.insert(
            BT::OutputPort<std::string>("message", "The answer's text, or why there was none."));
        return more;
    }

    BT::NodeStatus onStart() override
    {
        const auto service = getInput<std::string>("service_name");
        if (!service || service->empty())
        {
            return fail("no service_name");
        }
        if (client_ == nullptr || client_->get_service_name() != *service)
        {
            client_ = rclcpp::create_client<ServiceT>(
                ros_.base,
                ros_.graph,
                ros_.services,
                *service,
                rclcpp::ServicesQoS(),
                group_);
        }
        setFailureText({});
        request_ = std::make_shared<Request>();
        if (std::string problem = fill(*request_); !problem.empty())
        {
            return fail(problem);
        }
        const auto after = [](double seconds) {
            return Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                      std::chrono::duration<double>(std::max(seconds, 0.0)));
        };
        const double timeout_s = getInput<double>("timeout_s").value_or(30.0);
        const double server_s  = getInput<double>("server_timeout_s").value_or(0.0);
        deadline_              = after(timeout_s);
        server_deadline_       = server_s > 0.0 ? after(std::min(server_s, timeout_s)) : deadline_;
        send_at_               = Clock::now();
        pending_.reset();
        waiting_for_.clear();
        return onRunning();
    }

    BT::NodeStatus onRunning() override
    {
        executor_.spin_some(std::chrono::nanoseconds(0));
        if (pending_)
        {
            if (pending_->future.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            {
                return Clock::now() < deadline_ ? BT::NodeStatus::RUNNING :
                                                  fail(std::format(
                                                      "{} did not answer in time",
                                                      client_->get_service_name()));
            }
            const auto response = pending_->future.get();
            pending_.reset();
            const BT::NodeStatus status = judge(*response);
            if (status != BT::NodeStatus::RUNNING)
            {
                return status;
            }
            send_at_ = Clock::now() + retryAfter();
        }
        if (Clock::now() >= server_deadline_ && !client_->service_is_ready())
        {
            return fail(std::format("{} is not there", client_->get_service_name()));
        }
        if (Clock::now() >= deadline_)
        {
            return fail(std::format(
                "{} kept asking to wait{}",
                client_->get_service_name(),
                waiting_for_.empty() ? "" : ": " + waiting_for_));
        }
        if (Clock::now() >= send_at_ && client_->service_is_ready())
        {
            pending_.emplace(client_->async_send_request(request_));
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override
    {
        if (pending_)
        {
            client_->remove_pending_request(pending_->request_id);
            pending_.reset();
        }
    }

protected:
    using Clock = std::chrono::steady_clock;

    /// Fills @p request from the ports; returns why it cannot be sent, or nothing.
    virtual std::string fill(Request& request) = 0;

    /// The node's status for @p response: RUNNING asks again after retryAfter().
    virtual BT::NodeStatus judge(const Response& response) = 0;

    /// How long to wait before asking again when judge() said RUNNING.
    [[nodiscard]] virtual Clock::duration retryAfter() const { return std::chrono::seconds(1); }

    /// Keeps @p reason, the service's answer when it asked to wait, for the failure should the
    /// node run out of time waiting.
    void waitingFor(std::string reason) { waiting_for_ = std::move(reason); }

    /// Logs @p why, sets `message` and the failure text to it and fails.
    BT::NodeStatus fail(const std::string& why)
    {
        RCLCPP_WARN(ros_.logging->get_logger(), "[%s] %s", name().c_str(), why.c_str());
        setOutput("message", why);
        setFailureText(why);
        return BT::NodeStatus::FAILURE;
    }

    [[nodiscard]] const RosHandle& ros() const { return ros_; }

private:
    RosHandle                                                            ros_;
    rclcpp::CallbackGroup::SharedPtr                                     group_;
    rclcpp::executors::SingleThreadedExecutor                            executor_;
    typename rclcpp::Client<ServiceT>::SharedPtr                         client_;
    std::shared_ptr<Request>                                             request_;
    std::optional<typename rclcpp::Client<ServiceT>::FutureAndRequestId> pending_;
    Clock::time_point                                                    deadline_;
    Clock::time_point                                                    server_deadline_;
    Clock::time_point                                                    send_at_;
    std::string                                                          waiting_for_;
};

}  // namespace canopy_behaviors

#endif  // CANOPY_BEHAVIORS__SERVICE_NODE_HPP_
