#ifndef CANOPY_BEHAVIORS__NODES_HPP_
#define CANOPY_BEHAVIORS__NODES_HPP_

/**
 * @file nodes.hpp
 * @brief canopy's tree nodes and their registration.
 */

#include <behaviortree_cpp/action_node.h>
#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/decorator_node.h>

#include <canopy_msgs/srv/find_objects.hpp>
#include <canopy_msgs/srv/get_approach_pose.hpp>
#include <canopy_msgs/srv/look_now.hpp>
#include <canopy_msgs/srv/next_viewpoint.hpp>
#include <canopy_msgs/srv/report_handling.hpp>
#include <canopy_msgs/srv/report_viewpoint.hpp>
#include <canopy_msgs/srv/set_pace.hpp>
#include <chrono>
#include <nav2_msgs/action/spin.hpp>
#include <optional>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <string>
#include <vector>

#include "canopy_behaviors/explained.hpp"
#include "canopy_behaviors/look_stop.hpp"
#include "canopy_behaviors/ros_handle.hpp"
#include "canopy_behaviors/service_node.hpp"

namespace canopy_behaviors
{

/**
 * @class NextViewpoint
 * @brief Asks canopy where to stand and look next.
 * @details Succeeds with a viewpoint, or when canopy says the robot is stuck (`outcome` stuck:
 * move it off before asking again). Fails when canopy is done, which ends a viewpoint loop, with
 * `target_id` the find of a search; when canopy refuses the request (`outcome` error); and when it
 * never answers. While canopy cannot plan yet (no map or pose) it asks again every `retry_s`.
 */
class NextViewpoint : public ServiceNode<canopy_msgs::srv::NextViewpoint>
{
public:
    NextViewpoint(
        const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

private:
    std::string                   fill(Request& request) override;
    BT::NodeStatus                judge(const Response& response) override;
    [[nodiscard]] Clock::duration retryAfter() const override;
};

/**
 * @class ReportViewpoint
 * @brief Tells canopy whether the robot reached a viewpoint, so it plans around the ones it cannot.
 */
class ReportViewpoint : public ServiceNode<canopy_msgs::srv::ReportViewpoint>
{
public:
    ReportViewpoint(
        const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

private:
    std::string    fill(Request& request) override;
    BT::NodeStatus judge(const Response& response) override;
};

/**
 * @class FindObjects
 * @brief Asks canopy for the objects a query names; succeeds when it found any.
 */
class FindObjects : public ServiceNode<canopy_msgs::srv::FindObjects>
{
public:
    FindObjects(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

private:
    std::string    fill(Request& request) override;
    BT::NodeStatus judge(const Response& response) override;
};

/**
 * @class GetApproachPose
 * @brief Asks canopy where to stand to reach an object or the middle of a room.
 */
class GetApproachPose : public ServiceNode<canopy_msgs::srv::GetApproachPose>
{
public:
    GetApproachPose(
        const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

private:
    std::string    fill(Request& request) override;
    BT::NodeStatus judge(const Response& response) override;
};

/**
 * @class LookNow
 * @brief Has canopy look at what the cameras show now and update the world from it.
 * @details For a robot that stands at a table, or has just put something down. Runs until what is
 * in view is settled, a few seconds with the robot standing still, and hands on the ids of what it
 * saw and of what appeared, moved or is gone. Fails when no look came about: the robot kept
 * moving, or no detector answered.
 */
class LookNow : public ServiceNode<canopy_msgs::srv::LookNow>
{
public:
    LookNow(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

private:
    std::string    fill(Request& request) override;
    BT::NodeStatus judge(const Response& response) override;
};

/**
 * @class ReportPicked
 * @brief Tells canopy that a hand has taken an object, which is off the map from then on.
 * @details The object goes by its id in the world, or by words: the best match within reach of the
 * hand, or a new object under them.
 */
class ReportPicked : public ServiceNode<canopy_msgs::srv::ReportHandling>
{
public:
    ReportPicked(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

private:
    std::string    fill(Request& request) override;
    BT::NodeStatus judge(const Response& response) override;
};

/**
 * @class ReportPlaced
 * @brief Tells canopy that a hand has put down what it held, or lost it.
 * @details The object stands under the hand from then on, under the id it had. Fails when canopy
 * was not told that the hand holds anything.
 */
class ReportPlaced : public ServiceNode<canopy_msgs::srv::ReportHandling>
{
public:
    ReportPlaced(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

private:
    std::string    fill(Request& request) override;
    BT::NodeStatus judge(const Response& response) override;
};

/**
 * @class WithPace
 * @brief Holds how often canopy looks while its child runs: closely (explore) or now and then
 *        (routine), whatever canopy would pick by itself.
 * @details Asks canopy on the first tick, renews the hold before it runs out, and lets canopy pick
 * again when the child ends or is halted. A tree that dies holds nothing for longer than `hold_s`.
 * The child runs whether canopy is there or not, and its status is the node's.
 */
class WithPace : public BT::DecoratorNode, public Explained
{
public:
    WithPace(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

    void halt() override;

private:
    using Clock   = std::chrono::steady_clock;
    using SetPace = canopy_msgs::srv::SetPace;

    BT::NodeStatus tick() override;
    /// Asks canopy to hold @p pace for @p for_s; the next tick logs a refusal.
    void ask(const std::string& pace, double for_s);
    /// Lets canopy pick again, if it was asked to hold a pace.
    void letGo();

    RosHandle                                 ros_;
    rclcpp::CallbackGroup::SharedPtr          group_;
    rclcpp::executors::SingleThreadedExecutor executor_;
    rclcpp::Client<SetPace>::SharedPtr        client_;
    std::string                               pace_;
    std::string                               robot_;
    double                                    hold_s_ = 0.0;
    Clock::time_point                         ask_at_;
    bool                                      held_ = false;
    // The last request, until its answer is read.
    std::optional<rclcpp::Client<SetPace>::FutureAndRequestId> asked_;
};

/**
 * @class WorldTrigger
 * @brief Calls one of canopy's trigger services, such as `save` or `clean_up`; succeeds when it
 *        reports success.
 */
class WorldTrigger : public ServiceNode<std_srvs::srv::Trigger>
{
public:
    WorldTrigger(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);

    /// The ports, with @p default_service as the service to call.
    static BT::PortsList portsFor(const std::string& default_service);

private:
    std::string    fill(Request& request) override;
    BT::NodeStatus judge(const Response& response) override;
};

/// The ports of a stop to look: how long at most, and where canopy says that it has looked.
BT::PortsList dwellPorts();

/**
 * @class Dwell
 * @brief Stands until canopy has a still view from each of the robot's cameras, `dwell_s` at most.
 * @details For a tree that turns the robot with nodes of its own, after each turn. Always succeeds.
 */
class Dwell : public BT::StatefulActionNode
{
public:
    Dwell(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

    BT::NodeStatus onStart() override;
    BT::NodeStatus onRunning() override;
    void           onHalted() override {}

private:
    RosHandle                                 ros_;
    rclcpp::CallbackGroup::SharedPtr          group_;
    rclcpp::executors::SingleThreadedExecutor executor_;
    LookStop                                  stop_;
};

/**
 * @class LookAround
 * @brief Faces each heading of a viewpoint in turn with Nav2's spin action, dwelling at each as
 *        Dwell does.
 * @details Starts facing the first heading, as walking to next_viewpoint's pose leaves the robot,
 * and turns by the difference to each next one. A turn Nav2 does not finish is logged and the
 * look goes on from wherever it stopped. A halt cancels the turn under way.
 */
class LookAround : public BT::StatefulActionNode, public Explained
{
public:
    using Spin = nav2_msgs::action::Spin;

    LookAround(const std::string& name, const BT::NodeConfig& config, std::optional<RosHandle> ros);
    static BT::PortsList providedPorts();

    BT::NodeStatus onStart() override;
    BT::NodeStatus onRunning() override;
    void           onHalted() override;

private:
    using Clock = std::chrono::steady_clock;

    /// Stands at the heading faced now.
    void dwell();
    /// Sends the turn to heading @p index; false when the spin server is not there in time.
    bool turnTo(std::size_t index);

    RosHandle                                 ros_;
    rclcpp::CallbackGroup::SharedPtr          group_;
    rclcpp::executors::SingleThreadedExecutor executor_;
    rclcpp_action::Client<Spin>::SharedPtr    client_;
    std::string                               action_;  // The client's action name.
    std::vector<double>                       headings_;
    std::size_t                               next_ = 0;  // The heading to turn to after the dwell.
    LookStop                                  stop_;
    std::string                               looked_;      // canopy's topic that ends a dwell,
    std::string                               base_frame_;  // and whose looks count.
    double                                    dwell_s_ = 0.0;
    Clock::duration                           allowance_{};
    std::shared_future<rclcpp_action::ClientGoalHandle<Spin>::SharedPtr>     goal_;
    rclcpp_action::ClientGoalHandle<Spin>::SharedPtr                         handle_;
    std::shared_future<rclcpp_action::ClientGoalHandle<Spin>::WrappedResult> result_;
};

/**
 * @brief Registers every canopy node with @p factory, on @p ros or, when it is empty, on the node
 *        each tree leaves under its root blackboard's `node`.
 * @details Registers NextViewpoint, ReportViewpoint, FindObjects, GetApproachPose, LookNow,
 * ReportPicked, ReportPlaced, WithPace, SaveWorld, CleanUpWorld, LookAround and Dwell.
 */
void registerNodes(BT::BehaviorTreeFactory& factory, const std::optional<RosHandle>& ros = {});

}  // namespace canopy_behaviors

#endif  // CANOPY_BEHAVIORS__NODES_HPP_
