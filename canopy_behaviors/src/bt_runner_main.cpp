/**
 * @file bt_runner_main.cpp
 * @brief canopy_bt_runner: runs one tree with Nav2's tree engine until it finishes.
 * @details Loads the plugin libraries named in `plugin_lib_names` (canopy's nodes and Nav2's), puts
 * the runner's node and Nav2's timing entries on the root blackboard with the `blackboard`
 * parameter's `key=value` strings, and ticks the tree in `tree_file` to the end. Exits 0 when the
 * tree succeeds, 1 when it fails, 2 when stopped and 3 when it cannot be loaded.
 *
 *   ros2 run canopy_behaviors canopy_bt_runner --ros-args --params-file config/runner.yaml \
 *     -p tree_file:=$(ros2 pkg prefix canopy_behaviors)/share/canopy_behaviors/trees/explore.xml
 */

#include <behaviortree_cpp/blackboard.h>

#include <chrono>
#include <exception>
#include <memory>
#include <nav2_behavior_tree/behavior_tree_engine.hpp>
#include <nav2_ros_common/lifecycle_node.hpp>
#include <rclcpp/rclcpp.hpp>
#include <string>
#include <vector>

namespace
{

/// Runs the tree the parameters name on @p node; the exit code main returns.
int run(const nav2::LifecycleNode::SharedPtr& node)
{
    const auto tree_file = node->declare_parameter<std::string>("tree_file", "");
    const auto plugins   = node->declare_parameter<std::vector<std::string>>(
        "plugin_lib_names",
        std::vector<std::string>{ "canopy_behaviors_bt_nodes" });
    const auto entries =
        node->declare_parameter<std::vector<std::string>>("blackboard", std::vector<std::string>{});
    const std::chrono::milliseconds loop(node->declare_parameter<int>("bt_loop_duration_ms", 10));
    const std::chrono::milliseconds server_timeout(
        node->declare_parameter<int>("server_timeout_ms", 20));
    const std::chrono::milliseconds wait_for_service(
        node->declare_parameter<int>("wait_for_service_timeout_ms", 1000));
    const std::chrono::milliseconds cancel_timeout(
        node->declare_parameter<int>("cancel_timeout_ms", 50));
    nav2_behavior_tree::BehaviorTreeEngine engine(plugins, node);
    auto                                   blackboard = BT::Blackboard::create();
    blackboard->set<nav2::LifecycleNode::SharedPtr>("node", node);
    blackboard->set<std::chrono::milliseconds>("bt_loop_duration", loop);
    blackboard->set<std::chrono::milliseconds>("server_timeout", server_timeout);
    blackboard->set<std::chrono::milliseconds>("wait_for_service_timeout", wait_for_service);
    blackboard->set<std::chrono::milliseconds>("cancel_timeout", cancel_timeout);
    for (const std::string& entry : entries)
    {
        const auto equals = entry.find('=');
        if (equals == std::string::npos || equals == 0)
        {
            RCLCPP_ERROR(node->get_logger(), "blackboard entry '%s' is not key=value", entry.c_str());
            return 3;
        }
        blackboard->set<std::string>(entry.substr(0, equals), entry.substr(equals + 1));
    }
    BT::Tree tree = engine.createTreeFromFile(tree_file, blackboard);
    RCLCPP_INFO(node->get_logger(), "running %s", tree_file.c_str());
    const auto status = engine.run(&tree, [] {}, [] { return !rclcpp::ok(); }, loop);
    engine.haltAllActions(tree);
    int code = 2;
    if (status == nav2_behavior_tree::BtStatus::SUCCEEDED)
    {
        code = 0;
    }
    else if (status == nav2_behavior_tree::BtStatus::FAILED)
    {
        code = 1;
    }
    RCLCPP_INFO(node->get_logger(), "the tree ended: exit code %d", code);
    return code;
}

}  // namespace

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    int code = 3;
    try
    {
        code = run(std::make_shared<nav2::LifecycleNode>("canopy_bt_runner"));
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR(rclcpp::get_logger("canopy_bt_runner"), "cannot run the tree: %s", error.what());
    }
    rclcpp::shutdown();
    return code;
}
