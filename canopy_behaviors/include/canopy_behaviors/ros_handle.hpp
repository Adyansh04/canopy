#ifndef CANOPY_BEHAVIORS__ROS_HANDLE_HPP_
#define CANOPY_BEHAVIORS__ROS_HANDLE_HPP_

/**
 * @file ros_handle.hpp
 * @brief The ROS node a tree node makes its clients on, from a plain node or from Nav2's.
 */

#include <behaviortree_cpp/blackboard.h>

#include <memory>
#include <rclcpp/node_interfaces/node_base_interface.hpp>
#include <rclcpp/node_interfaces/node_clock_interface.hpp>
#include <rclcpp/node_interfaces/node_graph_interface.hpp>
#include <rclcpp/node_interfaces/node_logging_interface.hpp>
#include <rclcpp/node_interfaces/node_parameters_interface.hpp>
#include <rclcpp/node_interfaces/node_services_interface.hpp>
#include <rclcpp/node_interfaces/node_topics_interface.hpp>
#include <rclcpp/node_interfaces/node_waitables_interface.hpp>

namespace canopy_behaviors
{

/**
 * @brief The interfaces of one ROS node that a tree node needs for its clients.
 * @details Taken from an `rclcpp::Node` or a `nav2::LifecycleNode` alike, so the same tree nodes
 * run in Nav2's tree engine and in any other runner.
 */
struct RosHandle
{
    rclcpp::node_interfaces::NodeBaseInterface::SharedPtr       base;
    rclcpp::node_interfaces::NodeGraphInterface::SharedPtr      graph;
    rclcpp::node_interfaces::NodeServicesInterface::SharedPtr   services;
    rclcpp::node_interfaces::NodeLoggingInterface::SharedPtr    logging;
    rclcpp::node_interfaces::NodeWaitablesInterface::SharedPtr  waitables;
    rclcpp::node_interfaces::NodeClockInterface::SharedPtr      clock;
    rclcpp::node_interfaces::NodeTopicsInterface::SharedPtr     topics;
    rclcpp::node_interfaces::NodeParametersInterface::SharedPtr parameters;

    /// The handle of @p node, a node of any rclcpp node type.
    template <typename NodeT>
    [[nodiscard]] static RosHandle of(const std::shared_ptr<NodeT>& node)
    {
        return { .base       = node->get_node_base_interface(),
                 .graph      = node->get_node_graph_interface(),
                 .services   = node->get_node_services_interface(),
                 .logging    = node->get_node_logging_interface(),
                 .waitables  = node->get_node_waitables_interface(),
                 .clock      = node->get_node_clock_interface(),
                 .topics     = node->get_node_topics_interface(),
                 .parameters = node->get_node_parameters_interface() };
    }
};

/**
 * @brief The node a runner left under `node` on the tree's root blackboard.
 * @details Nav2's tree engine leaves its `nav2::LifecycleNode` there; another runner may leave an
 * `rclcpp::Node`.
 *
 * @param blackboard Any blackboard of the tree.
 * @return Its handle.
 *
 * @throws BT::RuntimeError When the root blackboard holds neither under `node`.
 */
[[nodiscard]] RosHandle rosHandleFrom(const BT::Blackboard& blackboard);

}  // namespace canopy_behaviors

#endif  // CANOPY_BEHAVIORS__ROS_HANDLE_HPP_
