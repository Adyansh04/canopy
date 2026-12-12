/**
 * @file ros_handle.cpp
 * @brief The node under the root blackboard's `node`, of either kind a runner leaves there.
 */

#include "canopy_behaviors/ros_handle.hpp"

#include <behaviortree_cpp/exceptions.h>

#include <nav2_ros_common/lifecycle_node.hpp>
#include <rclcpp/node.hpp>
#include <typeinfo>

namespace canopy_behaviors
{

RosHandle rosHandleFrom(const BT::Blackboard& blackboard)
{
    // A subtree's own blackboard need not see the root's entries.
    const auto entry = blackboard.rootBlackboard()->getAnyLocked("node");
    if (entry && entry->type() == typeid(nav2::LifecycleNode::SharedPtr))
    {
        if (const auto node = entry->cast<nav2::LifecycleNode::SharedPtr>())
        {
            return RosHandle::of(node);
        }
    }
    if (entry && entry->type() == typeid(rclcpp::Node::SharedPtr))
    {
        if (const auto node = entry->cast<rclcpp::Node::SharedPtr>())
        {
            return RosHandle::of(node);
        }
    }
    throw BT::RuntimeError(
        "canopy_behaviors: the root blackboard holds no rclcpp::Node or nav2::LifecycleNode under "
        "'node'; leave one there, or register the nodes with a node of their own");
}

}  // namespace canopy_behaviors
