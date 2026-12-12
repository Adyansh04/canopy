/**
 * @file plugin.cpp
 * @brief The plugin library's entry point: Nav2's tree engine and BT.CPP's registerFromPlugin load
 *        canopy's nodes from here, each on the node the tree's root blackboard holds.
 */

#include <behaviortree_cpp/bt_factory.h>

#include "canopy_behaviors/nodes.hpp"

BT_REGISTER_NODES(factory) { canopy_behaviors::registerNodes(factory); }
