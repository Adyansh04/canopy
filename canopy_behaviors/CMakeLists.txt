cmake_minimum_required(VERSION 3.16)
project(canopy_behaviors)

include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/canopy_common.cmake)

find_package(ament_cmake REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(canopy_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_behavior_tree REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav2_ros_common REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)

# The nodes, for runners that link them and register them with a node of their own.
add_library(canopy_behaviors SHARED
  src/look_around.cpp
  src/look_stop.cpp
  src/registration.cpp
  src/ros_handle.cpp
  src/service_nodes.cpp
  src/with_pace.cpp
)
canopy_target_defaults(canopy_behaviors)
target_link_libraries(canopy_behaviors PUBLIC
  behaviortree_cpp::behaviortree_cpp
  nav2_ros_common::nav2_ros_common
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  ${canopy_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav2_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
)

# The same nodes as a BT.CPP plugin, for Nav2's tree engine and registerFromPlugin.
add_library(canopy_behaviors_bt_nodes SHARED src/plugin.cpp)
canopy_target_defaults(canopy_behaviors_bt_nodes)
target_link_libraries(canopy_behaviors_bt_nodes PRIVATE canopy_behaviors)
target_compile_definitions(canopy_behaviors_bt_nodes PRIVATE BT_PLUGIN_EXPORT)

add_executable(canopy_bt_runner src/bt_runner_main.cpp)
canopy_target_defaults(canopy_bt_runner)
target_link_libraries(canopy_bt_runner PRIVATE
  behaviortree_cpp::behaviortree_cpp
  nav2_behavior_tree::nav2_behavior_tree
  nav2_ros_common::nav2_ros_common
  rclcpp::rclcpp
)

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch trees DESTINATION share/${PROJECT_NAME})
install(TARGETS canopy_behaviors canopy_behaviors_bt_nodes
  EXPORT export_${PROJECT_NAME} DESTINATION lib)
install(TARGETS canopy_bt_runner DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_gmock REQUIRED)

  # Each node against stub services and a stub spin server: no canopy, no Nav2.
  ament_add_gmock(test_nodes test/test_nodes.cpp TIMEOUT 120)
  target_link_libraries(test_nodes canopy_behaviors)

  find_package(launch_testing_ament_cmake REQUIRED)
  # The runner and the explore tree against a stub canopy and stub Nav2 actions.
  add_launch_test(test/test_explore_tree.launch.py TARGET test_explore_tree TIMEOUT 180)

  canopy_add_lint_tests()
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(
  behaviortree_cpp
  canopy_msgs
  geometry_msgs
  nav2_msgs
  nav2_ros_common
  rclcpp
  rclcpp_action
  std_msgs
  std_srvs
)

ament_package()
