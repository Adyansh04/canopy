cmake_minimum_required(VERSION 3.16)
project(canopy)

include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/canopy_common.cmake)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(canopy_msgs REQUIRED)
find_package(canopy_perception REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)

# The algorithms, free of ROS so the unit tests run in milliseconds.
add_library(canopy_core
  src/describe/describe_scheduler.cpp
  src/describe/object_crops.cpp
  src/frames/keyframes.cpp
  src/frames/look.cpp
  src/frames/pace.cpp
  src/frames/stillness.cpp
  src/map/coverage_credit.cpp
  src/map/coverage_map.cpp
  src/map/grid.cpp
  src/map/wall_layers.cpp
  src/metrics/latency_histogram.cpp
  src/objects/existence_belief.cpp
  src/objects/expected_place.cpp
  src/objects/frame_alignment.cpp
  src/objects/move_matching.cpp
  src/objects/object_cleanup.cpp
  src/objects/object_footprints.cpp
  src/objects/object_fusion.cpp
  src/objects/object_handling.cpp
  src/objects/object_history.cpp
  src/objects/object_map.cpp
  src/objects/object_moves.cpp
  src/objects/object_views.cpp
  src/query/change_report.cpp
  src/query/object_query.cpp
  src/objects/object_search.cpp
  src/objects/object_telling.cpp
  src/objects/passers.cpp
  src/objects/ray_clearing.cpp
  src/objects/target_tracker.cpp
  src/observations/box_sampling.cpp
  src/observations/camera_lift.cpp
  src/observations/colour_signature.cpp
  src/observations/hidden_area.cpp
  src/observations/observation_batch.cpp
  src/planning/approach_pose.cpp
  src/planning/candidates.cpp
  src/planning/cost.cpp
  src/planning/coverage_pass.cpp
  src/planning/coverage_round.cpp
  src/planning/frontier_pass.cpp
  src/planning/gain.cpp
  src/planning/pocket_looks.cpp
  src/planning/route_graph.cpp
  src/planning/second_look.cpp
  src/planning/tour.cpp
  src/planning/travel_field.cpp
  src/planning/unknown_space.cpp
  src/planning/view_prediction.cpp
  src/planning/viewpoint_planner.cpp
  src/registry/params.cpp
  src/rooms/drawn_rooms.cpp
  src/rooms/room_matching.cpp
  src/rooms/room_model.cpp
  src/rooms/room_outlines.cpp
  src/rooms/room_persistence.cpp
  src/rooms/room_regions.cpp
  src/rooms/room_segmentation.cpp
  src/rooms/room_typing.cpp
  src/rooms/room_uses.cpp
  src/store/route_graph_file.cpp
  src/store/view_store.cpp
  src/store/whole_file.cpp
  src/store/world_load.cpp
  src/store/scene_graph.cpp
  src/store/world_render.cpp
  src/store/world_save.cpp
  src/store/world_store.cpp
  src/store/world_times.cpp
  src/strategies/registry.cpp
  src/strategies/reverify.cpp
  src/strategies/room_claims.cpp
  src/strategies/room_by_room.cpp
  src/strategies/target_search.cpp
  src/strategies/two_pass.cpp
  src/world/world_snapshot.cpp
)
canopy_target_defaults(canopy_core)
target_link_libraries(canopy_core PUBLIC
  Eigen3::Eigen
  opencv_core
  opencv_imgcodecs
  opencv_imgproc
  yaml-cpp
)
# The scene graph's and the route graph's JSON stay inside canopy_core.
target_link_libraries(canopy_core PRIVATE nlohmann_json::nlohmann_json)

add_library(canopy_node
  src/node/detections.cpp
  src/node/handling.cpp
  src/node/looks.cpp
  src/node/markers.cpp
  src/node/parameters.cpp
  src/node/passing.cpp
  src/node/persistence.cpp
  src/node/publishing.cpp
  src/node/rooms.cpp
  src/node/sensing.cpp
  src/node/services.cpp
  src/node/source_input.cpp
  src/node/sources/detections_3d.cpp
  src/node/sources/observations_3d.cpp
  src/node/sources/scan_view.cpp
  src/node/sources/source_adapter.cpp
  src/node/structure.cpp
  src/node/tracking.cpp
  src/node/viewpoints.cpp
  src/node/changes.cpp
  src/node/views.cpp
  src/node/worker.cpp
  src/node/world_model_node.cpp
)
canopy_target_defaults(canopy_node)
target_link_libraries(canopy_node PUBLIC
  canopy_core
  canopy_perception::canopy_perception_core
  opencv_imgcodecs
  rclcpp::rclcpp
  rclcpp_components::component
  rclcpp_lifecycle::rclcpp_lifecycle
  tf2_ros::tf2_ros
  tf2_eigen::tf2_eigen
  ${canopy_msgs_TARGETS}
  ${diagnostic_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${lifecycle_msgs_TARGETS}
  ${nav2_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${vision_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${visualization_msgs_TARGETS}
)

# canopy's LTTng-UST tracepoints (include/canopy/node/detail/tracing.hpp): off unless asked for, as
# they need liblttng-ust-dev; without them the trace calls compile to nothing.
option(CANOPY_TRACING "Build canopy's LTTng-UST tracepoints" OFF)
if(CANOPY_TRACING)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(LTTNG_UST REQUIRED IMPORTED_TARGET lttng-ust)
  target_sources(canopy_node PRIVATE src/node/tracing_provider.c)
  target_compile_definitions(canopy_node PUBLIC CANOPY_TRACING)
  target_link_libraries(canopy_node PUBLIC PkgConfig::LTTNG_UST)
endif()

# Loadable into a component container, beside the sources it reads, as well as run on its own.
rclcpp_components_register_nodes(canopy_node "canopy::WorldModelNode")

add_executable(world_model src/node/world_model_main.cpp)
canopy_target_defaults(world_model)
target_link_libraries(world_model PUBLIC canopy_node)

add_executable(make_route_graph tools/make_route_graph.cpp)
canopy_target_defaults(make_route_graph)
target_link_libraries(make_route_graph PRIVATE canopy_core)

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch schema DESTINATION share/${PROJECT_NAME})
install(TARGETS canopy_core canopy_node EXPORT export_${PROJECT_NAME} DESTINATION lib)
# Exported, so another package's build can lay the lanes of the maps it ships.
install(TARGETS make_route_graph EXPORT export_${PROJECT_NAME} DESTINATION lib/${PROJECT_NAME})
install(TARGETS world_model DESTINATION lib/${PROJECT_NAME})
install(
  PROGRAMS
    scripts/track_run.py
    scripts/snapshot_map.py
    scripts/upgrade_world.py
  DESTINATION lib/${PROJECT_NAME})

# Timings, not tests: -DCANOPY_BENCHMARKS=ON, then run bench_canopy from the build directory.
# Needs Google Benchmark (libbenchmark-dev, in the dev image).
option(CANOPY_BENCHMARKS "Build the benchmarks in bench/" OFF)
if(CANOPY_BENCHMARKS)
  find_package(benchmark REQUIRED)
  add_executable(bench_canopy bench/bench_fusion.cpp bench/bench_planning.cpp bench/bench_query.cpp)
  canopy_target_defaults(bench_canopy)
  target_compile_definitions(bench_canopy PRIVATE
    CANOPY_BENCH_MAPS="${CMAKE_CURRENT_SOURCE_DIR}/test/maps"
    CANOPY_BENCH_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/config")
  target_link_libraries(bench_canopy PRIVATE
    canopy_core opencv_imgcodecs benchmark::benchmark benchmark::benchmark_main)
endif()

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_gmock REQUIRED)

  ament_add_gmock(test_room_segmentation test/test_room_segmentation.cpp)
  target_link_libraries(test_room_segmentation canopy_core opencv_imgcodecs)
  target_compile_definitions(test_room_segmentation PRIVATE
    CANOPY_TEST_MAPS="${CMAKE_CURRENT_SOURCE_DIR}/test/maps")

  ament_add_gmock(test_object_cleanup test/test_object_cleanup.cpp TIMEOUT 120)
  target_link_libraries(test_object_cleanup canopy_core)

  ament_add_gmock(test_object_footprints test/test_object_footprints.cpp TIMEOUT 120)
  target_link_libraries(test_object_footprints canopy_core)

  ament_add_gmock(test_object_fusion test/test_object_fusion.cpp TIMEOUT 120)
  target_link_libraries(test_object_fusion canopy_core)

  ament_add_gmock(test_measured_boxes test/test_measured_boxes.cpp TIMEOUT 120)
  target_link_libraries(test_measured_boxes canopy_core)

  ament_add_gmock(test_object_handling test/test_object_handling.cpp TIMEOUT 120)
  target_link_libraries(test_object_handling canopy_core)

  ament_add_gmock(test_object_history test/test_object_history.cpp TIMEOUT 120)
  target_link_libraries(test_object_history canopy_core)

  ament_add_gmock(test_object_map test/test_object_map.cpp TIMEOUT 120)
  target_link_libraries(test_object_map canopy_core)

  ament_add_gmock(test_room_model test/test_room_model.cpp)
  target_link_libraries(test_room_model canopy_core opencv_imgcodecs)
  target_compile_definitions(test_room_model PRIVATE
    CANOPY_TEST_MAPS="${CMAKE_CURRENT_SOURCE_DIR}/test/maps"
    CANOPY_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")

  ament_add_gmock(test_object_crops test/test_object_crops.cpp)
  target_link_libraries(test_object_crops canopy_core)
  ament_add_gmock(test_describe_scheduler test/test_describe_scheduler.cpp)
  target_link_libraries(test_describe_scheduler canopy_core)

  ament_add_gmock(test_unknown_space test/test_unknown_space.cpp)
  target_link_libraries(test_unknown_space canopy_core)

  ament_add_gmock(test_object_search test/test_object_search.cpp)
  target_link_libraries(test_object_search canopy_core)

  ament_add_gmock(test_wall_layers test/test_wall_layers.cpp)
  target_link_libraries(test_wall_layers canopy_core)

  ament_add_gmock(test_keyframes test/test_keyframes.cpp)
  target_link_libraries(test_keyframes canopy_core)

  ament_add_gmock(test_look test/test_look.cpp)
  target_link_libraries(test_look canopy_core)

  ament_add_gmock(test_pending test/test_pending.cpp)
  target_include_directories(test_pending PRIVATE include)
  target_link_libraries(test_pending rclcpp::rclcpp ${vision_msgs_TARGETS})

  ament_add_gmock(test_pace test/test_pace.cpp)
  target_link_libraries(test_pace canopy_core)

  ament_add_gmock(test_latency_histogram test/test_latency_histogram.cpp)
  target_link_libraries(test_latency_histogram canopy_core)

  ament_add_gmock(test_worker test/test_worker.cpp)
  target_link_libraries(test_worker canopy_node)

  ament_add_gmock(test_world_snapshot test/test_world_snapshot.cpp)
  target_link_libraries(test_world_snapshot canopy_core)

  ament_add_gmock(test_existence_belief test/test_existence_belief.cpp)
  target_link_libraries(test_existence_belief canopy_core)
  ament_add_gmock(test_passers test/test_passers.cpp)
  target_link_libraries(test_passers canopy_core)
  ament_add_gmock(test_hidden_area test/test_hidden_area.cpp)
  target_link_libraries(test_hidden_area canopy_core)
  ament_add_gmock(test_target_tracker test/test_target_tracker.cpp)
  target_link_libraries(test_target_tracker canopy_core)
  ament_add_gmock(test_expected_place test/test_expected_place.cpp)
  target_link_libraries(test_expected_place canopy_core)
  ament_add_gmock(test_frame_alignment test/test_frame_alignment.cpp)
  target_link_libraries(test_frame_alignment canopy_core)
  ament_add_gmock(test_move_matching test/test_move_matching.cpp)
  target_link_libraries(test_move_matching canopy_core)

  ament_add_gmock(test_object_moves test/test_object_moves.cpp)
  target_link_libraries(test_object_moves canopy_core)
  ament_add_gmock(test_ride_along test/test_ride_along.cpp)
  target_link_libraries(test_ride_along canopy_core)
  ament_add_gmock(test_object_telling test/test_object_telling.cpp)
  target_link_libraries(test_object_telling canopy_core)

  ament_add_gmock(test_ray_clearing test/test_ray_clearing.cpp)
  target_link_libraries(test_ray_clearing canopy_core)

  ament_add_gmock(test_change_report test/test_change_report.cpp)
  target_link_libraries(test_change_report canopy_core)
  ament_add_gmock(test_object_query test/test_object_query.cpp)
  target_link_libraries(test_object_query canopy_core)

  ament_add_gmock(test_registry test/test_registry.cpp)
  target_link_libraries(test_registry canopy_core)

  ament_add_gmock(test_observation_batch test/test_observation_batch.cpp)
  target_link_libraries(test_observation_batch canopy_core)

  ament_add_gmock(test_camera_lift test/test_camera_lift.cpp)
  target_link_libraries(test_camera_lift canopy_core)
  ament_add_gmock(test_colour_signature test/test_colour_signature.cpp)
  target_link_libraries(test_colour_signature canopy_core)

  ament_add_gmock(test_second_look test/test_second_look.cpp)
  target_link_libraries(test_second_look canopy_core)

  ament_add_gmock(test_approach_pose test/test_approach_pose.cpp)
  target_link_libraries(test_approach_pose canopy_core)

  ament_add_gmock(test_grid test/test_grid.cpp)
  target_link_libraries(test_grid canopy_core)

  ament_add_gmock(test_room_typing test/test_room_typing.cpp)
  target_link_libraries(test_room_typing canopy_core)
  target_compile_definitions(test_room_typing PRIVATE
    CANOPY_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")

  ament_add_gmock(test_stillness test/test_stillness.cpp)
  target_link_libraries(test_stillness canopy_core)

  ament_add_gmock(test_world_render test/test_world_render.cpp)
  target_link_libraries(test_world_render canopy_core)

  ament_add_gmock(test_world_store test/test_world_store.cpp)
  target_link_libraries(test_world_store canopy_core)
  ament_add_gmock(test_view_store test/test_view_store.cpp)
  target_link_libraries(test_view_store canopy_core)

  ament_add_gmock(test_coverage_map test/test_coverage_map.cpp TIMEOUT 120)
  target_link_libraries(test_coverage_map canopy_core)

  ament_add_gmock(test_frontier_pass test/test_frontier_pass.cpp TIMEOUT 120)
  target_link_libraries(test_frontier_pass canopy_core)

  ament_add_gmock(test_pocket_looks test/test_pocket_looks.cpp TIMEOUT 120)
  target_link_libraries(test_pocket_looks canopy_core)

  ament_add_gmock(test_travel_field test/test_travel_field.cpp TIMEOUT 60)
  target_link_libraries(test_travel_field canopy_core)

  ament_add_gmock(test_route_graph test/test_route_graph.cpp TIMEOUT 60)
  target_link_libraries(test_route_graph canopy_core nlohmann_json::nlohmann_json)

  ament_add_gmock(test_viewpoint_planner test/test_viewpoint_planner.cpp TIMEOUT 300)
  target_link_libraries(test_viewpoint_planner canopy_core)

  ament_add_gmock(test_room_claims test/test_room_claims.cpp TIMEOUT 300)
  target_link_libraries(test_room_claims canopy_core)

  ament_add_gmock(test_scene_graph test/test_scene_graph.cpp)
  target_link_libraries(test_scene_graph canopy_core nlohmann_json::nlohmann_json)
  target_compile_definitions(test_scene_graph PRIVATE
    CANOPY_SCHEMA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/schema")

  ament_add_gmock(test_strategies test/test_strategies.cpp)
  target_link_libraries(test_strategies canopy_core)

  ament_add_gmock(test_reverify test/test_reverify.cpp)
  target_link_libraries(test_reverify canopy_core)

  ament_add_gmock(test_target_search test/test_target_search.cpp)
  target_link_libraries(test_target_search canopy_core)

  ament_add_gmock(test_room_by_room test/test_room_by_room.cpp TIMEOUT 600)
  target_link_libraries(test_room_by_room canopy_core opencv_imgcodecs)
  target_compile_definitions(test_room_by_room PRIVATE
    CANOPY_TEST_MAPS="${CMAKE_CURRENT_SOURCE_DIR}/test/maps")

  # The coverage plans recorded in test/golden/: the planner must keep producing them.
  ament_add_gmock(test_plan_golden test/test_plan_golden.cpp TIMEOUT 300)
  target_link_libraries(test_plan_golden canopy_core opencv_imgcodecs)
  target_compile_definitions(test_plan_golden PRIVATE
    CANOPY_TEST_MAPS="${CMAKE_CURRENT_SOURCE_DIR}/test/maps"
    CANOPY_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/golden")

  # A world edited by hand, taken by a running node: no simulator, the map comes from the test.
  find_package(launch_testing_ament_cmake REQUIRED)
  add_launch_test(test/test_world_edit.launch.py TARGET test_world_edit TIMEOUT 120)
  # Configure, activate, deactivate and cleanup through the lifecycle services; no simulator.
  add_launch_test(test/test_lifecycle.launch.py TARGET test_lifecycle TIMEOUT 120)
  # canopy in a component container starts itself, with no launch left to drive it.
  add_launch_test(test/test_container.launch.py TARGET test_container TIMEOUT 120)
  # A 3D source beside the camera, fed by the stand-in detector; no simulator.
  add_launch_test(test/test_sources.launch.py TARGET test_sources TIMEOUT 120)
  # Two robots, a mock 3D source on each, one canopy; no simulator.
  add_launch_test(test/test_two_robots.launch.py TARGET test_two_robots TIMEOUT 120)
  # Two robots of different size on one map, each sent only where it fits; no simulator.
  add_launch_test(test/test_robot_sizes.launch.py TARGET test_robot_sizes TIMEOUT 120)
  # Plans answered from the planner's thread, the reply deferred; no simulator.
  add_launch_test(test/test_deferred_plan.launch.py TARGET test_deferred_plan TIMEOUT 120)
  # A cabinet moved under the LiDAR's eye keeps its id: appeared, then moved; no simulator.
  add_launch_test(test/test_live_changes.launch.py TARGET test_live_changes TIMEOUT 120)
  add_launch_test(test/test_second_opinion.launch.py TARGET test_second_opinion TIMEOUT 120)
  add_launch_test(test/test_search_looks.launch.py TARGET test_search_looks TIMEOUT 120)
  add_launch_test(test/test_search_waits.launch.py TARGET test_search_waits TIMEOUT 120)
  # find_objects' relations and distance, and the objects as vision_msgs boxes; no simulator.
  add_launch_test(test/test_find_objects.launch.py TARGET test_find_objects TIMEOUT 120)
  # The routine pace, a pace held, and a look asked for now, with the test as the detector.
  add_launch_test(test/test_look_now.launch.py TARGET test_look_now TIMEOUT 180)
  # Objects a robot reports it picked, put down or lost, with the test as the detector and the hand.
  add_launch_test(test/test_handling.launch.py TARGET test_handling TIMEOUT 180)
  add_launch_test(test/test_saved_views.launch.py TARGET test_saved_views TIMEOUT 180)
  add_launch_test(test/test_changes.launch.py TARGET test_changes TIMEOUT 180)
  add_launch_test(test/test_shadow.launch.py TARGET test_shadow TIMEOUT 120)
  add_launch_test(test/test_track.launch.py TARGET test_track TIMEOUT 180)
  add_launch_test(test/test_passing.launch.py TARGET test_passing TIMEOUT 180)

  canopy_add_lint_tests()
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(
  Eigen3
  canopy_msgs
  canopy_perception
  geometry_msgs
  nav_msgs
  OpenCV
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
  tf2_eigen
  tf2_ros
  visualization_msgs
  yaml-cpp
)

ament_package()
