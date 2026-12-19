cmake_minimum_required(VERSION 3.16)
project(canopy_perception)

include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/canopy_common.cmake)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(canopy_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(vision_msgs REQUIRED)

add_library(canopy_perception_core
  src/cloud_box.cpp src/depth_history.cpp src/depth_image.cpp src/mask_overlay.cpp src/phrase.cpp)
canopy_target_defaults(canopy_perception_core)
target_link_libraries(canopy_perception_core PUBLIC
  ${canopy_msgs_TARGETS} ${sensor_msgs_TARGETS} opencv_core opencv_imgproc)

add_library(canopy_mock_detector_node src/mock_detector_node.cpp)
canopy_target_defaults(canopy_mock_detector_node)
target_link_libraries(canopy_mock_detector_node PUBLIC
  canopy_perception_core
  rclcpp::rclcpp
  tf2_geometry_msgs::tf2_geometry_msgs
  ${canopy_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${vision_msgs_TARGETS}
)

add_executable(mock_detector src/mock_detector_main.cpp)
canopy_target_defaults(mock_detector)
target_link_libraries(mock_detector PUBLIC canopy_mock_detector_node)

add_library(canopy_mock_observation_source_node src/mock_observation_source_node.cpp)
canopy_target_defaults(canopy_mock_observation_source_node)
target_link_libraries(canopy_mock_observation_source_node PUBLIC
  canopy_perception_core
  rclcpp::rclcpp
  tf2_geometry_msgs::tf2_geometry_msgs
  tf2_ros::tf2_ros
  ${sensor_msgs_TARGETS}
  ${canopy_msgs_TARGETS}
  ${vision_msgs_TARGETS}
)

add_executable(mock_observation_source src/mock_observation_source_main.cpp)
canopy_target_defaults(mock_observation_source)
target_link_libraries(mock_observation_source PUBLIC canopy_mock_observation_source_node)

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
install(TARGETS
  canopy_perception_core
  canopy_mock_detector_node
  canopy_mock_observation_source_node
  EXPORT export_${PROJECT_NAME} DESTINATION lib)
install(TARGETS mock_detector mock_observation_source DESTINATION lib/${PROJECT_NAME})
# The model-server client module the scripts below import.
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS
  scripts/detector
  scripts/object_describer
  scripts/segmenter
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_gmock REQUIRED)

  ament_add_gmock(test_depth_history test/test_depth_history.cpp)
  target_link_libraries(test_depth_history canopy_perception_core)

  ament_add_gmock(test_phrase test/test_phrase.cpp)
  target_link_libraries(test_phrase canopy_perception_core)

  ament_add_gmock(test_cloud_box test/test_cloud_box.cpp)
  target_link_libraries(test_cloud_box canopy_perception_core)

  ament_add_gmock(test_mask_overlay test/test_mask_overlay.cpp)
  target_link_libraries(test_mask_overlay canopy_perception_core)

  find_package(launch_testing_ament_cmake REQUIRED)

  # Against stubs of the model server or the segmentation service: no simulator or GPU.
  add_launch_test(test/test_detector.launch.py TARGET test_detector TIMEOUT 240)
  add_launch_test(test/test_segment_service.launch.py TARGET test_segment_service TIMEOUT 120)
  add_launch_test(test/test_segmenter.launch.py TARGET test_segmenter TIMEOUT 120)
  add_launch_test(test/test_keyframe_queue.launch.py TARGET test_keyframe_queue TIMEOUT 120)
  add_launch_test(
    test/test_mock_observation_source.launch.py TARGET test_mock_observation_source TIMEOUT 120)

  # launch_testing's pytest plugins would import the launch test beside it, and fail to.
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_host_clients test/test_host_clients.py
    ENV "PYTEST_ADDOPTS=-p no:launch_testing -p no:launch_ros")
  ament_add_pytest_test(test_queue_logic test/test_queue_logic.py
    ENV "PYTEST_ADDOPTS=-p no:launch_testing -p no:launch_ros")
  ament_add_pytest_test(test_instances test/test_instances.py
    ENV "PYTEST_ADDOPTS=-p no:launch_testing -p no:launch_ros")
  ament_add_pytest_test(test_phrases test/test_phrases.py
    ENV "PYTEST_ADDOPTS=-p no:launch_testing -p no:launch_ros")

  canopy_add_lint_tests()
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(
  canopy_msgs
  rclcpp
  sensor_msgs
  tf2
  tf2_geometry_msgs
  vision_msgs
)

ament_package()
