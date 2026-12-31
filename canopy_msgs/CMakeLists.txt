cmake_minimum_required(VERSION 3.16)
project(canopy_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/DescribeRequest.msg"
  "msg/Description.msg"
  "msg/DetectRequest.msg"
  "msg/Passer.msg"
  "msg/PasserArray.msg"
  "msg/Doorway.msg"
  "msg/ExpectedPlace.msg"
  "msg/InstanceMask.msg"
  "msg/InstanceMaskArray.msg"
  "msg/ObjectEvent.msg"
  "msg/Observation3D.msg"
  "msg/Observation3DArray.msg"
  "msg/Room.msg"
  "msg/RoomArray.msg"
  "msg/SavedView.msg"
  "msg/ToldThing.msg"
  "msg/ViewFind.msg"
  "msg/WorldChange.msg"
  "msg/WorldObject.msg"
  "msg/WorldObjectArray.msg"
  "srv/ChangeReport.srv"
  "srv/FindObjects.srv"
  "srv/ForgetViews.srv"
  "srv/GetApproachPose.srv"
  "srv/GetView.srv"
  "srv/JudgeChange.srv"
  "srv/LookNow.srv"
  "srv/NextViewpoint.srv"
  "srv/ObjectHistory.srv"
  "srv/ReportHandling.srv"
  "srv/ReportViewpoint.srv"
  "srv/SearchViews.srv"
  "srv/Segment.srv"
  "srv/SetPace.srv"
  "srv/TellPlace.srv"
  "srv/Track.srv"
  DEPENDENCIES builtin_interfaces geometry_msgs sensor_msgs std_msgs
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
