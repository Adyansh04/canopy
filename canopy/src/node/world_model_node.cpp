/**
 * @file world_model_node.cpp
 * @brief Construction: parameters, subscriptions, services and timers, and the map.
 */

#include "canopy/node/world_model_node.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

#include "canopy/node/detail/tracing.hpp"

namespace canopy
{

namespace
{

rclcpp::QoS sensorQos()
{
    return rclcpp::QoS(rclcpp::KeepLast(2)).best_effort().durability_volatile();
}

/// Latched: a subscriber that starts late still gets the current rooms and objects.
rclcpp::QoS latchedQos() { return rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(); }

}  // namespace

template <typename Response, typename Work>
void WorldModelNode::serve(const char* name, Response& response, Work&& work)
{
    try
    {
        std::forward<Work>(work)();
    }
    catch (const std::exception& exception)
    {
        RCLCPP_ERROR(get_logger(), "%s failed: %s", name, exception.what());
        response = Response{};
        if constexpr (requires { response.message; })
        {
            response.message = std::string(name) + " failed: " + exception.what();
        }
    }
}

template <typename Work>
void WorldModelNode::guard(const char* name, Work&& work)
{
    try
    {
        std::forward<Work>(work)();
    }
    catch (const std::exception& exception)
    {
        RCLCPP_ERROR_THROTTLE(get_logger(), log_clock_, 5000, "%s failed: %s", name, exception.what());
    }
}

WorldModelNode::WorldModelNode(const rclcpp::NodeOptions& options)
  : rclcpp::Node("canopy", options)
  , frame_history_s_(declare_parameter<double>("frame_history_s", 12.0))
  // A mask of the oldest frame kept still needs that frame's pose: tf2 keeps 10 s by default.
  , tf_buffer_(get_clock(), tf2::durationFromSec(std::max(10.0, frame_history_s_ + 1.0)))
  , tf_listener_(tf_buffer_)
{
    declareParameters();
    resumeSavedWorld();
    subscribe();
    advertise();
    startTimers();
}

void WorldModelNode::subscribe()
{
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        "map",
        latchedQos(),
        [this](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& map) {
            guard("map", [&] { onMap(map); });
        });
    // A site's boundary and keep-out zones as Nav2's keepout filter reads them: exploration and
    // the camera pass then plan only where the robot may go. Empty: off.
    const auto keepout_topic = declare_parameter<std::string>("planning.keepout_mask_topic", "");
    if (!keepout_topic.empty())
    {
        keepout_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
            keepout_topic,
            latchedQos(),
            [this](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& mask) {
                guard("keep-out mask", [&] {
                    keepout_mask_ = mask;
                    updatePlanCells();
                });
            });
    }
    const double history_s = frame_history_s_;
    for (const std::string& name : declare_parameter<std::vector<std::string>>(
             "cameras",
             std::vector<std::string>{ "camera" }))
    {
        const auto prefix =
            declare_parameter<std::string>("camera." + name + ".prefix", name + "/");
        CameraFeed& camera = cameras_.emplace_back(
            name,
            declare_parameter<bool>("camera." + name + ".coverage", true),
            history_s);
        camera.depth_sub = create_subscription<sensor_msgs::msg::Image>(
            prefix + "depth/image_raw",
            sensorQos(),
            [this, &camera](sensor_msgs::msg::Image::ConstSharedPtr depth) {
                guard("depth", [&] { onDepth(camera, std::move(depth)); });
            });
        camera.color_sub = create_subscription<sensor_msgs::msg::Image>(
            prefix + "color/image_raw",
            sensorQos(),
            [&camera](sensor_msgs::msg::Image::ConstSharedPtr color) {
                onColor(camera, std::move(color));
            });
        // Reliable and deep: a keyframe dropped is a view never segmented.
        camera.still_pub = create_publisher<sensor_msgs::msg::Image>(
            "~/" + name + "/still_image",
            rclcpp::QoS(rclcpp::KeepLast(keyframe_max_)).reliable());
        camera.info_sub = create_subscription<sensor_msgs::msg::CameraInfo>(
            prefix + "depth/camera_info",
            sensorQos(),
            [&camera](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& info) {
                onCameraInfo(camera, info);
            });
        // Reliable, as both the real and the mock detector publish them.
        camera.masks_sub = create_subscription<canopy_msgs::msg::InstanceMaskArray>(
            prefix + "instance_masks",
            rclcpp::QoS(rclcpp::KeepLast(keyframe_max_)).reliable(),
            [this, &camera](const canopy_msgs::msg::InstanceMaskArray::ConstSharedPtr& masks) {
                guard("masks", [&] { onMasks(camera, masks); });
            });
    }
    odometry_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "odom",
        rclcpp::QoS(rclcpp::KeepLast(10)),
        [this](const nav_msgs::msg::Odometry::ConstSharedPtr& odometry) {
            guard("odometry", [&] { onOdometry(odometry); });
        });
    if (structure_enabled_)
    {
        cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "cloud",
            sensorQos(),
            [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& cloud) {
                guard("cloud", [&] { onCloud(cloud); });
            });
    }
    description_sub_ = create_subscription<canopy_msgs::msg::Description>(
        "descriptions",
        rclcpp::QoS(rclcpp::KeepLast(20)).reliable(),
        [this](const canopy_msgs::msg::Description::ConstSharedPtr& description) {
            guard("description", [&] { onDescription(description); });
        });
}

void WorldModelNode::advertise()
{
    rooms_pub_    = create_publisher<canopy_msgs::msg::RoomArray>("~/rooms", latchedQos());
    objects_pub_  = create_publisher<canopy_msgs::msg::WorldObjectArray>("~/objects", latchedQos());
    coverage_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("~/coverage", latchedQos());
    walls_pub_    = create_publisher<nav_msgs::msg::OccupancyGrid>("~/walls", latchedQos());
    floor_plan_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("~/floor_plan", latchedQos());
    trail_pub_      = create_publisher<nav_msgs::msg::Path>("~/trail", latchedQos());
    markers_pub_    = create_publisher<visualization_msgs::msg::MarkerArray>(
        "~/markers",
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
    describe_pub_ = create_publisher<canopy_msgs::msg::DescribeRequest>(
        "~/describe_requests",
        rclcpp::QoS(rclcpp::KeepLast(10)).reliable());
    timing_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
        "~/timing",
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable());

    using NextViewpointSrv   = canopy_msgs::srv::NextViewpoint;
    using ReportViewpointSrv = canopy_msgs::srv::ReportViewpoint;
    using FindObjectsSrv     = canopy_msgs::srv::FindObjects;
    using ApproachSrv        = canopy_msgs::srv::GetApproachPose;
    using TriggerSrv         = std_srvs::srv::Trigger;
    next_viewpoint_srv_      = create_service<NextViewpointSrv>(
        "~/next_viewpoint",
        [this](
            const NextViewpointSrv::Request::SharedPtr&  request,
            const NextViewpointSrv::Response::SharedPtr& response) {
            trace::planRequested(request->mode.c_str());
            serve("next_viewpoint", *response, [&] { onNextViewpoint(request, response); });
            trace::planReplied(response->viewpoint_id, response->status);
        });
    report_viewpoint_srv_ = create_service<ReportViewpointSrv>(
        "~/report_viewpoint",
        [this](
            const ReportViewpointSrv::Request::SharedPtr&  request,
            const ReportViewpointSrv::Response::SharedPtr& response) {
            serve("report_viewpoint", *response, [&] { onReportViewpoint(request, response); });
        });
    find_objects_srv_ = create_service<FindObjectsSrv>(
        "~/find_objects",
        [this](
            const FindObjectsSrv::Request::SharedPtr&  request,
            const FindObjectsSrv::Response::SharedPtr& response) {
            serve("find_objects", *response, [&] { onFindObjects(request, response); });
        });
    history_srv_ = create_service<canopy_msgs::srv::ObjectHistory>(
        "~/object_history",
        [this](
            const canopy_msgs::srv::ObjectHistory::Request::SharedPtr&  request,
            const canopy_msgs::srv::ObjectHistory::Response::SharedPtr& response) {
            serve("object_history", *response, [&] { onObjectHistory(request, response); });
        });
    approach_srv_ = create_service<ApproachSrv>(
        "~/get_approach_pose",
        [this](
            const ApproachSrv::Request::SharedPtr&  request,
            const ApproachSrv::Response::SharedPtr& response) {
            serve("get_approach_pose", *response, [&] { onGetApproachPose(request, response); });
        });
    save_srv_ = create_service<TriggerSrv>(
        "~/save",
        [this](
            const TriggerSrv::Request::SharedPtr&  request,
            const TriggerSrv::Response::SharedPtr& response) {
            serve("save", *response, [&] { onSave(request, response); });
        });
    reload_srv_ = create_service<TriggerSrv>(
        "~/reload",
        [this](
            const TriggerSrv::Request::SharedPtr& /*request*/,
            const TriggerSrv::Response::SharedPtr& response) {
            serve("reload", *response, [&] { onReload(response); });
        });
    clean_up_srv_ = create_service<TriggerSrv>(
        "~/clean_up",
        [this](
            const TriggerSrv::Request::SharedPtr& /*request*/,
            const TriggerSrv::Response::SharedPtr& response) {
            serve("clean_up", *response, [&] { onCleanUp(response); });
        });
}

void WorldModelNode::startTimers()
{
    integrate_timer_ =
        create_wall_timer(std::chrono::duration<double>(integrate_period_s_), [this] {
            guard("integrate", [this] { integratePending(); });
        });
    publish_timer_  = create_wall_timer(std::chrono::duration<double>(publish_period_s_), [this] {
        guard("publish", [this] {
            const auto started = std::chrono::steady_clock::now();
            publishState();
            state_timing_.record(std::chrono::steady_clock::now() - started);
        });
    });
    describe_timer_ = create_wall_timer(std::chrono::duration<double>(describe_period_s_), [this] {
        guard("describe", [this] { requestDescriptions(); });
    });
    if (timing_period_s_ > 0.0)
    {
        timing_timer_ = create_wall_timer(std::chrono::duration<double>(timing_period_s_), [this] {
            guard("timing", [this] { publishTiming(); });
        });
    }
    if (!world_dir_.empty() && autosave_period_s_ > 0.0)
    {
        autosave_timer_ =
            create_wall_timer(std::chrono::duration<double>(autosave_period_s_), [this] {
                guard("autosave", [this] {
                    if (!dirty_)
                    {
                        return;
                    }
                    const std::string failure = saveNow();
                    if (!failure.empty())
                    {
                        RCLCPP_WARN(get_logger(), "autosave failed: %s", failure.c_str());
                    }
                });
            });
    }
}

WorldModelNode::~WorldModelNode()
{
    if (!world_dir_.empty() && dirty_)
    {
        const std::string failure = saveNow();
        if (!failure.empty())
        {
            RCLCPP_WARN(get_logger(), "mapping since the last save is lost: %s", failure.c_str());
        }
    }
}

void WorldModelNode::onMap(const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& map)
{
    const GridGeometry geometry{ map->info.resolution,
                                 map->info.origin.position.x,
                                 map->info.origin.position.y,
                                 static_cast<int>(map->info.width),
                                 static_cast<int>(map->info.height) };
    if (geometry.cellCount() != map->data.size() || geometry.cellCount() == 0)
    {
        RCLCPP_WARN(get_logger(), "map data does not match its size; ignored");
        return;
    }
    planner_.mapUpdated();
    cv::Mat cells = classifyOccupancy(map->data.data(), geometry);
    if (!cells_.empty() && geometry == geometry_ && cv::countNonZero(cells != cells_) == 0)
    {
        return;  // The map server republishing the same map.
    }
    rooms_.resample(geometry);
    // The walls seen so far stay where they are when SLAM grows or shifts the map.
    walls_.setGeometry(geometry);
    cells_    = std::move(cells);
    geometry_ = geometry;
    updatePlanCells();
    coverage_.setMap(cells_, geometry_);
    coverage_.setSurfaces(objects_.surfaces());
    map_changed_ = true;
    applyRestore();
    if ((now() - last_segmented_).seconds() >= resegment_period_s_ || rooms_.rooms().empty())
    {
        resegment();
    }
}

void WorldModelNode::updatePlanCells()
{
    if (cells_.empty())
    {
        return;
    }
    if (keepout_mask_ == nullptr)
    {
        plan_cells_ = cells_;
    }
    else
    {
        const auto&        info = keepout_mask_->info;
        const GridGeometry mask_geometry{ info.resolution,
                                          info.origin.position.x,
                                          info.origin.position.y,
                                          static_cast<int>(info.width),
                                          static_cast<int>(info.height) };
        // 100 is Nav2's occupied, which its keepout filter makes lethal.
        plan_cells_ = maskedOut(cells_, geometry_, keepout_mask_->data, mask_geometry, 100);
    }
}

}  // namespace canopy
