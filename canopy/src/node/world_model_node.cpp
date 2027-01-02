/**
 * @file world_model_node.cpp
 * @brief Construction: parameters, subscriptions, services and timers, and the map.
 */

#include "canopy/node/world_model_node.hpp"

#include <algorithm>
#include <chrono>
#include <lifecycle_msgs/msg/state.hpp>
#include <rclcpp_components/register_node_macro.hpp>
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

/// Plans and planner updates that may wait for the planner's thread; more is refused.
constexpr std::size_t kPlannerQueue = 64;
/// Saves and JPEG encodes that may wait for the saver's thread; more is refused.
constexpr std::size_t kSaverQueue = 64;
/// How long a published map may take to come before canopy subscribes again; SLAM needs some
/// seconds for its first.
constexpr std::chrono::seconds kMapWait{ 10 };

}  // namespace

template <typename Response, typename Work>
void WorldModelNode::serve(const char* name, Response& response, Work&& work)
{
    answer(name, response, std::forward<Work>(work));
    if (active())
    {
        publishSnapshot();
    }
}

template <typename Response, typename Work>
void WorldModelNode::answer(const char* name, Response& response, Work&& work) const
{
    if (!active())
    {
        if constexpr (requires { Response::STATUS_UNAVAILABLE; })
        {
            response.status = Response::STATUS_UNAVAILABLE;
        }
        if constexpr (requires { response.message; })
        {
            response.message = std::string(name) + ": canopy is not active";
        }
        return;
    }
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
    if (active())
    {
        publishSnapshot();
    }
}

void WorldModelNode::publishSnapshot()
{
    std::shared_ptr<const WorldSnapshot> next = snapshots_.build({ .geometry = &geometry_,
                                                                   .cells    = &cells_,
                                                                   .plan     = &plan_cells_,
                                                                   .coverage = &coverage_,
                                                                   .rooms    = &rooms_,
                                                                   .fitted   = &fitted_,
                                                                   .objects  = &objects_,
                                                                   .passers  = &seen_passers_ });
    // Only this thread stores, so the relaxed load sees its own last store.
    if (next != snapshot_.load(std::memory_order_relaxed))
    {
        trace::snapshotPublished(next->sequence, static_cast<std::uint32_t>(next->objects.size()));
        snapshot_.store(std::move(next), std::memory_order_release);
    }
}

WorldModelNode::WorldModelNode(const rclcpp::NodeOptions& options)
  : rclcpp_lifecycle::LifecycleNode("canopy", options)
  , frame_history_s_(declare_parameter<double>("frame_history_s", 12.0))
  // A mask of the oldest frame kept still needs that frame's pose: tf2 keeps 10 s by default.
  , tf_buffer_(get_clock(), tf2::durationFromSec(std::max(10.0, frame_history_s_ + 1.0)))
  , tf_listener_(tf_buffer_)
{
    declareParameters();
    // Configured and activated once spinning, in a process of its own or a component container:
    // no launch or lifecycle manager has to stay around to do it.
    if (declare_parameter<bool>("autostart", false))
    {
        autostart_timer_ = create_wall_timer(std::chrono::nanoseconds(0), [this] {
            autostart_timer_->cancel();
            if (configure().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE)
            {
                activate();
            }
        });
    }
}

WorldModelNode::CallbackReturn
WorldModelNode::on_configure(const rclcpp_lifecycle::State& /*previous*/)
{
    try
    {
        if (!resumed_)
        {
            resumeSavedWorld();
            resumed_ = true;
        }
        planner_worker_ = std::make_unique<detail::Worker>("canopy_planner", kPlannerQueue);
        saver_worker_   = std::make_unique<detail::Worker>("canopy_saver", kSaverQueue);
        createRobots();
        createSources();
        createStrategies();
        createCameraFeeds();
        createViews();
        advertise();
    }
    catch (const std::exception& exception)
    {
        RCLCPP_ERROR(get_logger(), "configure failed: %s", exception.what());
        release();
        return CallbackReturn::FAILURE;
    }
    return CallbackReturn::SUCCESS;
}

WorldModelNode::CallbackReturn WorldModelNode::on_activate(const rclcpp_lifecycle::State& previous)
{
    // Publishers first, so nothing the timers publish is dropped.
    LifecycleNode::on_activate(previous);
    subscribe();
    startTimers();
    publishSnapshot();
    active_.store(true, std::memory_order_release);
    return CallbackReturn::SUCCESS;
}

WorldModelNode::CallbackReturn WorldModelNode::on_deactivate(const rclcpp_lifecycle::State& previous)
{
    active_.store(false, std::memory_order_release);
    stopTimers();
    unsubscribe();
    abandonLooks("canopy was deactivated");
    abandonPlans("canopy was deactivated");
    // Plans and saves already asked for are answered before the node stops.
    for (const auto& worker : { planner_worker_.get(), saver_worker_.get() })
    {
        if (worker != nullptr)
        {
            worker->flush();
        }
    }
    drainCompletions();
    LifecycleNode::on_deactivate(previous);
    return CallbackReturn::SUCCESS;
}

WorldModelNode::CallbackReturn
WorldModelNode::on_cleanup(const rclcpp_lifecycle::State& /*previous*/)
{
    saveIfDirty();
    release();
    return CallbackReturn::SUCCESS;
}

WorldModelNode::CallbackReturn
WorldModelNode::on_shutdown(const rclcpp_lifecycle::State& /*previous*/)
{
    saveIfDirty();
    release();
    return CallbackReturn::SUCCESS;
}

bool WorldModelNode::active() const { return active_.load(std::memory_order_acquire); }

void WorldModelNode::createCameraFeeds()
{
    const double history_s = frame_history_s_;
    for (const CameraSpec& spec : camera_specs_)
    {
        CameraFeed& camera = cameras_.emplace_back(spec.name, spec.coverage, history_s);
        camera.source      = spec.source;
        camera.robot       = spec.robot;
        camera.depth_topic = spec.depth_topic;
        camera.info_topic  = spec.info_topic;
        camera.color_topic = spec.color_topic;
        camera.masks_topic = spec.masks_topic;
        camera.mount_moves = spec.mount_moves;
        camera.place       = cameras_.size() - 1;
        // Reliable and deep: a keyframe dropped is a view never segmented.
        camera.still_pub = create_publisher<sensor_msgs::msg::Image>(
            "~/" + spec.name + "/still_image",
            rclcpp::QoS(rclcpp::KeepLast(keyframe_max_)).reliable());
        camera.request_pub = create_publisher<canopy_msgs::msg::DetectRequest>(
            "~/" + spec.name + "/still_request",
            rclcpp::QoS(rclcpp::KeepLast(keyframe_max_)).reliable());
    }
}

void WorldModelNode::subscribeToMap()
{
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        "map",
        latchedQos(),
        [this](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& map) {
            guard("map", [&] { onMap(map); });
        });
    map_due_ = std::chrono::steady_clock::now() + kMapWait;
}

void WorldModelNode::awaitMap()
{
    if (!cells_.empty())
    {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (map_sub_->get_publisher_count() == 0)
    {
        map_due_ = now + kMapWait;
    }
    else if (now >= map_due_)
    {
        RCLCPP_WARN(
            get_logger(),
            "%s has a publisher, but no map came: subscribing again",
            map_sub_->get_topic_name());
        subscribeToMap();
    }
}

void WorldModelNode::subscribe()
{
    subscribeToMap();
    if (!keepout_topic_.empty())
    {
        keepout_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
            keepout_topic_,
            latchedQos(),
            [this](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& mask) {
                guard("keep-out mask", [&] {
                    keepout_mask_ = mask;
                    updatePlanCells();
                });
            });
    }
    for (CameraFeed& camera : cameras_)
    {
        camera.depth_sub = create_subscription<sensor_msgs::msg::Image>(
            camera.depth_topic,
            sensorQos(),
            [this, &camera](sensor_msgs::msg::Image::ConstSharedPtr depth) {
                guard("depth", [&] { onDepth(camera, std::move(depth)); });
            });
        camera.color_sub = create_subscription<sensor_msgs::msg::Image>(
            camera.color_topic,
            sensorQos(),
            [&camera](sensor_msgs::msg::Image::ConstSharedPtr color) {
                onColor(camera, std::move(color));
            });
        camera.info_sub = create_subscription<sensor_msgs::msg::CameraInfo>(
            camera.info_topic,
            sensorQos(),
            [&camera](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& info) {
                onCameraInfo(camera, info);
            });
        // Reliable, as both the real and the mock detector publish them.
        camera.masks_sub = create_subscription<canopy_msgs::msg::InstanceMaskArray>(
            camera.masks_topic,
            rclcpp::QoS(rclcpp::KeepLast(keyframe_max_)).reliable(),
            [this, &camera](const canopy_msgs::msg::InstanceMaskArray::ConstSharedPtr& masks) {
                guard("masks", [&] { onMasks(camera, masks); });
            });
    }
    for (std::size_t robot = 0; robot < robots_.size(); ++robot)
    {
        robots_[robot].odometry_sub = create_subscription<nav_msgs::msg::Odometry>(
            robots_[robot].odom_topic,
            rclcpp::QoS(rclcpp::KeepLast(10)),
            [this, robot](const nav_msgs::msg::Odometry::ConstSharedPtr& odometry) {
                guard("odometry", [&] { onOdometry(robot, odometry); });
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
    rooms_pub_   = create_publisher<canopy_msgs::msg::RoomArray>("~/rooms", latchedQos());
    objects_pub_ = create_publisher<canopy_msgs::msg::WorldObjectArray>("~/objects", latchedQos());
    // The same objects as vision_msgs boxes, for tools that read only those.
    detections_pub_ =
        create_publisher<vision_msgs::msg::Detection3DArray>("~/detections_3d", latchedQos());
    coverage_pub_   = create_publisher<nav_msgs::msg::OccupancyGrid>("~/coverage", latchedQos());
    walls_pub_      = create_publisher<nav_msgs::msg::OccupancyGrid>("~/walls", latchedQos());
    floor_plan_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("~/floor_plan", latchedQos());
    for (RobotFeed& robot : robots_)
    {
        robot.trail_pub = create_publisher<nav_msgs::msg::Path>(
            robot.id.empty() ? "~/trail" : "~/" + robot.id + "/trail",
            latchedQos());
    }
    markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        "~/markers",
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
    describe_pub_ = create_publisher<canopy_msgs::msg::DescribeRequest>(
        "~/describe_requests",
        rclcpp::QoS(rclcpp::KeepLast(10)).reliable());
    timing_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
        "~/timing",
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
    // Reliable and deep: a listener that keeps its own history must not miss one.
    events_pub_ = create_publisher<canopy_msgs::msg::ObjectEvent>(
        "~/object_events",
        rclcpp::QoS(rclcpp::KeepLast(200)).reliable());
    looked_pub_ = create_publisher<std_msgs::msg::Header>("~/looked", rclcpp::QoS(1).reliable());
    tracked_pub_ =
        create_publisher<geometry_msgs::msg::PoseStamped>("~/tracked", rclcpp::QoS(1).reliable());
    passing_pub_ =
        create_publisher<canopy_msgs::msg::PasserArray>("~/passing", rclcpp::QoS(1).reliable());

    using NextViewpointSrv   = canopy_msgs::srv::NextViewpoint;
    using ReportViewpointSrv = canopy_msgs::srv::ReportViewpoint;
    using FindObjectsSrv     = canopy_msgs::srv::FindObjects;
    using ApproachSrv        = canopy_msgs::srv::GetApproachPose;
    using TriggerSrv         = std_srvs::srv::Trigger;
    // Answered later: the plan runs on the planner's thread, and the reply goes out when it is back.
    next_viewpoint_srv_ = create_service<NextViewpointSrv>(
        "~/next_viewpoint",
        [this](
            const std::shared_ptr<rmw_request_id_t>&    header,
            const NextViewpointSrv::Request::SharedPtr& request) {
            guard("next_viewpoint", [&] { onNextViewpoint(header, request); });
        });
    report_viewpoint_srv_ = create_service<ReportViewpointSrv>(
        "~/report_viewpoint",
        [this](
            const ReportViewpointSrv::Request::SharedPtr&  request,
            const ReportViewpointSrv::Response::SharedPtr& response) {
            serve("report_viewpoint", *response, [&] { onReportViewpoint(request, response); });
        });
    // The queries read snapshots only, so they answer while fusion works.
    query_group_      = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    find_objects_srv_ = create_service<FindObjectsSrv>(
        "~/find_objects",
        [this](
            const FindObjectsSrv::Request::SharedPtr&  request,
            const FindObjectsSrv::Response::SharedPtr& response) {
            answer("find_objects", *response, [&] { onFindObjects(request, response); });
        },
        rclcpp::ServicesQoS(),
        query_group_);
    history_srv_ = create_service<canopy_msgs::srv::ObjectHistory>(
        "~/object_history",
        [this](
            const canopy_msgs::srv::ObjectHistory::Request::SharedPtr&  request,
            const canopy_msgs::srv::ObjectHistory::Response::SharedPtr& response) {
            answer("object_history", *response, [&] { onObjectHistory(request, response); });
        },
        rclcpp::ServicesQoS(),
        query_group_);
    approach_srv_ = create_service<ApproachSrv>(
        "~/get_approach_pose",
        [this](
            const ApproachSrv::Request::SharedPtr&  request,
            const ApproachSrv::Response::SharedPtr& response) {
            answer("get_approach_pose", *response, [&] { onGetApproachPose(request, response); });
        },
        rclcpp::ServicesQoS(),
        query_group_);
    // Answered later: once the detectors' answers are in the map.
    look_now_srv_ = create_service<canopy_msgs::srv::LookNow>(
        "~/look_now",
        [this](
            const std::shared_ptr<rmw_request_id_t>&             header,
            const canopy_msgs::srv::LookNow::Request::SharedPtr& request) {
            guard("look_now", [&] { onLookNow(header, request); });
        });
    // Answered later: the pictures are looked through one at a time.
    search_views_srv_ = create_service<canopy_msgs::srv::SearchViews>(
        "~/search_views",
        [this](
            const std::shared_ptr<rmw_request_id_t>&                 header,
            const canopy_msgs::srv::SearchViews::Request::SharedPtr& request) {
            guard("search_views", [&] { onSearchViews(header, request); });
        });
    get_view_srv_ = create_service<canopy_msgs::srv::GetView>(
        "~/get_view",
        [this](
            const canopy_msgs::srv::GetView::Request::SharedPtr&  request,
            const canopy_msgs::srv::GetView::Response::SharedPtr& response) {
            answer("get_view", *response, [&] { onGetView(request, response); });
        },
        rclcpp::ServicesQoS(),
        query_group_);
    forget_views_srv_ = create_service<canopy_msgs::srv::ForgetViews>(
        "~/forget_views",
        [this](
            const canopy_msgs::srv::ForgetViews::Request::SharedPtr&  request,
            const canopy_msgs::srv::ForgetViews::Response::SharedPtr& response) {
            serve("forget_views", *response, [&] { onForgetViews(request, response); });
        });
    segment_client_ = create_client<canopy_msgs::srv::Segment>(views_segmenter_);
    if (!route_server_.empty())
    {
        route_client_ =
            create_client<nav2_msgs::srv::SetRouteGraph>(route_server_ + "/set_route_graph");
    }
    change_report_srv_ = create_service<canopy_msgs::srv::ChangeReport>(
        "~/change_report",
        [this](
            const canopy_msgs::srv::ChangeReport::Request::SharedPtr&  request,
            const canopy_msgs::srv::ChangeReport::Response::SharedPtr& response) {
            answer("change_report", *response, [&] { onChangeReport(request, response); });
        },
        rclcpp::ServicesQoS(),
        query_group_);
    judge_change_srv_ = create_service<canopy_msgs::srv::JudgeChange>(
        "~/judge_change",
        [this](
            const canopy_msgs::srv::JudgeChange::Request::SharedPtr&  request,
            const canopy_msgs::srv::JudgeChange::Response::SharedPtr& response) {
            serve("judge_change", *response, [&] { onJudgeChange(request, response); });
        });
    set_pace_srv_ = create_service<canopy_msgs::srv::SetPace>(
        "~/set_pace",
        [this](
            const canopy_msgs::srv::SetPace::Request::SharedPtr&  request,
            const canopy_msgs::srv::SetPace::Response::SharedPtr& response) {
            serve("set_pace", *response, [&] { onSetPace(request, response); });
        });
    track_srv_ = create_service<canopy_msgs::srv::Track>(
        "~/track",
        [this](
            const canopy_msgs::srv::Track::Request::SharedPtr&  request,
            const canopy_msgs::srv::Track::Response::SharedPtr& response) {
            serve("track", *response, [&] { onTrack(request, response); });
        });
    report_handling_srv_ = create_service<canopy_msgs::srv::ReportHandling>(
        "~/report_handling",
        [this](
            const canopy_msgs::srv::ReportHandling::Request::SharedPtr&  request,
            const canopy_msgs::srv::ReportHandling::Response::SharedPtr& response) {
            serve("report_handling", *response, [&] { onReportHandling(request, response); });
        });
    tell_place_srv_ = create_service<canopy_msgs::srv::TellPlace>(
        "~/tell_place",
        [this](
            const canopy_msgs::srv::TellPlace::Request::SharedPtr&  request,
            const canopy_msgs::srv::TellPlace::Response::SharedPtr& response) {
            serve("tell_place", *response, [&] { onTellPlace(request, response); });
        });
    // Answered later: the world is written on the saver's thread.
    save_srv_ = create_service<TriggerSrv>(
        "~/save",
        [this](
            const std::shared_ptr<rmw_request_id_t>& header,
            const TriggerSrv::Request::SharedPtr& /*request*/) {
            guard("save", [&] { onSave(header); });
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
    export_scene_graph_srv_ = create_service<TriggerSrv>(
        "~/export_scene_graph",
        [this](
            const TriggerSrv::Request::SharedPtr& /*request*/,
            const TriggerSrv::Response::SharedPtr& response) {
            serve("export_scene_graph", *response, [&] { onExportSceneGraph(response); });
        });
}

void WorldModelNode::startTimers()
{
    integrate_timer_ =
        create_wall_timer(std::chrono::duration<double>(integrate_period_s_), [this] {
            guard("integrate", [this] {
                drainCompletions();
                integratePending();
                drainSources();
                stepLooks();
                stepWaitingPlans();
                stepViewSearch();
            });
        });
    publish_timer_  = create_wall_timer(std::chrono::duration<double>(publish_period_s_), [this] {
        guard("publish", [this] {
            awaitMap();
            notePaces();
            const auto started = std::chrono::steady_clock::now();
            publishState();
            offerRoutes();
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
                    if (!autosaveDue())
                    {
                        return;
                    }
                    requestSave([this](const std::string& failure) {
                        if (!failure.empty())
                        {
                            RCLCPP_WARN(get_logger(), "autosave failed: %s", failure.c_str());
                        }
                    });
                });
            });
    }
}

void WorldModelNode::unsubscribe()
{
    map_sub_.reset();
    keepout_sub_.reset();
    for (RobotFeed& robot : robots_)
    {
        robot.odometry_sub.reset();
    }
    description_sub_.reset();
    for (CameraFeed& camera : cameras_)
    {
        camera.depth_sub.reset();
        camera.color_sub.reset();
        camera.info_sub.reset();
        camera.masks_sub.reset();
    }
}

void WorldModelNode::stopTimers()
{
    integrate_timer_.reset();
    publish_timer_.reset();
    describe_timer_.reset();
    autosave_timer_.reset();
    timing_timer_.reset();
}

void WorldModelNode::release()
{
    active_.store(false, std::memory_order_release);
    stopTimers();
    unsubscribe();
    // Runs what the planner and the saver had queued, then joins their threads; what came back is
    // applied, and answered while the services are still there.
    planner_worker_.reset();
    saver_worker_.reset();
    drainCompletions();
    abandonLooks("canopy is shutting down");
    abandonPlans("canopy is shutting down");
    snapshot_.store(nullptr, std::memory_order_release);
    snapshots_.reset();
    cameras_.clear();
    camera_specs_.clear();
    sources_.clear();
    rooms_pub_.reset();
    objects_pub_.reset();
    detections_pub_.reset();
    coverage_pub_.reset();
    walls_pub_.reset();
    floor_plan_pub_.reset();
    robots_.clear();
    markers_pub_.reset();
    describe_pub_.reset();
    timing_pub_.reset();
    events_pub_.reset();
    looked_pub_.reset();
    tracked_pub_.reset();
    passing_pub_.reset();
    next_viewpoint_srv_.reset();
    report_viewpoint_srv_.reset();
    find_objects_srv_.reset();
    approach_srv_.reset();
    history_srv_.reset();
    look_now_srv_.reset();
    set_pace_srv_.reset();
    track_srv_.reset();
    report_handling_srv_.reset();
    tell_place_srv_.reset();
    if (view_search_ && search_views_srv_)
    {
        canopy_msgs::srv::SearchViews::Response response;
        response.message = "canopy is shutting down";
        search_views_srv_->send_response(*view_search_->header, response);
    }
    search_views_srv_.reset();
    get_view_srv_.reset();
    forget_views_srv_.reset();
    change_report_srv_.reset();
    judge_change_srv_.reset();
    segment_client_.reset();
    route_client_.reset();
    view_search_.reset();
    save_srv_.reset();
    reload_srv_.reset();
    clean_up_srv_.reset();
    export_scene_graph_srv_.reset();
}

void WorldModelNode::saveIfDirty()
{
    // A save already queued is written first, so the last word on disk is this one.
    if (saver_worker_)
    {
        saver_worker_->flush();
    }
    drainCompletions();
    if (world_dir_.empty() || !dirty_)
    {
        return;
    }
    // Written here and now: the node is stopping.
    std::string failure;
    if (auto job = prepareSave(failure))
    {
        dirty_                    = false;
        const SaveOutcome outcome = writeSave(*job);
        finishSave(outcome);
        failure = outcome.failure;
    }
    if (!failure.empty())
    {
        RCLCPP_WARN(get_logger(), "mapping since the last save is lost: %s", failure.c_str());
    }
}

WorldModelNode::~WorldModelNode()
{
    // Nothing may leave a destructor: a last save that throws is logged and lost.
    try
    {
        saveIfDirty();
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR(get_logger(), "mapping since the last save is lost: %s", error.what());
    }
    // Their queued jobs reach members declared after them: finish and join while those live.
    planner_worker_.reset();
    saver_worker_.reset();
}

void WorldModelNode::onPlanner(std::function<void()> work)
{
    // Before configure there is no thread yet and nothing else touches the planner.
    if (!planner_worker_)
    {
        work();
        return;
    }
    if (!planner_worker_->post(std::move(work)))
    {
        RCLCPP_ERROR(get_logger(), "the planner's queue is full; a planner update was dropped");
    }
}

void WorldModelNode::postCompletion(std::function<void()> work)
{
    const std::lock_guard lock(completions_mutex_);
    completions_.push_back(std::move(work));
}

void WorldModelNode::drainCompletions()
{
    std::deque<std::function<void()>> ready;
    {
        const std::lock_guard lock(completions_mutex_);
        ready.swap(completions_);
    }
    for (auto& work : ready)
    {
        work();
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
    cv::Mat cells = classifyOccupancy(map->data.data(), geometry);
    if (!cells_.empty() && geometry == geometry_ && cv::countNonZero(cells != cells_) == 0)
    {
        // The same map again: SLAM may not have taken in the robot's last poses yet; runPlan
        // judges them on it once map_catch_up_s has passed.
        return;
    }
    last_map_change_ = now();
    onPlanner([this] {
        for (RobotPlanner& robot : planners_)
        {
            robot.planner.mapUpdated();
        }
    });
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

RCLCPP_COMPONENTS_REGISTER_NODE(canopy::WorldModelNode)
