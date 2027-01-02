#ifndef CANOPY__NODE__WORLD_MODEL_NODE_HPP_
#define CANOPY__NODE__WORLD_MODEL_NODE_HPP_

/**
 * @file world_model_node.hpp
 * @brief The world model on ROS: rooms, camera coverage and objects over the SLAM map.
 *
 * Inputs are the occupancy grid, aligned depth and colour, the detector's instance masks and
 * odometry. Frames count only when the base had been still for a while before they were taken: a
 * frame whose stamp trails its capture lands degrees off if it was taken while turning. Rooms are
 * segmented on the walls alone: LiDAR returns in a band above tables, sofas and beds mark what is
 * structure, and furniture that never reaches it stops cutting rooms into pieces. Outputs
 * are latched room and object arrays, a coverage grid, RViz markers, and the services the
 * exploration tree and the mission trees call. Fusion runs on the node's default callback group
 * and the queries on a group of their own, answered from snapshots; plans and saves run on worker
 * threads.
 */

#include <algorithm>
#include <atomic>
#include <canopy_msgs/msg/describe_request.hpp>
#include <canopy_msgs/msg/description.hpp>
#include <canopy_msgs/msg/detect_request.hpp>
#include <canopy_msgs/msg/instance_mask_array.hpp>
#include <canopy_msgs/msg/object_event.hpp>
#include <canopy_msgs/msg/passer_array.hpp>
#include <canopy_msgs/msg/room_array.hpp>
#include <canopy_msgs/msg/world_object_array.hpp>
#include <canopy_msgs/srv/change_report.hpp>
#include <canopy_msgs/srv/find_objects.hpp>
#include <canopy_msgs/srv/forget_views.hpp>
#include <canopy_msgs/srv/get_approach_pose.hpp>
#include <canopy_msgs/srv/get_view.hpp>
#include <canopy_msgs/srv/judge_change.hpp>
#include <canopy_msgs/srv/look_now.hpp>
#include <canopy_msgs/srv/next_viewpoint.hpp>
#include <canopy_msgs/srv/object_history.hpp>
#include <canopy_msgs/srv/report_handling.hpp>
#include <canopy_msgs/srv/report_viewpoint.hpp>
#include <canopy_msgs/srv/search_views.hpp>
#include <canopy_msgs/srv/segment.hpp>
#include <canopy_msgs/srv/set_pace.hpp>
#include <canopy_msgs/srv/tell_place.hpp>
#include <canopy_msgs/srv/track.hpp>
#include <chrono>
#include <cstdint>
#include <deque>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <functional>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <nav2_msgs/srv/set_route_graph.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <rclcpp_lifecycle/lifecycle_publisher.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <set>
#include <std_msgs/msg/header.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <string>
#include <string_view>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <utility>
#include <vector>
#include <vision_msgs/msg/detection3_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "canopy/describe/describe_scheduler.hpp"
#include "canopy/describe/object_crops.hpp"
#include "canopy/frames/keyframes.hpp"
#include "canopy/frames/look.hpp"
#include "canopy/frames/pace.hpp"
#include "canopy/frames/stillness.hpp"
#include "canopy/map/coverage_map.hpp"
#include "canopy/map/wall_layers.hpp"
#include "canopy/metrics/latency_histogram.hpp"
#include "canopy/node/detail/worker.hpp"
#include "canopy/node/sources/source_adapter.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/objects/object_search.hpp"
#include "canopy/objects/passers.hpp"
#include "canopy/objects/target_tracker.hpp"
#include "canopy/observations/hidden_area.hpp"
#include "canopy/planning/approach_pose.hpp"
#include "canopy/planning/route_graph.hpp"
#include "canopy/planning/second_look.hpp"
#include "canopy/planning/travel_field.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/query/change_report.hpp"
#include "canopy/query/object_query.hpp"
#include "canopy/rooms/room_model.hpp"
#include "canopy/rooms/room_segmentation.hpp"
#include "canopy/rooms/room_typing.hpp"
#include "canopy/store/route_graph_file.hpp"
#include "canopy/store/view_store.hpp"
#include "canopy/store/world_render.hpp"
#include "canopy/store/world_store.hpp"
#include "canopy/strategies/exploration_strategy.hpp"
#include "canopy/strategies/room_claims.hpp"
#include "canopy/world/world_snapshot.hpp"
#include "canopy_perception/depth_history.hpp"

namespace canopy
{

class WorldModelNode : public rclcpp_lifecycle::LifecycleNode
{
public:
    /**
     * @brief Declares the parameters. The world, publishers and services come with configure;
     *        the subscriptions and timers with activate.
     * @param options The node's options.
     * @throws std::invalid_argument When a parameter holds a value the node cannot use.
     */
    explicit WorldModelNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

    /// Saves the world one last time.
    ~WorldModelNode() override;

    WorldModelNode(const WorldModelNode&)            = delete;
    WorldModelNode& operator=(const WorldModelNode&) = delete;
    WorldModelNode(WorldModelNode&&)                 = delete;
    WorldModelNode& operator=(WorldModelNode&&)      = delete;

    using CallbackReturn =
        rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

    /// Resumes the world saved in world_dir the first time, and creates the publishers, the
    /// services and each camera's feed.
    CallbackReturn on_configure(const rclcpp_lifecycle::State& previous) override;
    /// Subscribes and starts fusing, publishing and the autosave.
    CallbackReturn on_activate(const rclcpp_lifecycle::State& previous) override;
    /// Unsubscribes and stops the timers; the services answer that canopy is not active.
    CallbackReturn on_deactivate(const rclcpp_lifecycle::State& previous) override;
    /// Saves the world and releases the publishers, services and feeds; the world stays in
    /// memory for the next configure.
    CallbackReturn on_cleanup(const rclcpp_lifecycle::State& previous) override;
    /// Saves the world and releases everything.
    CallbackReturn on_shutdown(const rclcpp_lifecycle::State& previous) override;

private:
    /**
     * @brief Declares every parameter and reads it into the models and settings.
     * @throws std::invalid_argument When a parameter holds a value the node cannot use.
     */
    void declareParameters();
    /// Loads the world saved in world_dir, if any, to apply once the map arrives; a world that
    /// cannot be read is set aside rather than saved over.
    void resumeSavedWorld();
    /**
     * @brief Builds the configured sources: a camera spec per camera_masks source, an adapter
     *        per other type, each subscribed.
     * @throws ConfigError On an unknown type, a missing value or a key nothing reads.
     */
    void createSources();
    /**
     * @brief Sets up the robots the world model serves: the robots parameter's, each with
     *        robot.<id>.base_frame, odom_topic and planner.* and approach.* values of its own, and
     *        claims on rooms among them; or, with none listed, one robot on base_frame and odom.
     *        Each has a planner of its own.
     * @throws ConfigError On an empty or repeated id, or a key nothing reads.
     */
    void createRobots();
    /// The parameters under @p scope, such as source.lidar, as set at start.
    [[nodiscard]] Params scopedParams(const std::string& scope);
    /**
     * @brief Makes the configured strategies, each from strategy.<name>.type (the name when
     *        unset) and its strategy.<name>.* values.
     * @throws ConfigError On an unknown type, a key nothing reads, or a default_strategy that is
     *         not among them.
     */
    void createStrategies();
    /// Creates a feed and its keyframe publishers for each camera in camera_specs_.
    void createCameraFeeds();
    /// Fuses what the sources other than cameras sent, one batch per step.
    void drainSources();
    /// Has the cameras that have any of @p missed in view look again: a LiDAR sees small things
    /// with a ray or two, so where a camera can look it has the say.
    void askCameras(std::span<const int> missed, double stamp);
    /// Has the other sources that have observed any of @p missed read again soon, also at the
    /// routine pace: a camera looks often, and would outvote what one of them still sees.
    void askSources(std::span<const int> missed);
    /// A LiDAR scan's returns into the wall band.
    void integrateScan(const ScanView& scan);
    /// Creates the subscriptions, each camera's topics among them.
    void subscribe();
    void subscribeToMap();
    /// Subscribes to the map again when one is published and none has come: the middleware may
    /// lose a latched message sent while both ends still start, and nothing works without the map.
    void awaitMap();
    /// Drops every subscription: nothing arrives while canopy is not active.
    void unsubscribe();
    /// Creates the publishers and the services.
    void advertise();
    /// Starts the periodic work: integrating, publishing, describing, timing and the autosave.
    void startTimers();
    void stopTimers();
    /// Releases the timers, subscriptions, publishers, services and camera feeds.
    void release();
    /// Saves the world when it changed since the last save, and logs a failure.
    void               saveIfDirty();
    [[nodiscard]] bool active() const;

    /// Where frames of a robot's body are in the map, by name.
    using BodyPoints = std::map<std::string, Eigen::Vector3d, std::less<>>;

    /// A frame given to the detector, kept with its depth and poses until its masks come back.
    struct Keyframe
    {
        double                                  stamp_s = 0.0;  ///< The colour frame's stamp, s.
        sensor_msgs::msg::Image::ConstSharedPtr color;
        sensor_msgs::msg::Image::ConstSharedPtr depth;
        /// The depth frame's pose in the map.
        Eigen::Isometry3d                map_from_camera = Eigen::Isometry3d::Identity();
        std::optional<Eigen::Isometry3d> map_from_base;  ///< The base's, for the self filter.
        BodyPoints                       body;  ///< The robot's own frames and its full hands.
    };

    /// A still picture a detector has looked at, with the pixels that show somebody passing.
    struct ShownFrame
    {
        double                                  stamp_s = 0.0;
        sensor_msgs::msg::Image::ConstSharedPtr color;
        std::vector<HiddenArea>                 hidden;
        Eigen::Vector2d                         from{ 0.0, 0.0 };  // The camera, map frame.
    };

    /// A camera_masks source as it runs: its depth, camera info, colour and instance-mask topics,
    /// from source.<name>.*.
    struct CameraFeed
    {
        CameraFeed(std::string feed_name, bool credits_coverage, double history_s);

        std::string name;
        std::size_t place = 0;  // Its place in cameras_, as looks name it.
        std::size_t robot = 0;  // Index into robots_ of its robot.
        std::string depth_topic;
        std::string info_topic;
        std::string color_topic;
        std::string masks_topic;
        SourceId    source      = 0;      // Its place among the sources.
        bool        coverage    = true;   // Its depth credits camera coverage.
        bool        mount_moves = false;  // On an arm: read again where held.
        // Its detector takes the stream, so that masks come of a robot that walks, too.
        bool                            on_the_move = false;
        std::optional<Intrinsics>       intrinsics;
        std::optional<CameraModel>      model;  // Its mount, once TF has it.
        std::string                     frame;  // The depth frame's id.
        canopy_perception::DepthHistory depth_history;
        canopy_perception::DepthHistory color_history;
        // Every frame of the last moments, for the masks of a detector on the stream (on_the_move).
        canopy_perception::DepthHistory                                      every_depth;
        canopy_perception::DepthHistory                                      every_color;
        std::deque<sensor_msgs::msg::Image::ConstSharedPtr>                  pending_depth;
        std::deque<canopy_msgs::msg::InstanceMaskArray::ConstSharedPtr>      pending_masks;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr             depth_sub;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr             color_sub;
        rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr        info_sub;
        rclcpp::Subscription<canopy_msgs::msg::InstanceMaskArray>::SharedPtr masks_sub;
        // Its keyframes, for a detector too slow to spend on the other frames: as requests for one
        // that takes words and an order, and as plain images for whoever shows or reads them.
        rclcpp_lifecycle::LifecyclePublisher<sensor_msgs::msg::Image>::SharedPtr still_pub;
        rclcpp_lifecycle::LifecyclePublisher<canopy_msgs::msg::DetectRequest>::SharedPtr request_pub;
        // Colour frames waiting for their transforms before the keyframe rules judge them.
        std::deque<sensor_msgs::msg::Image::ConstSharedPtr> pending_color;
        // Keyframes given to the detector whose masks have not come back, oldest first.
        std::deque<Keyframe> keyframes;
        // The frame its detector looks for the tracked thing in, until it answers; and the stamps
        // of all such frames whose answers are still out, those of earlier targets too.
        std::optional<Keyframe> tracked;
        std::vector<double>     track_asked;
        // Its newest still picture that a detector has looked at, and who passes in it.
        std::optional<ShownFrame> shown;
        KeyframeChooser           given;  // Which of its frames become keyframes.
        // Which answers of a detector that reads the camera itself are used at the routine pace.
        KeyframeChooser streamed;
        KeyframeChooser saved;  // Which of its frames are kept as pictures.
        double          fused_s = -std::numeric_limits<double>::infinity();  // The last answer's.
        // Its newest still frame that a detector gets, or whose detections were used, s.
        double kept_s = -std::numeric_limits<double>::infinity();
        // The frame whose detections nobody waits for any more: they did not come in time, s.
        double given_up_s = -std::numeric_limits<double>::infinity();

        /// Something reads its keyframes.
        [[nodiscard]] bool keyframesRead() const
        {
            return still_pub->get_subscription_count() > 0 ||
                   request_pub->get_subscription_count() > 0;
        }

        /// Its detector does answer, as far as anybody has waited for it.
        [[nodiscard]] bool answers() const { return fused_s > given_up_s; }

        /// The detections of its newest still frame are out.
        [[nodiscard]] bool awaitsDetections() const { return kept_s > fused_s && answers(); }
    };

    /// A source besides the cameras, as it runs.
    struct SourceFeed
    {
        std::unique_ptr<SourceAdapter> adapter;
        SourceId                       id    = 0;  // Its place among the sources.
        std::size_t                    robot = 0;  // Index into robots_ of its robot.
        double taken_s = -std::numeric_limits<double>::infinity();  // When it was last read.
        // What is in doubt: something it saw once then, and objects it did not find, or that
        // another did not since.
        bool             glimpsed = false;
        std::vector<int> missed;
    };

    /// The one thing the cameras keep in sight for a task.
    struct Tracking
    {
        std::string   target;  // As it was asked for: words, or an object's id.
        std::string   label;   // What the detectors are asked for.
        std::size_t   robot   = 0;
        double        until_s = 0.0;
        TargetTracker tracker;
    };

    /// The new frames a robot's cameras take at the viewpoint it is sent to, for one whose look
    /// decides something.
    struct PlannedLook
    {
        StopLook stop;
        int      target  = 0;      ///< What it looks at, by id; 0 for nothing mapped.
        bool     awaited = false;  ///< The next plan waits for it.
    };

    /// A request for a viewpoint that waits for what the robot's last look shows.
    struct WaitingPlan
    {
        std::shared_ptr<rmw_request_id_t>                   header;
        canopy_msgs::srv::NextViewpoint::Request::SharedPtr request;
        std::size_t                                         robot = 0;
        std::map<std::size_t, double> frames;  // By camera: the one whose detections it needs, s.
        double                        deadline_s = 0.0;
    };

    /// A look a task asked for, until it is answered.
    struct ActiveLook
    {
        std::shared_ptr<rmw_request_id_t> header;
        Look                              look;
        double                            asked_s    = 0.0;
        double                            deadline_s = 0.0;
        std::vector<std::string>          also;  // Words to look for.
        bool                              save = true;
        std::vector<ObjectEvent>          events;  // What happened to objects since it was asked.
        std::set<int>                     seen;    // The objects its frames showed.
    };

    void onMap(const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& map);
    /// The cells the planner and the coverage read: the map's, with the keep-out mask's occupied.
    void        updatePlanCells();
    void        onDepth(CameraFeed& camera, sensor_msgs::msg::Image::ConstSharedPtr depth);
    static void onColor(CameraFeed& camera, sensor_msgs::msg::Image::ConstSharedPtr color);
    static void
    onCameraInfo(CameraFeed& camera, const sensor_msgs::msg::CameraInfo::ConstSharedPtr& info);
    void
    onMasks(CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray::ConstSharedPtr& masks);
    void onOdometry(std::size_t robot, const nav_msgs::msg::Odometry::ConstSharedPtr& odometry);
    void onDescription(const canopy_msgs::msg::Description::ConstSharedPtr& description);

    /// Hands the plan to the planner's thread; the reply goes out once the plan is back. A strategy
    /// that plans by what the last look found waits for that first, unless it has @p waited.
    void onNextViewpoint(
        const std::shared_ptr<rmw_request_id_t>&                   header,
        const canopy_msgs::srv::NextViewpoint::Request::SharedPtr& request, bool waited = false);
    /// Plans for the requests whose detections have come, or did not in time.
    void stepWaitingPlans();
    /// Answers the waiting requests, those of @p robot alone when given, that there is no plan now.
    void abandonPlans(const std::string& why, std::optional<std::size_t> robot = std::nullopt);
    void onReportViewpoint(
        const canopy_msgs::srv::ReportViewpoint::Request::SharedPtr&  request,
        const canopy_msgs::srv::ReportViewpoint::Response::SharedPtr& response);
    void onFindObjects(
        const canopy_msgs::srv::FindObjects::Request::SharedPtr&  request,
        const canopy_msgs::srv::FindObjects::Response::SharedPtr& response) const;
    void onGetApproachPose(
        const canopy_msgs::srv::GetApproachPose::Request::SharedPtr&  request,
        const canopy_msgs::srv::GetApproachPose::Response::SharedPtr& response) const;
    /// What happened to the objects a query names (ObjectMap::history), rooms as they are now.
    void onObjectHistory(
        const canopy_msgs::srv::ObjectHistory::Request::SharedPtr&  request,
        const canopy_msgs::srv::ObjectHistory::Response::SharedPtr& response) const;
    /// Looks through a robot's cameras now; answered once what they show is settled.
    void onLookNow(
        const std::shared_ptr<rmw_request_id_t>&             header,
        const canopy_msgs::srv::LookNow::Request::SharedPtr& request);
    /// Takes what a robot did to an object: picked it up, put it down or lost it.
    void onReportHandling(
        const canopy_msgs::srv::ReportHandling::Request::SharedPtr&  request,
        const canopy_msgs::srv::ReportHandling::Response::SharedPtr& response);
    /// Takes a person's word for where something is.
    void onTellPlace(
        const canopy_msgs::srv::TellPlace::Request::SharedPtr&  request,
        const canopy_msgs::srv::TellPlace::Response::SharedPtr& response);
    /// The objects a person's word is about, those on the map first: one, several that go by its
    /// words alike, or none that is mapped. @p problem is set where it names nothing.
    [[nodiscard]] std::vector<const MappedObject*> toldOf(
        const WorldSnapshot& world, const canopy_msgs::srv::TellPlace::Request& request,
        std::string& problem) const;
    /// The place a word names, @p height high, m, for an object of that height; nullopt with
    /// @p problem set when it names none.
    [[nodiscard]] std::optional<ExpectedPlace> toldPlace(
        const WorldSnapshot& world, const canopy_msgs::srv::TellPlace::Request& request,
        const Eigen::Vector2d& size, double height, std::string& problem) const;
    /// Looks through the saved views for something; answered once all are looked through.
    void onSearchViews(
        const std::shared_ptr<rmw_request_id_t>&                 header,
        const canopy_msgs::srv::SearchViews::Request::SharedPtr& request);
    void onGetView(
        const canopy_msgs::srv::GetView::Request::SharedPtr&  request,
        const canopy_msgs::srv::GetView::Response::SharedPtr& response) const;
    /// Deletes saved views and crops for good.
    void onForgetViews(
        const canopy_msgs::srv::ForgetViews::Request::SharedPtr&  request,
        const canopy_msgs::srv::ForgetViews::Response::SharedPtr& response);
    /// What has changed since a moment, and what nobody could check, with pictures.
    void onChangeReport(
        const canopy_msgs::srv::ChangeReport::Request::SharedPtr&  request,
        const canopy_msgs::srv::ChangeReport::Response::SharedPtr& response) const;
    /// Takes a person's word on a reported change.
    void onJudgeChange(
        const canopy_msgs::srv::JudgeChange::Request::SharedPtr&  request,
        const canopy_msgs::srv::JudgeChange::Response::SharedPtr& response);
    /// The object a pick names: by its id, else the best match of its words within reach of the
    /// hand at @p at; 0 for none.
    [[nodiscard]] int pickedObject(
        const canopy_msgs::srv::ReportHandling::Request& request, const Eigen::Vector3d& at) const;
    /// Where robot @p robot's own frames, and the hands that hold something, are at @p stamp.
    [[nodiscard]] BodyPoints
    bodyAt(std::size_t robot, const builtin_interfaces::msg::Time& stamp) const;
    /// Whether what a detector calls @p label passes through and never stays.
    [[nodiscard]] bool passes(std::string_view label) const;
    /// Takes those passing out of @p masks, notes where they are, and returns the pixels they take.
    std::vector<HiddenArea> takePassers(
        const CameraFeed& camera, std::vector<MaskInput>& masks, const FrameInput& frame,
        const sensor_msgs::msg::Image::ConstSharedPtr& color);
    /// Takes those passing out of the batch the other sources filled, and notes where they are.
    void passObservations();
    /// Forgets those not seen lately, and says so.
    void forgetPassers();
    void publishPassers();
    /// What to say of those passing to a search for @p query that means them; none for any other.
    [[nodiscard]] std::optional<std::string>
    whoPasses(const WorldSnapshot& snapshot, const std::string& query) const;
    /// Which of @p body are robot @p robot's own frames: a detection around one is the robot.
    [[nodiscard]] std::vector<Eigen::Vector3f>
    ownPlaces(std::size_t robot, const BodyPoints& body) const;
    /// Keeps a thing in sight for a while, or stops.
    void onTrack(
        const canopy_msgs::srv::Track::Request::SharedPtr&  request,
        const canopy_msgs::srv::Track::Response::SharedPtr& response);
    /// Whether a detector should look for the tracked thing in @p camera's frame of @p stamp: it
    /// has answered for the last one, or taken too long.
    [[nodiscard]] bool trackWants(const CameraFeed& camera, double stamp);
    /// Asks @p camera's detector for the tracked thing alone in @p color.
    void askTracked(CameraFeed& camera, const sensor_msgs::msg::Image::ConstSharedPtr& color);
    /// Takes @p masks when they answer askTracked(), and says where the tracked thing is; false
    /// when they are the map's.
    bool takeTracked(CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray& masks);
    /// Moves what the robots hold to where their hands are now.
    void carryHeld();
    /// Holds a robot's pace for a while, over the one canopy picks.
    void onSetPace(
        const canopy_msgs::srv::SetPace::Request::SharedPtr&  request,
        const canopy_msgs::srv::SetPace::Response::SharedPtr& response);
    /// Answered from the saver's thread, once the world is written.
    void onSave(const std::shared_ptr<rmw_request_id_t>& header);
    /// Takes world_dir's world as it is on disk now, e.g. after a map editor changed it.
    void onReload(const std_srvs::srv::Trigger::Response::SharedPtr& response);
    /// Removes what exploring left that is not an object (ObjectMap::cleanUp).
    void onCleanUp(const std_srvs::srv::Trigger::Response::SharedPtr& response);
    /// Writes the world as a scene graph to world_dir/scene_graph.json, without a save.
    void onExportSceneGraph(const std_srvs::srv::Trigger::Response::SharedPtr& response);

    /**
     * @brief Runs a service's work; an exception is logged and answered with an empty response.
     *
     * @param name     The service, for the log.
     * @param response The response, reset on failure, with its message set when it has one.
     * @param work     The handler call.
     */
    template <typename Response, typename Work>
    void serve(const char* name, Response& response, Work&& work);
    /// serve() for a query: it reads only the latest snapshot, on the query callback group.
    template <typename Response, typename Work>
    void answer(const char* name, Response& response, Work&& work) const;
    /// Publishes a snapshot of the layers if one changed since the last; the fusing thread's.
    void publishSnapshot();
    /// Publishes what a fusion step did to objects on ~/object_events, rooms as they are now.
    void publishEvents(const std::vector<ObjectEvent>& events);
    /// An event as a message, its room looked up in @p rooms.
    [[nodiscard]] canopy_msgs::msg::ObjectEvent
    eventMessage(const ObjectEvent& event, const RoomModel& rooms) const;
    /// The configured name of @p source; empty for kNoSource.
    [[nodiscard]] std::string sourceName(SourceId source) const;
    /// The id of the robot @p source rides on; empty with a single robot or no source.
    [[nodiscard]] std::string robotOfSource(SourceId source) const;
    /// The latest snapshot, for any thread; nullptr while inactive.
    [[nodiscard]] std::shared_ptr<const WorldSnapshot> world() const
    {
        return snapshot_.load(std::memory_order_acquire);
    }
    /**
     * @brief Runs a timer's or subscription's work; an exception is logged and the work skipped.
     * @details The log repeats at most every 5 s for each callback, as a bad stream fails on
     * every message.
     *
     * @param name The callback, for the log.
     * @param work The call.
     */
    template <typename Work>
    void guard(const char* name, Work&& work);

    /// How often robot @p robot's cameras and sensors are used now.
    [[nodiscard]] Pace paceOf(std::size_t robot) const;
    /// When @p camera's frames are keyframes, at its robot's pace.
    [[nodiscard]] const KeyframeRule& keyframeRuleOf(const CameraFeed& camera) const;
    /// Logs each robot's pace when it changes.
    void notePaces();
    /// Whether @p camera's still frame of @p stamp should go to the detector for a look asked for.
    [[nodiscard]] bool lookWants(const CameraFeed& camera, double stamp) const;
    /// Whether the answer of a detector that reads the camera itself is used: at the routine pace,
    /// only those a detector of keyframes would have been asked for.
    [[nodiscard]] bool
    takesStreamed(CameraFeed& camera, const std::string& frame, double stamp, FrameMotion motion);
    /// Tells the keyframe rules and the looks what a still frame's detections left in doubt; @p
    /// base is where the robot's base stood, map frame.
    void noteLooked(
        CameraFeed& camera, double stamp, const std::optional<Eigen::Isometry3d>& base,
        bool streamed, const FusionOutcome& fused);
    /// Answers the looks that have seen enough, and those out of time.
    void stepLooks();
    /// Publishes what @p look changed, saves if it asked for that, and answers it.
    void finishLook(const ActiveLook& look);
    /// Answers every look still waiting that there will be none, because of @p why.
    void abandonLooks(const std::string& why);
    /// What a detector of @p camera looks for besides its own list: the words that found something
    /// before, those of the looks under way, and what was put down and not seen since.
    [[nodiscard]] std::vector<std::string> wordsFor(const CameraFeed& camera) const;
    /// Keeps the words of @p camera's looks that the detections @p masks answered.
    void rememberWords(const CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray& masks);
    /// Notes that the world is no longer as it was saved: an object, a room or what it is called.
    void markChanged()
    {
        dirty_   = true;
        changed_ = true;
    }
    /// Whether the world should be written now: a change is worth a save, and so is what moved on
    /// only beliefs and coverage while a robot explores, or for long enough at the routine pace.
    [[nodiscard]] bool autosaveDue() const;

    /// Integrates queued depth frames and masks old enough for their transform to exist.
    void integratePending();
    /// Has the cameras of @p robot take new frames at @p viewpoint, by @p rule each way it faces.
    void planLook(std::size_t robot, const Viewpoint& viewpoint, LookRule rule, bool awaited);
    /// What the planned look of @p robot needs from where its base stands, map frame, the way it
    /// faces; null where that is not its viewpoint.
    [[nodiscard]] Look* lookFrom(std::size_t robot, const std::optional<Eigen::Isometry3d>& base);
    /// The cameras that the planned look of @p robot waits for, while the robot stands at it: those
    /// whose detectors answer.
    [[nodiscard]] std::vector<std::size_t> stillLooking(std::size_t robot);
    /// Publishes the colour frames up to @p horizon that are keyframes, and keeps them.
    void takeKeyframes(CameraFeed& camera, double horizon);
    /// Notes the still frame @p camera kept at @p stamp, and says since when each of its robot's
    /// cameras has kept one.
    void noteKept(CameraFeed& camera, double stamp);
    void integrateMasks(CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray& masks);
    /// Re-segments the rooms on the walls-only map and publishes it with the floor plan.
    void resegment();
    /// The map with furniture cleared: occupied cells no wall-height return backs up.
    [[nodiscard]] cv::Mat structureCells() const;
    /// The furniture in @p plan, the floor plan: its solid cells less wall-height returns and
    /// bands too thin to be furniture. Empty when @p plan is.
    [[nodiscard]] cv::Mat furnitureCells(const cv::Mat& plan) const;
    /// The LiDAR's walls are on and have seen enough to segment rooms on.
    [[nodiscard]] bool structureReady() const;
    /// The box an object is shown and approached by: the map's outline of it when it has one.
    [[nodiscard]] Footprint footprintOf(const MappedObject& object) const;
    /// Takes pending_restore_ onto the current map; false when it did not fit and was set aside.
    bool applyRestore();
    /// Types the rooms from their objects; marks the world dirty when a type changed.
    void typeRooms();
    /// Parts open rooms by what stands in them (RoomModel::partByUse); whether any was.
    bool partRooms();
    void publishState();
    /// Publishes ~/timing: percentiles of each timed path since the last publication.
    void publishTiming();
    void publishMarkers(const std::vector<CoverageTally>& tallies);
    /// The run so far: viewpoints in order, glimpses, and where the camera looks.
    void appendRunMarkers(
        visualization_msgs::msg::MarkerArray& markers, const rclcpp::Time& stamp, int& id) const;
    /// Adds each robot's pose to its trail once it has moved on.
    void extendTrails();
    void requestDescriptions();
    /// A save the fusing thread prepared: everything the saver's thread writes, copied.
    struct SaveJob
    {
        SavedWorld                world;
        Crops                     crops;
        cv::Mat                   plan;         // The floor plan.
        cv::Mat                   kept_out;     // Its cells the keep-out mask closes, non-zero.
        cv::Mat                   room_labels;  // The rooms on the plan, for the picture.
        std::vector<RenderRoom>   rooms;
        std::vector<RouteRoom>    route_rooms;  // By room label, from 1.
        std::vector<RenderObject> objects;
        cv::Mat                   wall_hits;       // North up, as map.pgm.
        std::string               scene_graph;     // Written as scene_graph.json.
        std::optional<WorldStamp> stamp;           // world.yaml's as this node last wrote it.
        std::uint64_t             stamp_read = 0;  // stamp_reads_ when stamp was taken.
    };
    /// What a save left: why it failed, empty if it did not, and world.yaml's stamp now.
    struct SaveOutcome
    {
        std::string               failure;
        std::optional<WorldStamp> stamp;
        bool                      wrote_world = false;  // world.yaml was written: stamp is new.
        bool                      new_routes  = false;  // The route graph is another than before.
    };
    /// Copies what a save writes; nullopt, with @p failure set, when there is nothing to save.
    [[nodiscard]] std::optional<SaveJob> prepareSave(std::string& failure);
    /// Writes a prepared save to world_dir; any thread, one at a time.
    [[nodiscard]] SaveOutcome writeSave(const SaveJob& job) const;
    /// Takes a written save's result on the fusing thread.
    void finishSave(const SaveOutcome& outcome);
    /// Has the route server load the saved route graph, once for each that it has not had: when it
    /// comes up and after a save that changed it.
    void offerRoutes();
    /**
     * @brief Saves on the saver's thread.
     * @param done Runs on the fusing thread once the save is written, with why it failed, empty
     *             if it did not.
     */
    void requestSave(const std::function<void(const std::string&)>& done);
    /// Keeps a JPEG crop the saver's thread encoded, if its object is still on the map.
    void keepCrop(int id, ObjectCrop crop);
    /// Keeps a JPEG view of a room the saver's thread encoded.
    void keepRoomView(const std::string& room_id, std::vector<std::uint8_t> jpeg);
    /// Published, drawn and answered for: not removed, and confirmed rather than one glimpse.
    [[nodiscard]] bool shown(const MappedObject& object) const
    {
        return object.state != ObjectState::kRemoved && objects_.confirmed(object);
    }
    /// The map as a floor plan: rooms closed by the walls seen above the furniture, furniture solid.
    [[nodiscard]] cv::Mat floorPlan() const;
    /// Where confirmed floor objects stand, their boxes grown by the fit's reach, CV_8U 255.
    [[nodiscard]] cv::Mat floorObjects() const;
    /// @p cells as an OccupancyGrid on the current map: free 0, occupied 100, unknown -1.
    [[nodiscard]] nav_msgs::msg::OccupancyGrid gridMessage(const cv::Mat& cells) const;

    /// Whether robot @p robot's base had been still over settle_s before @p stamp.
    [[nodiscard]] bool wasStill(std::size_t robot, double stamp) const;
    /// Whether a frame taken while moving was steady enough to show absence and new candidates.
    [[nodiscard]] bool wasSteady(std::size_t robot, double stamp) const;
    /// Whether the camera of @p frame held its view (TF in the map) over settle_s before @p stamp:
    /// a body tilting for a posture is still to the odometry but not to the camera.
    [[nodiscard]] bool viewStill(const std::string& frame, double stamp) const;
    /// Whether @p camera's frame @p frame was still before @p stamp: its robot's base, and the
    /// view itself where the mount moves.
    [[nodiscard]] bool
    cameraStill(const CameraFeed& camera, const std::string& frame, double stamp) const;
    [[nodiscard]] std::optional<Eigen::Isometry3d>
    mapFrom(const std::string& frame, const builtin_interfaces::msg::Time& stamp) const;
    /// Robot @p robot's base on the map, from TF.
    [[nodiscard]] std::optional<Pose2D> robotPose(std::size_t robot) const;
    /// The index of the robot a request names; empty names the first. Nothing for an unknown one.
    [[nodiscard]] std::optional<std::size_t> robotNamed(std::string_view id) const;
    /// What to answer a request that names a robot canopy does not serve.
    [[nodiscard]] std::string              noRobot(std::string_view id) const;
    [[nodiscard]] std::vector<SearchMatch> matchObjects(
        const WorldSnapshot& world, const std::string& query, const std::string& room,
        const std::vector<float>& query_embedding) const;
    /// A find_objects request as a query; nullopt with @p problem set when it names an unknown
    /// room, object or relation.
    [[nodiscard]] std::optional<ObjectQuery> queryOf(
        const WorldSnapshot& world, const canopy_msgs::srv::FindObjects::Request& request,
        std::string& problem) const;
    [[nodiscard]] canopy_msgs::msg::WorldObject
    toMessage(const WorldSnapshot& world, const MappedObject& object, double now_s) const;
    /// A place an object is expected at with a likelihood of @p share, as published.
    [[nodiscard]] static canopy_msgs::msg::ExpectedPlace
    toMessage(const WorldSnapshot& world, const ExpectedPlace& place, double share);
    /// Where a thing nobody has mapped may be, as published at @p now_s, likeliest first.
    [[nodiscard]] std::vector<canopy_msgs::msg::ExpectedPlace>
    toldMessages(const WorldSnapshot& world, const ToldThing& thing, double now_s) const;
    [[nodiscard]] std::optional<DepthImage> depthView(const sensor_msgs::msg::Image& image);
    void                                    updateCameraModel(
                                           CameraFeed& camera, const std::string& frame, const builtin_interfaces::msg::Time& stamp);
    /// Crops, from a still frame, confirmed objects that have none, a few at a time.
    void                 cropUnseen(const DepthView& view, const sensor_msgs::msg::Image& color);
    static constexpr int kCropsPerFrame = 2;  // Each one is a JPEG encode on the saver thread.
    /// Keeps what @p mask shows of @p object from @p bearing, once encoded.
    void storeCrop(
        const MappedObject& object, const sensor_msgs::msg::Image& color, const MaskInput& mask,
        double score, double bearing);
    /// Keeps a picture of the room robot @p robot stands in: the newest, or the one whose masks
    /// come next.
    void storeRoomView(std::size_t robot);
    /// Keeps a frame as a view of the room it was taken in.
    void pictureRoom(const ShownFrame& shown);
    /// A second look chosen on the fusion thread: where to stand, and which glimpses to face.
    struct SecondLook
    {
        Eigen::Vector2d spot = Eigen::Vector2d::Zero();
        GlimpseGroup    group;
    };
    /// Back to where the base stood when the nearest glimpse was seen, while a sighting still
    /// confirms it and the spot is standable and reachable, facing it and every other glimpse seen
    /// from about there.
    [[nodiscard]] std::optional<SecondLook> secondLookSpot(std::size_t robot, const Pose2D& pose);

    /// What one plan needs, copied on the fusion thread so the planner's thread owns it.
    struct PlanJob
    {
        ExplorationStrategy*                  strategy = nullptr;  // Not null: one of strategies_.
        std::size_t                           asker    = 0;  // Index into robots_ of who asked.
        Pose2D                                robot;
        std::shared_ptr<const WorldSnapshot>  world;
        std::optional<SecondLook>             second_look;
        cv::Mat                               floor_known;  // For strategies with the camera pass.
        std::string                           target;
        std::string                           room_id;
        double                                now_s            = 0.0;
        bool                                  new_run          = false;  // As PlanningContext's.
        double                                map_changed_s    = 0.0;    // SLAM's last new map.
        std::uint64_t                         journals_applied = 0;
        std::chrono::steady_clock::time_point started;
    };
    /// A plan back from the planner's thread, with what it wrote on its copy of the coverage map.
    struct PlanOutcome
    {
        Plan                                  plan;
        std::string                           pass;  // The strategy's pass that planned it.
        std::optional<SecondLook>             second_look;
        CoverageJournal                       journal;
        std::uint64_t                         journal_seq = 0;
        std::chrono::steady_clock::time_point started;
        std::size_t                           asker = 0;  // Index into robots_ of who asked.
        std::string                           target;     // What a search looked for.
        std::optional<VainSearch>             in_vain;
        bool                                  decides = false;  // As StrategyPlan's.
    };
    /// On the planner's thread: the planner's calls for one request.
    [[nodiscard]] PlanOutcome runPlan(PlanJob job);
    /// On the fusion thread: the coverage map takes the planner's writes, and the reply goes out.
    void finishPlan(const std::shared_ptr<rmw_request_id_t>& header, PlanOutcome outcome);
    /// On the planner's thread: applies to @p copy the journals the fusion thread has not
    /// replayed yet, then records on it.
    void catchUp(CoverageMap& copy, std::uint64_t journals_applied);
    /// On the planner's thread: what was recorded on @p copy, numbered in the order made.
    [[nodiscard]] std::pair<CoverageJournal, std::uint64_t> keepJournal(CoverageMap& copy);
    /// On the fusion thread: replays a journal the planner made; they arrive in order.
    void applyJournal(const CoverageJournal& journal, std::uint64_t seq);
    /// Queues a call on the planner, which only the planner's thread touches once configured.
    void onPlanner(std::function<void()> work);
    /// A thing the saved views show, while they are being looked through.
    struct ViewFind
    {
        Eigen::AlignedBox3d box;           // Map frame, m.
        float               score = 0.0F;  // In the view that shows it best.
        int                 views = 0;     // That show it.
        std::size_t         view  = 0;     // The one that shows it best: index into the search's.
        cv::Rect            area;          // Its pixels there.
    };
    /// A look through the saved views, one at a time, answered when it is through.
    struct ViewSearch
    {
        std::shared_ptr<rmw_request_id_t>                 header;
        canopy_msgs::srv::SearchViews::Request::SharedPtr request;
        std::vector<SavedView>                            views;  // To look through, in order.
        std::size_t                 next     = 0;    // Of them, the one being looked at.
        std::size_t                 searched = 0;    // Those the segmenter has answered for.
        std::size_t                 kept     = 0;    // All the question is about.
        double                      asked_s  = 0.0;  // When the one being looked at was begun, s.
        std::optional<std::int64_t> pending;         // The segmenter's request under way.
        std::string                 failure;         // The last one's, when it failed.
        std::vector<ViewFind>       finds;
    };
    /// Opens the store of pictures beside the world, at configure.
    void createViews();
    /// Takes in the pictures an earlier session kept, their stamps moved by @p shift_s.
    void openViews(double shift_s);
    /// Keeps a still frame as a picture when it shows what none kept lately does, @p hidden blurred.
    void keepView(
        CameraFeed& camera, const DepthView& seen,
        const sensor_msgs::msg::Image::ConstSharedPtr& color,
        const std::vector<HiddenArea>&                 hidden);
    /// The views of a room, nullptr for all, and of a time, zero for an open end.
    [[nodiscard]] ViewFilter filterOf(
        const Room* room, const builtin_interfaces::msg::Time& since,
        const builtin_interfaces::msg::Time& until) const;
    /// A view as messages have it, with the rooms it shows a good part of as they are now.
    [[nodiscard]] canopy_msgs::msg::SavedView messageOf(const SavedView& view) const;
    /// Whether somebody has asked to forget the pictures of @p at, map frame, taken at @p stamp_s,
    /// while its masks were out.
    [[nodiscard]] bool isForgotten(double stamp_s, const Eigen::Vector2d& at) const;
    /// The same for what a whole frame shows.
    [[nodiscard]] bool isForgotten(const DepthView& seen) const;
    /// Reads the search's next view, or ends the search.
    void lookThroughNextView();
    /// Asks the segmenter about view @p number, as read.
    void segmentView(std::size_t number, const cv::Mat& picture, const cv::Mat& depth);
    /// Takes the segmenter's masks of view @p number into the search's finds.
    void takeViewMasks(
        std::size_t number, const cv::Mat& depth, const canopy_msgs::srv::Segment::Response& answer);
    /// Adds a find, or strengthens the one at its place.
    void noteViewFind(const ViewFind& find);
    void finishViewSearch();
    /// Gives up on a view the segmenter does not answer for.
    void stepViewSearch();
    /// The object the map has where something of box @p box, map frame, was found, and of about its
    /// size, other than a table or shelf; nullptr for none.
    [[nodiscard]] const MappedObject* objectLike(const Eigen::AlignedBox3d& box) const;
    /// A picture kept of a place, as messages have it.
    struct Picture
    {
        canopy_msgs::msg::SavedView        view;
        sensor_msgs::msg::RegionOfInterest roi;  // The place's pixels.
    };
    /// The best of @p views of a place from between two times, s: one in which nothing stands
    /// before the place, unless @p hidden_too.
    [[nodiscard]] std::optional<Picture> pictureOf(
        std::span<const SavedView> views, double from_s, double to_s, const Spot& place,
        bool hidden_too) const;
    /// Whether the depth of @p view reaches a box of the map, nothing standing before it.
    [[nodiscard]] bool
    reaches(const SavedView& view, const Footprint& box, double z_min, double z_max) const;
    /// Queues work for the fusion thread, from another thread.
    void postCompletion(std::function<void()> work);
    /// Runs what other threads queued for the fusion thread.
    void drainCompletions();

    // Parameters.
    std::string  map_frame_  = "map";
    std::string  base_frame_ = "base_footprint";
    std::string  world_dir_;
    bool         require_stillness_    = true;
    double       moving_max_turn_rate_ = 0.3;   // rad/s, at every odometry sample of settle_s_.
    double       moving_max_tf_age_s_  = 0.05;  // Nearest odometry sample to a moving frame, s.
    double       still_linear_         = 0.05;
    double       still_angular_        = 0.05;
    double       settle_s_             = 1.0;
    double       still_view_rad_       = 0.05;
    KeyframeRule keyframe_rule_;
    /// At the routine pace: pace.routine.*, with keyframe.*'s view limits.
    KeyframeRule routine_rule_{ .period_s = 60.0, .min_gap_s = 10.0, .max_rechecks = 4 };
    double       routine_source_gap_s_      = 5.0;    // Between two reads of a LiDAR or 3D source.
    double       routine_autosave_period_s_ = 600.0;  // While only beliefs and coverage move on.
    PaceMode     pace_mode_                 = PaceMode::kAuto;
    double       pace_idle_s_               = 180.0;
    LookRule     look_rule_;
    double       look_timeout_s_     = 20.0;
    std::size_t  keyframe_max_       = 80;
    double       keyframe_max_age_s_ = 180.0;
    double       tf_wait_s_          = 0.2;
    double       resegment_period_s_ = 5.0;
    double       map_catch_up_s_     = 15.0;
    double       autosave_period_s_  = 60.0;
    double       integrate_period_s_ = 0.05;
    double       publish_period_s_   = 1.0;
    double       describe_period_s_  = 2.0;
    double       timing_period_s_    = 10.0;  ///< 0: ~/timing is not published.
    /// A camera_masks source: an RGB-D camera whose instance masks are lifted through its depth.
    struct CameraSpec
    {
        std::string name;
        SourceId    source = 0;
        std::size_t robot  = 0;  // Index into robots_ of the robot it rides on.
        std::string depth_topic;
        std::string info_topic;
        std::string color_topic;
        std::string masks_topic;
        bool        coverage    = true;   // Its depth credits camera coverage.
        bool        mount_moves = false;  // On an arm: read again where held.
    };
    std::vector<CameraSpec> camera_specs_;
    std::string             keepout_topic_;  // planning.keepout_mask_topic; empty: no mask.
    bool   resumed_             = false;  // The saved world is loaded once, at the first configure.
    bool   describe_            = false;
    int    describe_min_crop_   = 32;
    int    describe_room_views_ = 3;
    int    describe_view_max_px_ = 512;  ///< Longest side of a stored room view, px.
    bool   structure_enabled_    = true;
    double structure_dilate_     = 0.30;

    SearchParams search_;  // How find_objects, object_history and get_approach_pose score a query.

    // The model.
    CoverageMap coverage_;
    ObjectMap   objects_;
    /// A robot's planner, with what it planned and how that went.
    struct RobotPlanner
    {
        ViewpointPlanner planner;
        double           stale_judged_s = 0.0;  // When it was last judged on an old map.
    };
    // By robot; touched only on the planner's thread once configured (onPlanner, runPlan).
    std::vector<RobotPlanner> planners_;
    PlannerParams             planner_params_;  // What robots have that set none of their own.
    TravelField               reach_;           // From a robot, for second looks.
    RoomSegmentationParams    segmentation_params_;
    RoomUseParams             room_uses_;
    ApproachParams            approach_params_;
    RouteGraphParams          route_params_;
    // Of the robot's top speed, %, by the type of the room a lane runs through.
    std::map<std::string, double, std::less<>> route_speeds_;
    std::string                                route_server_;  // Its node's name; empty for none.
    bool          routes_kept_    = false;  // The saved route graph is of the world as it stands.
    bool          routes_offered_ = false;  // The route server that is up has been given it.
    RoomTypeTable room_types_;
    MapFitParams  map_fit_params_;

    cv::Mat cells_;
    cv::Mat plan_cells_;  // cells_, the keep-out mask's cells occupied
    nav_msgs::msg::OccupancyGrid::ConstSharedPtr                  keepout_mask_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr keepout_sub_;
    GridGeometry                                                  geometry_;
    bool                                                          map_changed_ = false;
    rclcpp::Time              last_segmented_{ 0, 0, RCL_ROS_TIME };
    rclcpp::Time              last_map_change_{ 0, 0, RCL_ROS_TIME };
    RoomModel                 rooms_;
    DescribeScheduler         describe_scheduler_;
    std::optional<SavedWorld> pending_restore_;
    double                    frame_yaw_    = 0.0;  // The walls' yaw, which boxes lie along.
    double                    max_wall_gap_ = 2.5;  // Longest hidden wall the plan closes, m.
    double        max_furniture_depth_      = 1.2;  // Longest other unseen stretch it closes, m.
    double        min_wall_run_   = 0.3;  // Straight wall either side that makes a gap a wall's, m.
    double        max_wall_crack_ = 0.3;  // Free gap in such a wall closed in the plan, m.
    double        min_furniture_depth_ = 0.2;  // Thinner solid bands are walls to the map fit, m.
    double        second_look_reach_   = 3.0;  // Farthest walk back to a glimpse, m.
    CleanupParams cleanup_params_;             // What ~/clean_up takes out.
    LookLedger    looked_again_;               // Glimpses already given their second look.
    SecondLookLimits second_look_limits_;
    // Object boxes taken from the map, replaced whole: snapshots share it.
    std::shared_ptr<const FittedBoxes> fitted_ = std::make_shared<const FittedBoxes>();
    struct Visit
    {
        double              x      = 0.0;
        double              y      = 0.0;
        std::uint32_t       id     = 0;
        bool                glance = false;  // A second look at a glimpse.
        std::optional<bool> reached;         // Unset until the tree reports it.
        std::size_t         robot = 0;       // Index into robots_ of who was sent.
    };
    std::vector<Visit>       visits_;  // Every viewpoint issued, in order, for RViz.
    WallLayers               walls_;
    int                      structure_cells_segmented_ = 0;
    std::vector<std::string> source_names_;    // The sources parameter.
    std::vector<std::size_t> source_robots_;   // Each source's robot, by source id.
    std::vector<std::string> strategy_names_;  // The strategies parameter.
    std::string              default_strategy_ = "room_by_room";
    /// A strategy, whose next() runs on the planner's thread only, and when it was last asked, s.
    struct StrategyRun
    {
        std::unique_ptr<ExplorationStrategy> strategy;
        double                               asked_s = -std::numeric_limits<double>::infinity();
    };
    // Each robot's own strategies, by name, made at configure: a strategy keeps the state of one
    // exploration.
    std::vector<std::map<std::string, StrategyRun, std::less<>>> strategies_;
    std::vector<SourceFeed> sources_;  // Besides cameras, configure to cleanup.

    std::deque<CameraFeed> cameras_;  // A deque: callbacks hold references into it.
    std::vector<float>     depth_scratch_;
    /// A robot the world model serves: its base for its pose, its odometry for its stillness.
    struct RobotFeed
    {
        std::string              id;  // Empty with one robot.
        std::string              base_frame;
        std::string              odom_topic;
        PaceKeeper               pace;
        std::deque<MotionSample> motion{};
        /// When it stopped for a look whose masks are to bring its room's picture, s.
        double room_view_due_s = -std::numeric_limits<double>::infinity();
        rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub{};
        std::optional<Pace>                                      noted_pace{};  // Last logged.
        /// TF frames of its arms and hands: a detection around one is the robot itself.
        std::vector<std::string> self_frames{};
        /// How far outside a detection's box one of them still makes it the robot's, m.
        double self_margin_m = 0.03;
        /// Its size, speeds and how it plans; and how it stands before a thing.
        PlannerParams  planner{};
        ApproachParams approach{};
        /// The viewpoint it is walking to, and the grid that one's predicted targets index.
        std::optional<Viewpoint> heading_to{};
        GridGeometry             predicted_on{};
        /// The look it is walking to or takes, until the next plan.
        std::optional<PlannedLook> planned_look{};
        /// Where it has walked, for RViz.
        nav_msgs::msg::Path                                                  trail{};
        rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::Path>::SharedPtr trail_pub{};
    };
    /// Gives @p robot the common planner.* and approach.* values, with those among @p own over them.
    void                        readBody(const Params& own, RobotFeed& robot) const;
    std::vector<RobotFeed>      robots_;  // At least one; the first answers requests naming none.
    std::vector<std::string>    robot_names_;  // The robots parameter; empty for a single robot.
    std::vector<std::string>    self_frames_;  // The single robot's.
    double                      self_margin_m_   = 0.03;  // The single robot's, m.
    double                      claim_timeout_s_ = 120.0;
    std::unique_ptr<RoomClaims> claims_;  // Rooms the robots work in; with several robots only.
    ObjectCrops                 crops_;
    double last_scan_fusion_ = -1e9;  // When scans alone last went to the objects, s.
    std::map<std::string, std::deque<std::vector<std::uint8_t>>> room_views_;  // JPEGs by room id.
    bool                                                         dirty_ = false;
    bool                  changed_ = false;  // Dirty by more than beliefs and coverage.
    rclcpp::Time          last_save_{ 0, 0, RCL_ROS_TIME };
    bool                  explored_ = false;  // Loaded from disk, or an exploration of it finished.
    std::list<ActiveLook> looks_;
    std::list<WaitingPlan>   waiting_plans_;
    std::optional<Tracking>  tracking_;
    TargetTrackerParams      track_params_;
    double                   track_max_depth_ = 8.0;  // Farther depth is no use for a target, m.
    double                   track_answer_s_ = 1.0;  // An answer later than this is not waited for.
    std::vector<std::string> passing_labels_{ "person" };
    double                   passing_forget_s_ = 8.0;
    std::optional<Passers>   passers_;  // Set once the parameters are read.
    // The last frame whose detections were searched for them, s; 0 before the first.
    std::atomic<double> passers_sought_s_{ 0.0 };
    // passers_ as last published, for the snapshots.
    std::shared_ptr<const std::vector<Passer>> seen_passers_ =
        std::make_shared<const std::vector<Passer>>();
    std::vector<float> passing_depth_;  // The last frame's depth without those passing.
    /// Words tasks had detectors look for that found something, newest first: looked for from then
    /// on, so that those objects are recognised again.
    std::deque<std::string>      words_;
    static constexpr std::size_t kMaxWords = 16;  // Each costs a detector a pass per frame.
    // Frames since the last viewpoint, by what became of them.
    struct FrameTally
    {
        int used      = 0;
        int moving    = 0;
        int no_depth  = 0;
        int no_pose   = 0;
        int dropped   = 0;  // Pushed out of a full queue before its turn came.
        int idle      = 0;  // Not needed at the routine pace.
        int realigned = 0;  // Taken with a pose that was off, and put right.
    };
    FrameTally depth_tally_;
    FrameTally mask_tally_;
    int        keyframes_taken_ = 0;  // Since the last viewpoint.
    int        views_moving_    = 0;  // Still frames viewStill rejected, since the last viewpoint.
    int        keyframes_published_ = 0;  // Since ~/timing was last published.
    // Time this node's own work takes, since the last viewpoint: what keeps the world model
    // real time beside a detector's queue.
    /// One timed path, counted twice: since the last viewpoint, for that viewpoint's log line, and
    /// since ~/timing was last published.
    struct TimedPath
    {
        LatencyHistogram since_viewpoint;
        LatencyHistogram since_publish;
        void             record(std::chrono::steady_clock::duration took)
        {
            since_viewpoint.record(took);
            since_publish.record(took);
        }
    };
    TimedPath depth_timing_;        // Coverage from one depth frame.
    TimedPath mask_timing_;         // Lifting and associating one frame's masks.
    TimedPath cloud_timing_;        // One LiDAR cloud into the wall map.
    TimedPath observation_timing_;  // One batch of 3D observations into the object map.
    TimedPath state_timing_;        // Rooms, floor plan and everything published once a second.
    TimedPath plan_timing_;         // One next_viewpoint plan.

    // ROS plumbing. The frame history is read first: the transforms kept must reach as far back.
    double                     frame_history_s_;
    tf2_ros::Buffer            tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    std::chrono::steady_clock::time_point map_due_;  // When a published map is overdue.
    rclcpp::Subscription<canopy_msgs::msg::Description>::SharedPtr description_sub_;

    rclcpp_lifecycle::LifecyclePublisher<canopy_msgs::msg::RoomArray>::SharedPtr rooms_pub_;
    rclcpp_lifecycle::LifecyclePublisher<canopy_msgs::msg::WorldObjectArray>::SharedPtr objects_pub_;
    rclcpp_lifecycle::LifecyclePublisher<vision_msgs::msg::Detection3DArray>::SharedPtr
                                                                                  detections_pub_;
    rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::OccupancyGrid>::SharedPtr coverage_pub_;
    rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::OccupancyGrid>::SharedPtr walls_pub_;
    rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::OccupancyGrid>::SharedPtr floor_plan_pub_;
    rclcpp_lifecycle::LifecyclePublisher<visualization_msgs::msg::MarkerArray>::SharedPtr
        markers_pub_;
    rclcpp_lifecycle::LifecyclePublisher<canopy_msgs::msg::DescribeRequest>::SharedPtr describe_pub_;
    rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
                                                                                     timing_pub_;
    rclcpp_lifecycle::LifecyclePublisher<canopy_msgs::msg::ObjectEvent>::SharedPtr   events_pub_;
    rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::Header>::SharedPtr           looked_pub_;
    rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseStamped>::SharedPtr tracked_pub_;
    rclcpp_lifecycle::LifecyclePublisher<canopy_msgs::msg::PasserArray>::SharedPtr   passing_pub_;

    rclcpp::Service<canopy_msgs::srv::NextViewpoint>::SharedPtr   next_viewpoint_srv_;
    rclcpp::Service<canopy_msgs::srv::ReportViewpoint>::SharedPtr report_viewpoint_srv_;
    rclcpp::Service<canopy_msgs::srv::FindObjects>::SharedPtr     find_objects_srv_;
    rclcpp::Service<canopy_msgs::srv::GetApproachPose>::SharedPtr approach_srv_;
    rclcpp::Service<canopy_msgs::srv::ObjectHistory>::SharedPtr   history_srv_;
    rclcpp::Service<canopy_msgs::srv::LookNow>::SharedPtr         look_now_srv_;
    rclcpp::Service<canopy_msgs::srv::SetPace>::SharedPtr         set_pace_srv_;
    rclcpp::Service<canopy_msgs::srv::Track>::SharedPtr           track_srv_;
    rclcpp::Service<canopy_msgs::srv::ReportHandling>::SharedPtr  report_handling_srv_;
    rclcpp::Service<canopy_msgs::srv::TellPlace>::SharedPtr       tell_place_srv_;
    rclcpp::Service<canopy_msgs::srv::SearchViews>::SharedPtr     search_views_srv_;
    rclcpp::Service<canopy_msgs::srv::GetView>::SharedPtr         get_view_srv_;
    rclcpp::Service<canopy_msgs::srv::ForgetViews>::SharedPtr     forget_views_srv_;
    rclcpp::Service<canopy_msgs::srv::ChangeReport>::SharedPtr    change_report_srv_;
    rclcpp::Service<canopy_msgs::srv::JudgeChange>::SharedPtr     judge_change_srv_;
    rclcpp::Client<canopy_msgs::srv::Segment>::SharedPtr          segment_client_;
    rclcpp::Client<nav2_msgs::srv::SetRouteGraph>::SharedPtr      route_client_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr            save_srv_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr            reload_srv_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr            clean_up_srv_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr            export_scene_graph_srv_;
    // world.yaml as this node last wrote or read it: a different stamp is someone else's edit.
    std::optional<WorldStamp> world_stamp_;
    // Counts the times world_stamp_ was read from disk rather than left by a save of this node.
    std::uint64_t stamp_reads_ = 0;
    // writeSave's own last write, by stamp read: a save queued behind another expects the stamp
    // that one left, not the one it was prepared with. Saves run one at a time.
    mutable std::optional<std::pair<std::uint64_t, std::optional<WorldStamp>>> last_write_;

    rclcpp::TimerBase::SharedPtr integrate_timer_;
    rclcpp::TimerBase::SharedPtr publish_timer_;
    rclcpp::TimerBase::SharedPtr describe_timer_;
    rclcpp::TimerBase::SharedPtr autosave_timer_;
    rclcpp::TimerBase::SharedPtr timing_timer_;
    rclcpp::TimerBase::SharedPtr autostart_timer_;  // Fires once, when autostart is true.

    // The pictures kept; null without a world_dir or with views.enabled off. The saver's thread
    // writes and reads their files.
    std::unique_ptr<ViewStore>  views_;
    bool                        views_open_ = false;  // Whether they are those of this map.
    std::unique_ptr<ViewSearch> view_search_;         // While one is under way.
    std::vector<ViewFilter>     forgotten_;  // Asked for lately, for frames still on their way.
    KeyframeRule view_rule_{ .min_turn_rad = 0.26, .min_move_m = 0.5, .period_s = 300.0 };
    bool         views_enabled_      = true;
    double       views_max_mb_       = 2000.0;
    int          views_max_searched_ = 120;
    double       views_timeout_s_    = 20.0;
    std::string  views_segmenter_    = "/segmenter/segment";
    // The planner's and the saver's threads, from configure to cleanup, and what they hand back.
    std::unique_ptr<detail::Worker>   planner_worker_;
    std::unique_ptr<detail::Worker>   saver_worker_;       // World files and JPEG encoding.
    std::mutex                        completions_mutex_;  // Guards completions_.
    std::deque<std::function<void()>> completions_;
    std::uint64_t                     journals_applied_ = 0;  // The last journal replayed here.
    // The planner's thread only: journals made and not yet known to be replayed here.
    std::deque<std::pair<std::uint64_t, CoverageJournal>> unconfirmed_journals_;
    std::uint64_t                                         journals_made_ = 0;

    ObservationBatch batch_;      // One step's observations, the fusing thread's.
    SnapshotBuilder  snapshots_;  // The fusing thread's.
    // The latest snapshot: published by the fusing thread, read by the queries and plans.
    std::atomic<std::shared_ptr<const WorldSnapshot>> snapshot_;
    // find_objects, object_history and get_approach_pose: they read snapshots, beside fusion.
    rclcpp::CallbackGroup::SharedPtr query_group_;
    // Set by the transitions, read by every callback, the queries' thread's included.
    std::atomic<bool> active_{ false };
    // When a saved world was resumed, s; 0 when none was. What has changed since is new to whoever
    // knew that world.
    std::atomic<double> resumed_s_{ 0.0 };
    /// Paces repeated callback errors; steady, so a paused simulation clock cannot hold them back.
    rclcpp::Clock log_clock_{ RCL_STEADY_TIME };
};

}  // namespace canopy

#endif  // CANOPY__NODE__WORLD_MODEL_NODE_HPP_
