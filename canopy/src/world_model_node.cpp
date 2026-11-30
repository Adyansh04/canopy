/**
 * @file world_model_node.cpp
 * @brief ROS plumbing around the world model: inputs, services, publishing and persistence.
 */

#include "canopy/world_model_node.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <set>
#include <sstream>
#include <std_msgs/msg/color_rgba.hpp>
#include <stdexcept>
#include <tf2_eigen/tf2_eigen.hpp>

namespace canopy
{

namespace
{

/// The heading of a quaternion about z.
double yawOf(const geometry_msgs::msg::Quaternion& q)
{
    return std::atan2(2.0 * ((q.w * q.z) + (q.x * q.y)), 1.0 - (2.0 * ((q.y * q.y) + (q.z * q.z))));
}

rclcpp::QoS sensorQos()
{
    return rclcpp::QoS(rclcpp::KeepLast(2)).best_effort().durability_volatile();
}

/// Latched: a subscriber that starts late still gets the current rooms and objects.
rclcpp::QoS latchedQos() { return rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(); }

double seconds(const builtin_interfaces::msg::Time& stamp)
{
    return static_cast<double>(stamp.sec) + (1e-9 * stamp.nanosec);
}

/// Seconds between held camera frames: 0.1, or wider so that 64 frames span @p history_s.
double spacing(double history_s) { return std::max(0.1, history_s / 64.0); }

std::string lowered(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

bool containsWord(const std::string& haystack, const std::string& needle)
{
    return !needle.empty() && lowered(haystack).find(lowered(needle)) != std::string::npos;
}

/// Whether @p query names no thing in particular: it is empty, or holds only @p words, as "all
/// the objects" does, whatever its case and punctuation.
bool namesNothing(const std::string& query, const std::vector<std::string>& words)
{
    std::string spaced = lowered(query);
    std::ranges::replace_if(spaced, [](unsigned char c) { return std::isalnum(c) == 0; }, ' ');
    std::istringstream tokens(spaced);
    std::string        token;
    while (tokens >> token)
    {
        if (std::ranges::find(words, token) == words.end())
        {
            return false;
        }
    }
    return true;
}

std::string objectId(int id) { return "O" + std::to_string(id); }

/// @p area of an rgb8 or bgr8 image as BGR, or empty for any other encoding.
cv::Mat bgrArea(const sensor_msgs::msg::Image& image, cv::Rect area)
{
    area &= cv::Rect(0, 0, static_cast<int>(image.width), static_cast<int>(image.height));
    if ((image.encoding != "rgb8" && image.encoding != "bgr8") || area.empty() ||
        image.data.size() < static_cast<std::size_t>(image.step) * image.height)
    {
        return {};
    }
    // Copied row by row: the message is const, and the area is all that is kept.
    cv::Mat out(area.height, area.width, CV_8UC3);
    for (int row = 0; row < area.height; ++row)
    {
        std::memcpy(
            out.ptr<std::uint8_t>(row),
            image.data.data() + (static_cast<std::size_t>(area.y + row) * image.step) +
                (static_cast<std::size_t>(area.x) * 3U),
            static_cast<std::size_t>(area.width) * 3U);
    }
    if (image.encoding == "rgb8")
    {
        cv::cvtColor(out, out, cv::COLOR_RGB2BGR);
    }
    return out;
}

/// "room A" .. "room Z", then "room 27" and on: short names people can say.
std::string roomAlias(int number)
{
    if (number >= 1 && number <= 26)
    {
        return std::string("room ") + static_cast<char>('A' + number - 1);
    }
    return "room " + std::to_string(number);
}

geometry_msgs::msg::Pose poseOf(double x, double y, double z, double yaw)
{
    geometry_msgs::msg::Pose pose;
    pose.position.x    = x;
    pose.position.y    = y;
    pose.position.z    = z;
    pose.orientation.z = std::sin(0.5 * yaw);
    pose.orientation.w = std::cos(0.5 * yaw);
    return pose;
}

visualization_msgs::msg::Marker newMarker(
    const std::string& frame, const rclcpp::Time& stamp, const std::string& ns, int id, int type)
{
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id    = frame;
    marker.header.stamp       = stamp;
    marker.ns                 = ns;
    marker.id                 = id;
    marker.type               = type;
    marker.action             = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    return marker;
}

std_msgs::msg::ColorRGBA colourOf(const cv::Vec3f& rgb, float alpha)
{
    std_msgs::msg::ColorRGBA colour;
    colour.r = rgb[0];
    colour.g = rgb[1];
    colour.b = rgb[2];
    colour.a = alpha;
    return colour;
}

void paint(visualization_msgs::msg::Marker& marker, const cv::Vec3f& rgb, float alpha)
{
    marker.color = colourOf(rgb, alpha);
}

geometry_msgs::msg::Point point(double x, double y, double z)
{
    geometry_msgs::msg::Point out;
    out.x = x;
    out.y = y;
    out.z = z;
    return out;
}

/// The last this many viewpoints carry their number in RViz.
constexpr std::size_t kNumberedVisits = 5;
/// The trail takes a pose once the robot has moved this far, m.
constexpr double kTrailSpacing = 0.1;
/// Widest standoff an approach request may ask for, m.
constexpr double kMaxStandoff = 10.0;

}  // namespace

WorldModelNode::WorldModelNode(const rclcpp::NodeOptions& options)
  : rclcpp::Node("canopy", options)
  , frame_history_s_(declare_parameter<double>("frame_history_s", 12.0))
  // A mask of the oldest frame kept still needs that frame's pose: tf2 keeps 10 s by default.
  , tf_buffer_(get_clock(), tf2::durationFromSec(std::max(10.0, frame_history_s_ + 1.0)))
  , tf_listener_(tf_buffer_)
{
    map_frame_          = declare_parameter<std::string>("map_frame", "map");
    base_frame_         = declare_parameter<std::string>("base_frame", "base_footprint");
    world_dir_          = declare_parameter<std::string>("world_dir", "");
    require_stillness_  = declare_parameter<bool>("require_stillness", true);
    still_linear_       = declare_parameter<double>("still_linear", 0.05);
    still_angular_      = declare_parameter<double>("still_angular", 0.05);
    settle_s_           = declare_parameter<double>("settle_s", 1.0);
    tf_wait_s_          = declare_parameter<double>("tf_wait_s", 0.2);
    resegment_period_s_ = declare_parameter<double>("resegment_period_s", 5.0);
    autosave_period_s_  = declare_parameter<double>("autosave_period_s", 60.0);
    describe_           = declare_parameter<bool>("describe", false);
    describe_after_     = static_cast<int>(declare_parameter<int>("describe_after", 3));
    describe_retry_s_   = declare_parameter<double>("describe_retry_s", 60.0);
    describe_min_crop_ =
        static_cast<int>(declare_parameter<int>("describe_min_crop", describe_min_crop_));
    describe_room_views_ =
        static_cast<int>(declare_parameter<int>("describe_room_views", describe_room_views_));
    describe_rooms_below_ =
        declare_parameter<double>("describe_rooms_below", describe_rooms_below_);
    describe_room_coverage_ =
        declare_parameter<double>("describe_room_coverage", describe_room_coverage_);
    search_embedding_floor_ =
        declare_parameter<double>("search.embedding_floor", search_embedding_floor_);
    search_embedding_span_ =
        declare_parameter<double>("search.embedding_span", search_embedding_span_);
    search_found_score_      = declare_parameter<double>("search.found_score", search_found_score_);
    search_everything_words_ = declare_parameter<std::vector<std::string>>(
        "search.everything_words",
        std::vector<std::string>{});
    structure_enabled_   = declare_parameter<bool>("structure.enabled", true);
    structure_min_z_     = declare_parameter<double>("structure.min_z", 1.4);
    structure_max_z_     = declare_parameter<double>("structure.max_z", 2.2);
    structure_min_hits_  = static_cast<int>(declare_parameter<int>("structure.min_hits", 3));
    structure_dilate_    = declare_parameter<double>("structure.dilate", 0.30);
    structure_min_cells_ = static_cast<int>(declare_parameter<int>("structure.min_cells", 200));
    structure_min_clear_ = static_cast<int>(declare_parameter<int>("structure.min_clear", 5));

    CoverageParams coverage;
    coverage.min_range  = declare_parameter<double>("coverage.min_range", coverage.min_range);
    coverage.good_range = declare_parameter<double>("coverage.good_range", coverage.good_range);
    coverage.max_range  = declare_parameter<double>("coverage.max_range", coverage.max_range);
    coverage.well_seen  = declare_parameter<double>("coverage.well_seen", coverage.well_seen);
    coverage.face_redraw_reach =
        declare_parameter<double>("coverage.face_redraw_reach", coverage.face_redraw_reach);
    coverage.pixel_stride =
        static_cast<int>(declare_parameter<int>("coverage.pixel_stride", coverage.pixel_stride));
    coverage.floor_incidence_limit =
        declare_parameter<double>("coverage.floor_incidence_limit", coverage.floor_incidence_limit);
    coverage.face_incidence_limit =
        declare_parameter<double>("coverage.face_incidence_limit", coverage.face_incidence_limit);
    coverage.surface_incidence_limit = declare_parameter<double>(
        "coverage.surface_incidence_limit",
        coverage.surface_incidence_limit);
    coverage_ = CoverageMap(coverage);

    PlannerParams planner;
    planner.robot_radius = declare_parameter<double>("planner.robot_radius", planner.robot_radius);
    planner.clearance_margin =
        declare_parameter<double>("planner.clearance_margin", planner.clearance_margin);
    planner.frontier_clearance =
        declare_parameter<double>("planner.frontier_clearance", planner.frontier_clearance);
    planner.travel_margin =
        declare_parameter<double>("planner.travel_margin", planner.travel_margin);
    planner.candidate_spacing =
        declare_parameter<double>("planner.candidate_spacing", planner.candidate_spacing);
    planner.ray_count =
        static_cast<int>(declare_parameter<int>("planner.ray_count", planner.ray_count));
    planner.heading_count =
        static_cast<int>(declare_parameter<int>("planner.heading_count", planner.heading_count));
    planner.face_weight = declare_parameter<double>("planner.face_weight", planner.face_weight);
    planner.surface_weight =
        declare_parameter<double>("planner.surface_weight", planner.surface_weight);
    planner.frontier_gap_close =
        declare_parameter<double>("planner.frontier_gap_close", planner.frontier_gap_close);
    planner.blacklist_radius =
        declare_parameter<double>("planner.blacklist_radius", planner.blacklist_radius);
    planner.max_headings =
        static_cast<int>(declare_parameter<int>("planner.max_headings", planner.max_headings));
    planner.min_heading_gain =
        declare_parameter<double>("planner.min_heading_gain", planner.min_heading_gain);
    planner.min_viewpoint_gain =
        declare_parameter<double>("planner.min_viewpoint_gain", planner.min_viewpoint_gain);
    planner.min_viewpoint_rate =
        declare_parameter<double>("planner.min_viewpoint_rate", planner.min_viewpoint_rate);
    planner.room_floor_goal =
        declare_parameter<double>("planner.room_floor_goal", planner.room_floor_goal);
    planner.room_face_goal =
        declare_parameter<double>("planner.room_face_goal", planner.room_face_goal);
    planner.tour_size =
        static_cast<int>(declare_parameter<int>("planner.tour_size", planner.tour_size));
    planner.pocket_min_area =
        declare_parameter<double>("planner.pocket_min_area", planner.pocket_min_area);
    planner.pocket_look_range =
        declare_parameter<double>("planner.pocket_look_range", planner.pocket_look_range);
    planner.pocket_min_edge =
        declare_parameter<double>("planner.pocket_min_edge", planner.pocket_min_edge);
    planner.travel_speed = declare_parameter<double>("planner.travel_speed", planner.travel_speed);
    planner.turn_speed   = declare_parameter<double>("planner.turn_speed", planner.turn_speed);
    planner.dwell_time   = declare_parameter<double>("planner.dwell_time", planner.dwell_time);
    planner.goal_overhead =
        declare_parameter<double>("planner.goal_overhead", planner.goal_overhead);
    planner.room_switch_factor =
        declare_parameter<double>("planner.room_switch_factor", planner.room_switch_factor);
    planner.max_candidates =
        static_cast<int>(declare_parameter<int>("planner.max_candidates", planner.max_candidates));
    planner.min_frontier_size =
        declare_parameter<double>("planner.min_frontier_size", planner.min_frontier_size);
    planner.frontier_stand_back =
        declare_parameter<double>("planner.frontier_stand_back", planner.frontier_stand_back);
    planner.min_frontier_unknown =
        declare_parameter<double>("planner.min_frontier_unknown", planner.min_frontier_unknown);
    planner.frontier_seen_radius =
        declare_parameter<double>("planner.frontier_seen_radius", planner.frontier_seen_radius);
    max_wall_gap_ = declare_parameter<double>("floor_plan.max_wall_gap", max_wall_gap_);
    max_furniture_depth_ =
        declare_parameter<double>("floor_plan.max_furniture_depth", max_furniture_depth_);
    min_wall_run_   = declare_parameter<double>("floor_plan.min_wall_run", min_wall_run_);
    max_wall_crack_ = declare_parameter<double>("floor_plan.max_wall_crack", max_wall_crack_);
    planner.frontier_stall_visits = static_cast<int>(
        declare_parameter<int>("planner.frontier_stall_visits", planner.frontier_stall_visits));
    planner.min_frontier_growth =
        declare_parameter<double>("planner.min_frontier_growth", planner.min_frontier_growth);
    planner.way_on_unknown =
        declare_parameter<double>("planner.way_on_unknown", planner.way_on_unknown);
    planner.way_on_distance =
        declare_parameter<double>("planner.way_on_distance", planner.way_on_distance);
    planner.max_attempts =
        static_cast<int>(declare_parameter<int>("planner.max_attempts", planner.max_attempts));
    planner.max_room_failures = static_cast<int>(
        declare_parameter<int>("planner.max_room_failures", planner.max_room_failures));
    planner.max_stuck_answers = static_cast<int>(
        declare_parameter<int>("planner.max_stuck_answers", planner.max_stuck_answers));
    planner.max_failures_in_a_row = static_cast<int>(
        declare_parameter<int>("planner.max_failures_in_a_row", planner.max_failures_in_a_row));
    planner_ = ViewpointPlanner(planner);

    ObjectMapParams objects;
    objects.voxel     = declare_parameter<double>("objects.voxel", objects.voxel);
    objects.max_depth = declare_parameter<double>("objects.max_depth", objects.max_depth);
    // Six zeros (ROS parameters cannot hold an empty list) or any box without volume: no box.
    const auto self_box =
        declare_parameter<std::vector<double>>("objects.self_box_m", std::vector<double>(6, 0.0));
    if (self_box.size() != 6)
    {
        throw std::invalid_argument(
            "objects.self_box_m takes 6 values (min x y z, max x y z in the base frame), got " +
            std::to_string(self_box.size()));
    }
    const Eigen::Vector3d self_min(self_box[0], self_box[1], self_box[2]);
    const Eigen::Vector3d self_max(self_box[3], self_box[4], self_box[5]);
    if ((self_max.array() > self_min.array()).all())
    {
        objects.self_box = Eigen::AlignedBox3d(self_min, self_max);
    }
    objects.min_score = declare_parameter<double>("objects.min_score", objects.min_score);
    objects.min_match = declare_parameter<double>("objects.min_match", objects.min_match);
    objects.position_tolerance =
        declare_parameter<double>("objects.position_tolerance", objects.position_tolerance);
    objects.stale_after =
        static_cast<int>(declare_parameter<int>("objects.stale_after", objects.stale_after));
    objects.remove_after =
        static_cast<int>(declare_parameter<int>("objects.remove_after", objects.remove_after));
    objects.merge_gap = declare_parameter<double>("objects.merge_gap", objects.merge_gap);
    objects.support_merge_gap =
        declare_parameter<double>("objects.support_merge_gap", objects.support_merge_gap);
    objects.top_layer_share =
        declare_parameter<double>("objects.top_layer_share", objects.top_layer_share);
    objects.top_clutter_height =
        declare_parameter<double>("objects.top_clutter_height", objects.top_clutter_height);
    objects.max_merged_extent =
        declare_parameter<double>("objects.max_merged_extent", objects.max_merged_extent);
    objects.min_observations = static_cast<int>(
        declare_parameter<int>("objects.min_observations", objects.min_observations));
    objects.move_distance =
        declare_parameter<double>("objects.move_distance", objects.move_distance);
    objects.relink_s = declare_parameter<double>("objects.relink_s", objects.relink_s);
    objects.max_events =
        static_cast<int>(declare_parameter<int>("objects.max_events", objects.max_events));
    map_fit_params_.reach = declare_parameter<double>("objects.fit_reach", map_fit_params_.reach);
    map_fit_params_.max_growth =
        declare_parameter<double>("objects.fit_max_growth", map_fit_params_.max_growth);
    map_fit_params_.min_share =
        declare_parameter<double>("objects.fit_min_share", map_fit_params_.min_share);
    map_fit_params_.max_stretch =
        declare_parameter<double>("objects.fit_max_stretch", map_fit_params_.max_stretch);
    map_fit_params_.edge_bleed =
        declare_parameter<double>("objects.fit_edge_bleed", map_fit_params_.edge_bleed);
    map_fit_params_.wall_reach =
        declare_parameter<double>("objects.fit_wall_reach", map_fit_params_.wall_reach);
    map_fit_params_.adrift_free =
        declare_parameter<double>("objects.fit_adrift_free", map_fit_params_.adrift_free);
    map_fit_params_.min_adrift_share =
        declare_parameter<double>("objects.fit_min_adrift_share", map_fit_params_.min_adrift_share);
    min_furniture_depth_ = declare_parameter<double>("objects.fit_min_depth", min_furniture_depth_);
    objects.confirm_s    = declare_parameter<double>("objects.confirm_s", objects.confirm_s);
    objects.sighting_gap_s =
        declare_parameter<double>("objects.sighting_gap_s", objects.sighting_gap_s);
    objects.kin_similarity =
        declare_parameter<double>("objects.kin_similarity", objects.kin_similarity);
    second_look_reach_ = declare_parameter<double>("objects.second_look_reach", second_look_reach_);
    second_look_limits_.same_spot_m = declare_parameter<double>(
        "objects.second_look_same_spot_m",
        second_look_limits_.same_spot_m);
    second_look_limits_.same_heading_rad = declare_parameter<double>(
        "objects.second_look_same_heading_rad",
        second_look_limits_.same_heading_rad);
    objects.support_labels = declare_parameter<std::vector<std::string>>(
        "objects.support_labels",
        objects.support_labels);
    objects_ = ObjectMap(objects);

    cleanup_params_.floor_top =
        declare_parameter<double>("cleanup.floor_top", cleanup_params_.floor_top);
    cleanup_params_.flat_labels = declare_parameter<std::vector<std::string>>(
        "cleanup.flat_labels",
        cleanup_params_.flat_labels);
    cleanup_params_.floor_standing =
        declare_parameter<double>("cleanup.floor_standing", cleanup_params_.floor_standing);
    cleanup_params_.fragment_share =
        declare_parameter<double>("cleanup.fragment_share", cleanup_params_.fragment_share);
    cleanup_params_.fragment_ratio =
        declare_parameter<double>("cleanup.fragment_ratio", cleanup_params_.fragment_ratio);

    segmentation_params_.min_persistence =
        declare_parameter<double>("rooms.min_persistence", segmentation_params_.min_persistence);
    segmentation_params_.min_peak =
        declare_parameter<double>("rooms.min_peak", segmentation_params_.min_peak);
    segmentation_params_.max_doorway_width =
        declare_parameter<double>("rooms.max_doorway_width", segmentation_params_.max_doorway_width);
    segmentation_params_.max_pinch_ratio =
        declare_parameter<double>("rooms.max_pinch_ratio", segmentation_params_.max_pinch_ratio);
    segmentation_params_.min_room_area =
        declare_parameter<double>("rooms.min_room_area", segmentation_params_.min_room_area);
    segmentation_params_.split = declare_parameter<bool>("rooms.split", segmentation_params_.split);

    approach_params_.robot_radius = planner.robot_radius;
    approach_params_.standoff =
        declare_parameter<double>("approach.standoff", approach_params_.standoff);
    approach_params_.max_standoff =
        declare_parameter<double>("approach.max_standoff", approach_params_.max_standoff);
    approach_params_.margin = declare_parameter<double>("approach.margin", approach_params_.margin);
    approach_params_.off_middle_weight =
        declare_parameter<double>("approach.off_middle_weight", approach_params_.off_middle_weight);

    const std::string types = declare_parameter<std::string>("room_types_file", "");
    if (!types.empty())
    {
        try
        {
            room_types_ = RoomTypeTable::fromYaml(types);
        }
        catch (const std::exception& error)
        {
            RCLCPP_ERROR(
                get_logger(),
                "room types from '%s' failed: %s",
                types.c_str(),
                error.what());
        }
    }

    if (!world_dir_.empty())
    {
        std::string error;
        {
            const WorldLock lock(world_dir_, false);
            world_stamp_     = worldStamp(world_dir_);
            pending_restore_ = loadWorld(world_dir_, error);
        }
        if (!pending_restore_ && world_stamp_)
        {
            // There, but unreadable: moved aside, not saved over by the first autosave.
            std::string       aside;
            const std::string failure = setAsideWorld(world_dir_, aside);
            world_stamp_.reset();
            RCLCPP_WARN(
                get_logger(),
                "the world in %s cannot be read (%s); starting empty, %s",
                world_dir_.c_str(),
                error.c_str(),
                failure.empty() ? ("it moved to " + aside).c_str() : failure.c_str());
        }
        else if (pending_restore_)
        {
            RCLCPP_INFO(
                get_logger(),
                "loaded a world from %s; applied once its map arrives",
                world_dir_.c_str());
        }
        else
        {
            RCLCPP_INFO(
                get_logger(),
                "no world to resume in %s (%s); starting empty",
                world_dir_.c_str(),
                error.c_str());
        }
    }

    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        "map",
        latchedQos(),
        [this](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& map) { onMap(map); });
    // A site's boundary and keep-out zones as Nav2's keepout filter reads them: exploration and
    // the camera pass then plan only where the robot may go. Empty: off.
    const auto keepout_topic = declare_parameter<std::string>("planning.keepout_mask_topic", "");
    if (!keepout_topic.empty())
    {
        keepout_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
            keepout_topic,
            latchedQos(),
            [this](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& mask) {
                keepout_mask_ = mask;
                updatePlanCells();
            });
    }
    const double history_s = frame_history_s_;
    still_view_rad_        = declare_parameter<double>("still_view_rad", still_view_rad_);
    keyframe_rule_.min_turn_rad =
        declare_parameter<double>("keyframe.min_turn_rad", keyframe_rule_.min_turn_rad);
    keyframe_rule_.min_move_m =
        declare_parameter<double>("keyframe.min_move_m", keyframe_rule_.min_move_m);
    keyframe_rule_.period_s =
        declare_parameter<double>("keyframe.period_s", keyframe_rule_.period_s);
    keyframe_max_       = static_cast<std::size_t>(std::max<std::int64_t>(
        1,
        declare_parameter<int>("keyframe.max", static_cast<int>(keyframe_max_))));
    keyframe_max_age_s_ = declare_parameter<double>("keyframe.max_age_s", keyframe_max_age_s_);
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
                onDepth(camera, std::move(depth));
            });
        camera.color_sub = create_subscription<sensor_msgs::msg::Image>(
            prefix + "color/image_raw",
            sensorQos(),
            [this, &camera](sensor_msgs::msg::Image::ConstSharedPtr color) {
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
                onMasks(camera, masks);
            });
    }
    odometry_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "odom",
        rclcpp::QoS(rclcpp::KeepLast(10)),
        [this](const nav_msgs::msg::Odometry::ConstSharedPtr& odometry) { onOdometry(odometry); });
    if (structure_enabled_)
    {
        cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            "cloud",
            sensorQos(),
            [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& cloud) { onCloud(cloud); });
    }
    description_sub_ = create_subscription<canopy_msgs::msg::Description>(
        "descriptions",
        rclcpp::QoS(rclcpp::KeepLast(20)).reliable(),
        [this](const canopy_msgs::msg::Description::ConstSharedPtr& description) {
            onDescription(description);
        });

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
            onNextViewpoint(request, response);
        });
    report_viewpoint_srv_ = create_service<ReportViewpointSrv>(
        "~/report_viewpoint",
        [this](
            const ReportViewpointSrv::Request::SharedPtr&  request,
            const ReportViewpointSrv::Response::SharedPtr& response) {
            onReportViewpoint(request, response);
        });
    find_objects_srv_ = create_service<FindObjectsSrv>(
        "~/find_objects",
        [this](
            const FindObjectsSrv::Request::SharedPtr&  request,
            const FindObjectsSrv::Response::SharedPtr& response) {
            onFindObjects(request, response);
        });
    history_srv_ = create_service<canopy_msgs::srv::ObjectHistory>(
        "~/object_history",
        [this](
            const canopy_msgs::srv::ObjectHistory::Request::SharedPtr&  request,
            const canopy_msgs::srv::ObjectHistory::Response::SharedPtr& response) {
            onObjectHistory(request, response);
        });
    approach_srv_ = create_service<ApproachSrv>(
        "~/get_approach_pose",
        [this](
            const ApproachSrv::Request::SharedPtr&  request,
            const ApproachSrv::Response::SharedPtr& response) {
            onGetApproachPose(request, response);
        });
    save_srv_ = create_service<TriggerSrv>(
        "~/save",
        [this](
            const TriggerSrv::Request::SharedPtr&  request,
            const TriggerSrv::Response::SharedPtr& response) { onSave(request, response); });
    reload_srv_ = create_service<TriggerSrv>(
        "~/reload",
        [this](
            const TriggerSrv::Request::SharedPtr& /*request*/,
            const TriggerSrv::Response::SharedPtr& response) { onReload(response); });
    clean_up_srv_ = create_service<TriggerSrv>(
        "~/clean_up",
        [this](
            const TriggerSrv::Request::SharedPtr& /*request*/,
            const TriggerSrv::Response::SharedPtr& response) { onCleanUp(response); });

    integrate_timer_ =
        create_wall_timer(std::chrono::milliseconds(50), [this] { integratePending(); });
    publish_timer_  = create_wall_timer(std::chrono::seconds(1), [this] {
        const auto started = std::chrono::steady_clock::now();
        publishState();
        state_timing_.add(std::chrono::steady_clock::now() - started);
    });
    describe_timer_ = create_wall_timer(std::chrono::seconds(2), [this] { requestDescriptions(); });
    if (!world_dir_.empty() && autosave_period_s_ > 0.0)
    {
        autosave_timer_ =
            create_wall_timer(std::chrono::duration<double>(autosave_period_s_), [this] {
                if (dirty_)
                {
                    const std::string failure = saveNow();
                    if (!failure.empty())
                    {
                        RCLCPP_WARN(get_logger(), "autosave failed: %s", failure.c_str());
                    }
                }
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

// --- inputs ---------------------------------------------------------------------------------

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
    if (!(geometry == geometry_) && !room_labels_.empty())
    {
        room_labels_ = resampleLabels(room_labels_, geometry_, geometry);
    }
    if (!(geometry == geometry_) && structure_hits_.size() == geometry_.cellCount())
    {
        // The walls seen so far stay where they are when SLAM grows or shifts the map.
        structure_hits_ = remapLayer<std::uint16_t>(structure_hits_, geometry_, geometry, 0);
        band_clear_     = remapLayer<std::uint16_t>(band_clear_, geometry_, geometry, 0);
        structure_cells_ =
            static_cast<int>(std::ranges::count_if(structure_hits_, [this](std::uint16_t hits) {
                return hits >= structure_min_hits_;
            }));
        cleared_cells_ =
            static_cast<int>(std::ranges::count_if(band_clear_, [this](std::uint16_t clear) {
                return clear >= structure_min_clear_;
            }));
    }
    cells_    = std::move(cells);
    geometry_ = geometry;
    updatePlanCells();
    coverage_.setMap(cells_, geometry_);
    coverage_.setSurfaces(objects_.surfaces());
    map_changed_ = true;
    applyRestore();
    if ((now() - last_segmented_).seconds() >= resegment_period_s_ || rooms_.empty())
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

WorldModelNode::CameraFeed::CameraFeed(std::string feed_name, bool credits_coverage, double history_s)
  : name(std::move(feed_name))
  , coverage(credits_coverage)
  // The 64 held span history_s: a frame per 0.1 s, or sparser for a longer history, which a slow
  // detector's late masks need. Masks are used only from a still robot, so the frame kept beside
  // a dropped one is the same view: a match within the spacing, not just the frame's own stamp.
  , depth_history(history_s, spacing(history_s), 64, spacing(history_s))
  , color_history(history_s, spacing(history_s), 64, spacing(history_s))
{}

void WorldModelNode::onColor(CameraFeed& camera, sensor_msgs::msg::Image::ConstSharedPtr color)
{
    // Judged once its transforms are in (takeKeyframes), and only for a detector that reads them.
    if (camera.still_pub->get_subscription_count() > 0)
    {
        camera.pending_color.push_back(color);
        while (camera.pending_color.size() > 32)
        {
            camera.pending_color.pop_front();
        }
    }
    camera.color_history.push(std::move(color));
}

void WorldModelNode::onDepth(CameraFeed& camera, sensor_msgs::msg::Image::ConstSharedPtr depth)
{
    if (!camera.depth_history.push(depth))
    {
        return;  // Coverage needs no more frames than masks do.
    }
    camera.pending_depth.push_back(std::move(depth));
    while (camera.pending_depth.size() > 16)
    {
        camera.pending_depth.pop_front();
        ++depth_tally_.dropped;
    }
}

void WorldModelNode::onCameraInfo(
    CameraFeed& camera, const sensor_msgs::msg::CameraInfo::ConstSharedPtr& info)
{
    if (info->k[0] <= 0.0 || info->k[4] <= 0.0)
    {
        return;
    }
    const Intrinsics intrinsics{ info->k[0],
                                 info->k[4],
                                 info->k[2],
                                 info->k[5],
                                 static_cast<int>(info->width),
                                 static_cast<int>(info->height) };
    if (!camera.intrinsics || !(*camera.intrinsics == intrinsics))
    {
        camera.intrinsics = intrinsics;
        camera.model.reset();
    }
}

void WorldModelNode::onOdometry(const nav_msgs::msg::Odometry::ConstSharedPtr& odometry)
{
    const double stamp = seconds(odometry->header.stamp);
    // Kept in stamp order for the window search in stillOver: a late sample is dropped.
    if (!motion_.empty() && stamp < motion_.back().stamp_s)
    {
        return;
    }
    const auto& where = odometry->pose.pose;
    const auto& twist = odometry->twist.twist;
    motion_.push_back({ .stamp_s = stamp,
                        .x       = where.position.x,
                        .y       = where.position.y,
                        .yaw     = yawOf(where.orientation),
                        .vx      = twist.linear.x,
                        .vy      = twist.linear.y,
                        .wz      = twist.angular.z });
    while (motion_.front().stamp_s < stamp - 30.0)
    {
        motion_.pop_front();
    }
}

void WorldModelNode::onCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& cloud)
{
    // Held until its transform exists, like depth. One at a time: walls do not move, so the
    // sweeps that arrive meanwhile are dropped at no cost.
    if (pending_cloud_ == nullptr)
    {
        pending_cloud_ = cloud;
    }
}

void WorldModelNode::integrateCloud(const sensor_msgs::msg::PointCloud2& cloud)
{
    const auto pose = mapFrom(cloud.header.frame_id, cloud.header.stamp);
    if (!pose)
    {
        return;
    }
    if (structure_hits_.size() != geometry_.cellCount())
    {
        structure_hits_.assign(geometry_.cellCount(), 0);
        band_clear_.assign(geometry_.cellCount(), 0);
        structure_cells_ = 0;
        cleared_cells_   = 0;
    }
    const Eigen::Isometry3f                      map_from_sensor = pose->cast<float>();
    const Eigen::Vector3f                        origin          = map_from_sensor.translation();
    sensor_msgs::PointCloud2ConstIterator<float> x(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> y(cloud, "y");
    sensor_msgs::PointCloud2ConstIterator<float> z(cloud, "z");
    const auto                                   low  = static_cast<float>(structure_min_z_);
    const auto                                   high = static_cast<float>(structure_max_z_);
    const auto step  = static_cast<float>(0.5 * geometry_.resolution);
    const auto limit = static_cast<std::uint16_t>(std::numeric_limits<std::uint16_t>::max());
    for (; x != x.end(); ++x, ++y, ++z)
    {
        if (!std::isfinite(*x) || !std::isfinite(*y) || !std::isfinite(*z))
        {
            continue;
        }
        const Eigen::Vector3f point = map_from_sensor * Eigen::Vector3f(*x, *y, *z);
        const bool            wall  = point.z() >= low && point.z() <= high;
        if (wall)
        {
            const CellIndex cell = geometry_.toCell(point.x(), point.y());
            if (geometry_.contains(cell))
            {
                auto& hits = structure_hits_[static_cast<std::size_t>(geometry_.index(cell))];
                if (hits < limit)
                {
                    ++hits;
                    structure_cells_ += static_cast<int>(hits == structure_min_hits_);
                }
            }
        }

        // Where the ray runs through the band, nothing stood there: that is what tells a table
        // the ray passed over from a wall it has not reached yet.
        const Eigen::Vector3f ray   = point - origin;
        float                 enter = 0.0F;
        float                 leave = 1.0F;
        if (std::abs(ray.z()) > 1e-4F)
        {
            const float a = (low - origin.z()) / ray.z();
            const float b = (high - origin.z()) / ray.z();
            enter         = std::max(0.0F, std::min(a, b));
            leave         = std::min(1.0F, std::max(a, b));
        }
        else if (origin.z() < low || origin.z() > high)
        {
            continue;
        }
        const float across = ray.head<2>().norm();
        if (leave <= enter || across < 1e-3F)
        {
            continue;
        }
        // Stop short of the return itself, which may be the wall.
        const float stop =
            (leave * across) - (wall ? static_cast<float>(geometry_.resolution) : 0.0F);
        const float start = enter * across;
        const int   steps = static_cast<int>((stop - start) / step);
        int         last  = -1;
        for (int n = 0; n < steps; ++n)
        {
            const float     share = (start + (static_cast<float>(n) * step)) / across;
            const CellIndex cell =
                geometry_.toCell(origin.x() + (share * ray.x()), origin.y() + (share * ray.y()));
            if (!geometry_.contains(cell))
            {
                break;
            }
            const int index = geometry_.index(cell);
            if (index == last)
            {
                continue;
            }
            last        = index;
            auto& clear = band_clear_[static_cast<std::size_t>(index)];
            if (clear < limit)
            {
                ++clear;
                cleared_cells_ += static_cast<int>(clear == structure_min_clear_);
            }
        }
    }
    if (structure_cells_ >= structure_min_cells_)
    {
        RCLCPP_INFO_ONCE(get_logger(), "walls seen by the LiDAR: rooms are segmented on them now");
    }
}

bool WorldModelNode::structureReady() const
{
    return structure_enabled_ && structure_cells_ >= structure_min_cells_ &&
           structure_hits_.size() == geometry_.cellCount();
}

cv::Mat WorldModelNode::wallMask(int reach) const
{
    cv::Mat walls(geometry_.height, geometry_.width, CV_8UC1, cv::Scalar(0));
    for (std::size_t index = 0; index < structure_hits_.size(); ++index)
    {
        if (structure_hits_[index] >= structure_min_hits_)
        {
            walls.ptr<std::uint8_t>(0)[index] = 255;
        }
    }
    cv::dilate(
        walls,
        walls,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size((2 * reach) + 1, (2 * reach) + 1)));
    return walls;
}

cv::Mat WorldModelNode::clearedMask() const
{
    cv::Mat cleared(geometry_.height, geometry_.width, CV_8UC1, cv::Scalar(0));
    for (std::size_t index = 0; index < band_clear_.size(); ++index)
    {
        if (band_clear_[index] >= structure_min_clear_)
        {
            cleared.ptr<std::uint8_t>(0)[index] = 255;
        }
    }
    return cleared;
}

cv::Mat WorldModelNode::structureCells() const
{
    if (!structureReady())
    {
        return cells_;
    }
    // A wall's returns scatter a cell or two either side of the line the scan map drew. Only
    // cells the LiDAR has looked across at wall height are cleared: an unseen wall stays a wall.
    const cv::Mat walls = wallMask(std::max(1, geometry_.cellsFor(structure_dilate_)));
    cv::Mat       rooms = cells_.clone();
    rooms.setTo(kFree, (cells_ == kOccupied) & (walls == 0) & (clearedMask() != 0));
    // Furniture the band never looked across, and the unseen inside of all of it, still stands
    // there: gone too, unless it touches a wall.
    return clearFreestanding(rooms, wallMask(1));
}

cv::Mat WorldModelNode::furnitureCells(const cv::Mat& plan) const
{
    if (plan.empty())
    {
        return {};
    }
    // Solid cells less wall-height hits: a counter stays solid back to its wall, a wardrobe keeps
    // its inside; walls no hit marked are too thin to survive the opening.
    const int radius    = std::max(1, geometry_.cellsFor(0.5 * min_furniture_depth_));
    cv::Mat   furniture = (plan == kOccupied) & (wallMask(1) == 0);
    cv::morphologyEx(
        furniture,
        furniture,
        cv::MORPH_OPEN,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size((2 * radius) + 1, (2 * radius) + 1)));
    return furniture;
}

cv::Mat WorldModelNode::floorPlan() const
{
    const cv::Mat furniture = floorObjects();
    return structureReady() ? completeMap(
                                  cells_,
                                  wallMask(0),
                                  frame_yaw_,
                                  { geometry_.cellsFor(max_wall_gap_),
                                    geometry_.cellsFor(max_furniture_depth_),
                                    geometry_.cellsFor(min_wall_run_),
                                    geometry_.cellsFor(max_wall_crack_) },
                                  furniture) :
                              settleEnclosedUnknown(cells_, furniture);
}

cv::Mat WorldModelNode::floorObjects() const
{
    cv::Mat mask(cells_.size(), CV_8UC1, cv::Scalar(0));
    for (const MappedObject& object : objects_.objects())
    {
        if (!shown(object) || object.support != 0)
        {
            continue;
        }
        fillFootprint(mask, geometry_, object.box(), map_fit_params_.reach);
    }
    return mask;
}

Footprint WorldModelNode::footprintOf(const MappedObject& object) const
{
    const auto fitted = fitted_.find(object.id);
    return fitted != fitted_.end() ? fitted->second : object.box();
}

void WorldModelNode::endSecondLook()
{
    second_look_spot_.reset();
    for (CameraFeed& camera : cameras_)
    {
        camera.force_keyframe = false;
    }
}

bool WorldModelNode::atSecondLook(double stamp) const
{
    const auto base = mapFrom(base_frame_, rclcpp::Time(static_cast<std::int64_t>(stamp * 1e9)));
    return second_look_spot_ && base &&
           (base->translation().head<2>() - *second_look_spot_).norm() <=
               second_look_limits_.same_spot_m;
}

bool WorldModelNode::wasStill(double stamp) const
{
    return !require_stillness_ ||
           stillOver(motion_, stamp, settle_s_, still_linear_, still_angular_);
}

bool WorldModelNode::viewStill(const std::string& frame, double stamp) const
{
    if (!require_stillness_)
    {
        return true;
    }
    // The window's start, middle and end: a tilt still settling moves one of them.
    const auto stamps = settleStamps(stamp, settle_s_);
    if (!stamps)
    {
        return false;
    }
    std::array<Eigen::Isometry3d, 3> poses;
    for (std::size_t i = 0; i < poses.size(); ++i)
    {
        const auto pose =
            mapFrom(frame, rclcpp::Time(static_cast<std::int64_t>((*stamps)[i] * 1e9)));
        if (!pose)
        {
            return false;
        }
        poses.at(i) = *pose;
    }
    return viewHeld(poses, still_view_rad_, still_linear_ * settle_s_);
}

std::optional<Eigen::Isometry3d>
WorldModelNode::mapFrom(const std::string& frame, const builtin_interfaces::msg::Time& stamp) const
{
    try
    {
        return tf2::transformToEigen(
            tf_buffer_.lookupTransform(map_frame_, frame, rclcpp::Time(stamp)));
    }
    catch (const std::exception&)
    {
        // tf2's lookup errors, and rclcpp::Time's for a stamp before time zero.
        return std::nullopt;
    }
}

std::optional<Pose2D> WorldModelNode::robotPose() const
{
    try
    {
        const auto transform =
            tf_buffer_.lookupTransform(map_frame_, base_frame_, tf2::TimePointZero);
        return Pose2D{ transform.transform.translation.x,
                       transform.transform.translation.y,
                       yawOf(transform.transform.rotation) };
    }
    catch (const tf2::TransformException&)
    {
        return std::nullopt;
    }
}

std::optional<DepthImage> WorldModelNode::depthView(const sensor_msgs::msg::Image& image)
{
    const std::size_t pixels = static_cast<std::size_t>(image.width) * image.height;
    if (image.encoding == "32FC1")
    {
        if (image.step % sizeof(float) != 0 ||
            image.data.size() < static_cast<std::size_t>(image.step) * image.height)
        {
            return std::nullopt;
        }
        return DepthImage{ reinterpret_cast<const float*>(image.data.data()),
                           static_cast<int>(image.width),
                           static_cast<int>(image.height),
                           image.step / sizeof(float) };
    }
    if (image.encoding == "16UC1")
    {
        // The real D435i: millimetres, 0 for no return.
        if (image.step < 2U * image.width ||
            image.data.size() < static_cast<std::size_t>(image.step) * image.height)
        {
            return std::nullopt;
        }
        depth_scratch_.resize(pixels);
        for (std::uint32_t v = 0; v < image.height; ++v)
        {
            for (std::uint32_t u = 0; u < image.width; ++u)
            {
                std::uint16_t millimetres = 0;
                std::memcpy(
                    &millimetres,
                    image.data.data() + (static_cast<std::size_t>(v) * image.step) +
                        (static_cast<std::size_t>(u) * 2U),
                    sizeof(millimetres));
                depth_scratch_[(static_cast<std::size_t>(v) * image.width) + u] =
                    millimetres == 0 ? std::nanf("") : 1e-3F * static_cast<float>(millimetres);
            }
        }
        return DepthImage{ depth_scratch_.data(),
                           static_cast<int>(image.width),
                           static_cast<int>(image.height),
                           image.width };
    }
    RCLCPP_WARN_ONCE(get_logger(), "depth encoding '%s' is not handled", image.encoding.c_str());
    return std::nullopt;
}

void WorldModelNode::updateCameraModel(
    CameraFeed& camera, const std::string& frame, const builtin_interfaces::msg::Time& stamp)
{
    if (camera.model || !camera.intrinsics)
    {
        return;
    }
    try
    {
        const Eigen::Isometry3d base_from_camera = tf2::transformToEigen(
            tf_buffer_.lookupTransform(base_frame_, frame, rclcpp::Time(stamp)));
        const Eigen::Vector3d axis = base_from_camera.linear().col(2);
        const Intrinsics&     k    = *camera.intrinsics;
        CameraModel           model;
        model.height         = base_from_camera.translation().z();
        model.pitch          = std::asin(std::clamp(-axis.z(), -1.0, 1.0));
        model.yaw            = std::atan2(axis.y(), axis.x());
        model.horizontal_fov = 2.0 * std::atan(0.5 * k.width / k.fx);
        model.vertical_fov   = 2.0 * std::atan(0.5 * k.height / k.fy);
        camera.model         = model;
        camera.frame         = frame;
        // The planner predicts with the cameras whose depth credits coverage, once each is known.
        std::vector<CameraModel> models;
        for (const CameraFeed& known : cameras_)
        {
            if (known.coverage && known.model)
            {
                models.push_back(*known.model);
            }
        }
        planner_.setCameras(std::move(models));
        RCLCPP_INFO(
            get_logger(),
            "camera '%s': %.2f m up, pitched %.1f deg down, %.0f deg off the base's heading, "
            "%.1f x %.1f deg",
            camera.name.c_str(),
            model.height,
            model.pitch * 180.0 / M_PI,
            model.yaw * 180.0 / M_PI,
            model.horizontal_fov * 180.0 / M_PI,
            model.vertical_fov * 180.0 / M_PI);
    }
    catch (const tf2::TransformException& error)
    {
        // Tried again with the next frame.
        RCLCPP_DEBUG(get_logger(), "camera mount not on TF yet: %s", error.what());
    }
}

void WorldModelNode::integratePending()
{
    if (cells_.empty())
    {
        return;
    }
    const double horizon = now().seconds() - tf_wait_s_;
    if (pending_cloud_ != nullptr && seconds(pending_cloud_->header.stamp) <= horizon)
    {
        const auto started = std::chrono::steady_clock::now();
        integrateCloud(*pending_cloud_);
        pending_cloud_.reset();
        cloud_timing_.add(std::chrono::steady_clock::now() - started);
    }
    for (CameraFeed& camera : cameras_)
    {
        if (!camera.intrinsics)
        {
            continue;
        }
        while (!camera.pending_depth.empty() &&
               seconds(camera.pending_depth.front()->header.stamp) <= horizon)
        {
            const auto depth = camera.pending_depth.front();
            camera.pending_depth.pop_front();
            const double stamp = seconds(depth->header.stamp);
            updateCameraModel(camera, depth->header.frame_id, depth->header.stamp);
            if (!camera.coverage)
            {
                continue;
            }
            if (!wasStill(stamp))
            {
                ++depth_tally_.moving;
                continue;
            }
            const auto started = std::chrono::steady_clock::now();
            const auto pose    = mapFrom(depth->header.frame_id, depth->header.stamp);
            const auto view    = depthView(*depth);
            if (!pose || !view)
            {
                ++depth_tally_.no_pose;
                continue;
            }
            if (coverage_.integrate(*view, *camera.intrinsics, *pose) > 0)
            {
                dirty_ = true;
            }
            ++depth_tally_.used;
            depth_timing_.add(std::chrono::steady_clock::now() - started);
        }
        takeKeyframes(camera, horizon);
        while (!camera.pending_masks.empty() &&
               seconds(camera.pending_masks.front()->header.stamp) <= horizon)
        {
            const auto masks = camera.pending_masks.front();
            camera.pending_masks.pop_front();
            const auto started = std::chrono::steady_clock::now();
            integrateMasks(camera, *masks);
            mask_timing_.add(std::chrono::steady_clock::now() - started);
        }
    }
}

void WorldModelNode::takeKeyframes(CameraFeed& camera, double horizon)
{
    // A detector that died would pin its keyframes, depth and all, for good.
    mask_tally_.dropped +=
        static_cast<int>(eraseOlder(camera.keyframes, horizon, keyframe_max_age_s_));
    while (!camera.pending_color.empty() &&
           seconds(camera.pending_color.front()->header.stamp) <= horizon)
    {
        const auto color = camera.pending_color.front();
        camera.pending_color.pop_front();
        const double stamp = seconds(color->header.stamp);
        if (!wasStill(stamp))
        {
            continue;
        }
        if (!viewStill(color->header.frame_id, stamp))
        {
            ++views_moving_;
            continue;
        }
        const auto view   = mapFrom(color->header.frame_id, color->header.stamp);
        const bool forced = camera.force_keyframe && atSecondLook(stamp);
        if (!view || !isKeyframe(camera.recent_views, *view, stamp, keyframe_rule_, forced))
        {
            continue;
        }
        const auto depth = camera.depth_history.at(stamp);
        const auto pose =
            depth ? mapFrom(depth->header.frame_id, depth->header.stamp) : std::nullopt;
        if (!pose)
        {
            continue;  // The next frame of this view is tried instead.
        }
        camera.keyframes.push_back({ .stamp_s         = stamp,
                                     .color           = color,
                                     .depth           = depth,
                                     .map_from_camera = *pose,
                                     .map_from_base = mapFrom(base_frame_, color->header.stamp) });
        while (camera.keyframes.size() > keyframe_max_)
        {
            camera.keyframes.pop_front();
            ++mask_tally_.dropped;
        }
        camera.force_keyframe = camera.force_keyframe && !forced;
        camera.recent_views.push_back({ .pose = *view, .stamp_s = stamp });
        if (camera.recent_views.size() > 16)
        {
            camera.recent_views.erase(camera.recent_views.begin());
        }
        ++keyframes_taken_;
        camera.still_pub->publish(*color);
    }
}

void WorldModelNode::onMasks(
    CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray::ConstSharedPtr& masks)
{
    // Held like depth: a fast detector answers before its frame's transform, or the frame itself,
    // has arrived here. Empty ones too: finding nothing is how an object that has gone is noticed.
    camera.pending_masks.push_back(masks);
    while (camera.pending_masks.size() > keyframe_max_)
    {
        camera.pending_masks.pop_front();
        ++mask_tally_.dropped;
    }
}

void WorldModelNode::integrateMasks(
    CameraFeed& camera, const canopy_msgs::msg::InstanceMaskArray& masks)
{
    if (!camera.intrinsics)
    {
        return;
    }
    const double                            stamp = seconds(masks.header.stamp);
    sensor_msgs::msg::Image::ConstSharedPtr depth;
    sensor_msgs::msg::Image::ConstSharedPtr color;
    std::optional<Eigen::Isometry3d>        pose;
    std::optional<Eigen::Isometry3d>        base;
    // A keyframe's masks use the depth and poses kept with it, however late they come back.
    const auto keyframe = std::ranges::find_if(camera.keyframes, [stamp](const Keyframe& kept) {
        return std::abs(kept.stamp_s - stamp) < 1e-4;
    });
    if (keyframe != camera.keyframes.end())
    {
        depth = keyframe->depth;
        color = keyframe->color;
        pose  = keyframe->map_from_camera;
        base  = keyframe->map_from_base;
        camera.keyframes.erase(keyframe);
    }
    else
    {
        if (!wasStill(stamp))
        {
            ++mask_tally_.moving;
            return;  // Masks cut from a frame taken mid-turn would land the objects out of place.
        }
        depth = camera.depth_history.at(stamp);
        if (depth == nullptr)
        {
            ++mask_tally_.no_depth;
            return;
        }
        pose  = mapFrom(depth->header.frame_id, depth->header.stamp);
        base  = mapFrom(base_frame_, masks.header.stamp);
        color = camera.color_history.at(stamp);
    }
    const auto view = depthView(*depth);
    if (!pose || !view || masks.image_width != depth->width || masks.image_height != depth->height)
    {
        ++mask_tally_.no_pose;
        return;
    }
    ++mask_tally_.used;

    std::vector<MaskInput> inputs;
    inputs.reserve(masks.instances.size());
    for (const auto& instance : masks.instances)
    {
        if (instance.data.size() !=
            static_cast<std::size_t>(instance.roi.width) * instance.roi.height)
        {
            continue;
        }
        MaskInput input;
        input.label     = instance.label;
        input.score     = instance.score;
        input.x         = static_cast<int>(instance.roi.x_offset);
        input.y         = static_cast<int>(instance.roi.y_offset);
        input.width     = static_cast<int>(instance.roi.width);
        input.height    = static_cast<int>(instance.roi.height);
        input.mask      = instance.data.data();
        input.embedding = instance.embedding;
        inputs.push_back(std::move(input));
    }
    const FrameInput               frame{ .stamp           = stamp,
                                          .depth           = *view,
                                          .intrinsics      = *camera.intrinsics,
                                          .map_from_camera = *pose,
                                          .base_from_map = base ? std::optional(base->inverse()) : std::nullopt };
    const std::vector<MaskOutcome> outcomes = objects_.integrate(inputs, frame);
    dirty_                                  = true;
    for (const std::string& label : objects_.takeDropped())
    {
        RCLCPP_INFO(get_logger(), "dropped a '%s' nothing confirmed", label.c_str());
    }

    for (std::size_t slot = 0; slot < outcomes.size(); ++slot)
    {
        if (outcomes[slot].best_view && color != nullptr)
        {
            if (const MappedObject* object = objects_.find(outcomes[slot].object))
            {
                storeCrop(*object, *color, inputs[slot]);
            }
        }
    }
    coverage_.setSurfaces(objects_.surfaces());
}

void WorldModelNode::storeCrop(
    const MappedObject& object, const sensor_msgs::msg::Image& color, const MaskInput& mask)
{
    // A sliver seen at the image edge is not worth describing: shown little, a small VLM
    // invents something.
    if (std::min(mask.width, mask.height) < describe_min_crop_)
    {
        return;
    }
    const int pad = std::max(8, std::max(mask.width, mask.height) / 8);
    const cv::Rect area(mask.x - pad, mask.y - pad, mask.width + (2 * pad), mask.height + (2 * pad));
    cv::Mat crop = bgrArea(color, area);
    if (crop.empty())
    {
        return;
    }
    // The mask's own pixels on grey, the margin keeping the outline whole: the robot's arms hang
    // into the head camera's view, and a describer shown them names them instead.
    const cv::Rect kept =
        area & cv::Rect(0, 0, static_cast<int>(color.width), static_cast<int>(color.height));
    for (int row = 0; row < crop.rows; ++row)
    {
        auto*     pixel = crop.ptr<cv::Vec3b>(row);
        const int v     = kept.y + row - mask.y;
        for (int col = 0; col < crop.cols; ++col)
        {
            const int u = kept.x + col - mask.x;
            if (u < 0 || v < 0 || u >= mask.width || v >= mask.height ||
                mask.mask[(static_cast<std::size_t>(v) * mask.width) + u] == 0)
            {
                pixel[col] = cv::Vec3b(128, 128, 128);
            }
        }
    }
    std::vector<std::uint8_t> jpeg;
    cv::imencode(".jpg", crop, jpeg, { cv::IMWRITE_JPEG_QUALITY, 85 });
    crops_[object.id] = std::move(jpeg);
    if (!object.operator_named)
    {
        described_.erase(object.id);  // A better view is worth another description.
    }
}

void WorldModelNode::storeRoomView()
{
    const auto       robot = robotPose();
    const RoomState* room  = robot ? roomByLabel(roomLabelAt(robot->x, robot->y)) : nullptr;
    // The first camera listed that has colour: a room is typed from one view per stop.
    sensor_msgs::msg::Image::ConstSharedPtr color;
    for (const CameraFeed& camera : cameras_)
    {
        color = camera.color_history.atOrBefore(now().seconds());
        if (color != nullptr)
        {
            break;
        }
    }
    if (room == nullptr || color == nullptr)
    {
        return;
    }
    cv::Mat view = bgrArea(
        *color,
        cv::Rect(0, 0, static_cast<int>(color->width), static_cast<int>(color->height)));
    if (view.empty())
    {
        return;
    }
    // Half size: the server shrinks every image to 512 px anyway.
    cv::resize(view, view, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
    std::vector<std::uint8_t> jpeg;
    cv::imencode(".jpg", view, jpeg, { cv::IMWRITE_JPEG_QUALITY, 85 });
    auto& views = room_views_[room->id];
    views.push_back(std::move(jpeg));
    while (static_cast<int>(views.size()) > describe_room_views_)
    {
        views.pop_front();
    }
}

void WorldModelNode::onDescription(const canopy_msgs::msg::Description::ConstSharedPtr& description)
{
    const std::string& subject = description->subject_id;
    if (description->task == canopy_msgs::msg::DescribeRequest::TASK_ROOM)
    {
        for (RoomState& room : rooms_)
        {
            // "other" is the describer finding none of the types fit: no answer to keep.
            if (room.id == subject && !description->room_type.empty() &&
                description->room_type != "other" && room.type_source != "operator")
            {
                room.type            = description->room_type;
                room.type_confidence = description->confidence;
                room.type_source     = "describer";
                dirty_               = true;
            }
        }
        return;
    }
    if (subject.size() < 2 || subject[0] != 'O')
    {
        return;
    }
    int number = 0;
    if (std::from_chars(subject.data() + 1, subject.data() + subject.size(), number).ec !=
        std::errc{})
    {
        return;
    }
    MappedObject* object = objects_.find(number);
    if (object == nullptr || object->operator_named)
    {
        return;
    }
    object->name    = description->name;
    object->caption = description->caption;
    described_.insert(object->id);
    dirty_ = true;
    if (!description->label_ok)
    {
        RCLCPP_INFO(
            get_logger(),
            "%s: the describer sees '%s', not '%s'",
            subject.c_str(),
            description->name.c_str(),
            object->label().c_str());
    }
}

// --- rooms ----------------------------------------------------------------------------------

void WorldModelNode::resegment()
{
    if (cells_.empty())
    {
        return;
    }
    last_segmented_            = now();
    structure_cells_segmented_ = structure_cells_ + cleared_cells_;
    map_changed_               = false;
    const double walls         = dominantAxis(cells_);
    if (std::abs(std::remainder(walls - frame_yaw_, std::numbers::pi / 2.0)) > 0.01)
    {
        frame_yaw_ = walls;
        objects_.setFrame(frame_yaw_);
    }
    const cv::Mat walls_only = structureCells();
    walls_pub_->publish(gridMessage(walls_only));
    floor_plan_pub_->publish(gridMessage(floorPlan()));
    Segmentation segmentation = segmentRooms(walls_only, geometry_, segmentation_params_);

    const int              previous_count = static_cast<int>(rooms_.size());
    const std::vector<int> match          = matchRegions(
        room_labels_,
        previous_count,
        segmentation.labels,
        static_cast<int>(segmentation.regions.size()),
        0.2);

    std::vector<RoomState> rooms;
    rooms.reserve(segmentation.regions.size());
    for (std::size_t slot = 0; slot < segmentation.regions.size(); ++slot)
    {
        RoomState room;
        const int before = match[slot];
        if (before > 0 && before <= previous_count)
        {
            room = rooms_[static_cast<std::size_t>(before - 1)];
        }
        else
        {
            room.id   = "R" + std::to_string(next_room_);
            room.name = roomAlias(next_room_);
            ++next_room_;
        }
        room.region = segmentation.regions[slot];
        rooms.push_back(std::move(room));
    }
    rooms_       = std::move(rooms);
    room_labels_ = std::move(segmentation.labels);
    dirty_       = true;
    RCLCPP_INFO(get_logger(), "segmented %zu rooms", rooms_.size());
}

bool WorldModelNode::applyRestore()
{
    if (!pending_restore_)
    {
        return false;
    }
    WorldSnapshot snapshot = std::move(*pending_restore_);
    pending_restore_.reset();
    // Voxel keys only mean something at the edge they were made with.
    const bool other_voxel =
        snapshot.voxel > 0.0 && std::abs(snapshot.voxel - objects_.params().voxel) > 1e-9;
    if (other_voxel || !worldFits(snapshot, cells_, geometry_))
    {
        // Kept, not saved over: the next autosave writes this run's world in its place.
        std::string       aside;
        const std::string failure = setAsideWorld(world_dir_, aside);
        RCLCPP_WARN(
            get_logger(),
            "the saved world was built %s; starting empty, %s",
            other_voxel ? "with another voxel size" : "on a different map",
            failure.empty() ? ("the old one moved to " + aside).c_str() : failure.c_str());
        return false;
    }
    // Everything kept per object id belongs to the world being replaced; the crops come back from
    // disk below, and the map fit on the next publish.
    fitted_.clear();
    crops_.clear();
    described_.clear();
    requested_at_.clear();
    looked_again_.clear();
    objects_.restore(std::move(snapshot.objects), snapshot.next_object);
    objects_.restoreEvents(std::move(snapshot.events));
    coverage_.restoreLayers(snapshot.quality, snapshot.surface_quality, snapshot.flags);
    coverage_.setSurfaces(objects_.surfaces());
    if (snapshot.structure_hits.size() == geometry_.cellCount())
    {
        structure_hits_ = std::move(snapshot.structure_hits);
        band_clear_     = std::move(snapshot.band_clear);
        structure_cells_ =
            static_cast<int>(std::ranges::count_if(structure_hits_, [this](std::uint16_t hits) {
                return hits >= structure_min_hits_;
            }));
        cleared_cells_ =
            static_cast<int>(std::ranges::count_if(band_clear_, [this](std::uint16_t clear) {
                return clear >= structure_min_clear_;
            }));
    }
    // Fresh ids for regions no record lands in start past the saved ones, so none repeats.
    next_room_ = std::max(next_room_, snapshot.next_room);
    resegment();
    // Names and types follow the room that now contains their point.
    for (const RoomRecord& record : snapshot.rooms)
    {
        const int label = roomLabelAt(record.x, record.y);
        if (label <= 0 || label > static_cast<int>(rooms_.size()))
        {
            continue;
        }
        RoomState& room      = rooms_[static_cast<std::size_t>(label - 1)];
        room.id              = record.id;
        room.name            = record.name;
        room.type            = record.type;
        room.type_confidence = record.type_confidence;
        room.type_source     = record.type_source;
        room.checked         = record.checked;
    }
    // Crops from the last run; an object that already has a name needs no second description.
    for (const MappedObject& object : objects_.objects())
    {
        const std::filesystem::path path =
            std::filesystem::path(world_dir_) / "crops" / (objectId(object.id) + ".jpg");
        std::ifstream in(path, std::ios::binary);
        if (in)
        {
            crops_[object.id].assign(
                std::istreambuf_iterator<char>(in),
                std::istreambuf_iterator<char>());
        }
        if (!object.name.empty())
        {
            described_.insert(object.id);
        }
    }
    RCLCPP_INFO(
        get_logger(),
        "resumed %zu objects and the camera coverage",
        objects_.objects().size());
    return true;
}

int WorldModelNode::roomLabelAt(double x, double y) const
{
    if (room_labels_.empty())
    {
        return 0;
    }
    const CellIndex cell = geometry_.toCell(x, y);
    // Furniture and walls sit on occupied cells, outside every room: take the nearest room.
    const int reach = geometry_.cellsFor(1.5);
    for (int radius = 0; radius <= reach; ++radius)
    {
        for (int dy = -radius; dy <= radius; ++dy)
        {
            for (int dx = -radius; dx <= radius; ++dx)
            {
                if (std::max(std::abs(dx), std::abs(dy)) != radius ||
                    !geometry_.contains(cell.x + dx, cell.y + dy))
                {
                    continue;
                }
                const int label = room_labels_.at<int>(cell.y + dy, cell.x + dx);
                if (label > 0)
                {
                    return label;
                }
            }
        }
    }
    return 0;
}

const WorldModelNode::RoomState* WorldModelNode::roomByLabel(int label) const
{
    return label > 0 && label <= static_cast<int>(rooms_.size()) ?
               &rooms_[static_cast<std::size_t>(label - 1)] :
               nullptr;
}

const WorldModelNode::RoomState* WorldModelNode::roomByText(const std::string& text) const
{
    const std::string wanted = lowered(text);
    for (const RoomState& room : rooms_)
    {
        if (lowered(room.id) == wanted || lowered(room.name) == wanted ||
            (!room.type.empty() && lowered(room.type) == wanted))
        {
            return &room;
        }
    }
    return nullptr;
}

void WorldModelNode::typeRooms()
{
    if (room_types_.types.empty())
    {
        return;
    }
    std::vector<std::vector<std::string>> labels(rooms_.size());
    for (const MappedObject& object : objects_.objects())
    {
        if (object.state != ObjectState::kActive || !objects_.confirmed(object))
        {
            continue;
        }
        const int label = roomLabelAt(object.box_centre.x(), object.box_centre.y());
        if (label > 0 && label <= static_cast<int>(rooms_.size()))
        {
            labels[static_cast<std::size_t>(label - 1)].push_back(object.label());
        }
    }
    for (std::size_t slot = 0; slot < rooms_.size(); ++slot)
    {
        RoomState&       room = rooms_[slot];
        const RoomTyping typing =
            classifyRoom(room_types_, labels[slot], room.region.length, room.region.width);
        if (objectsRetype(
                typing,
                { room.type, room.type_confidence },
                room.type_source,
                describe_rooms_below_))
        {
            room.type            = typing.type;
            room.type_confidence = typing.probability;
            room.type_source     = typing.type.empty() ? "" : "objects";
            dirty_               = true;
        }
    }
}

// --- services -------------------------------------------------------------------------------

void WorldModelNode::onNextViewpoint(
    const canopy_msgs::srv::NextViewpoint::Request::SharedPtr&  request,
    const canopy_msgs::srv::NextViewpoint::Response::SharedPtr& response)
{
    using Response   = canopy_msgs::srv::NextViewpoint::Response;
    const auto robot = robotPose();
    if (cells_.empty() || !robot)
    {
        response->status  = Response::STATUS_UNAVAILABLE;
        response->message = cells_.empty() ? "no map yet" : "no robot pose on TF yet";
        return;
    }
    if (map_changed_)
    {
        resegment();
    }
    const bool frontier = request->mode == canopy_msgs::srv::NextViewpoint::Request::MODE_FRONTIER;
    // The camera pass predicts what each camera will see, so it waits for their real mounts.
    if (!frontier && std::ranges::none_of(cameras_, [](const CameraFeed& camera) {
            return camera.model.has_value();
        }))
    {
        response->status  = Response::STATUS_UNAVAILABLE;
        response->message = "no camera mount on TF yet";
        return;
    }
    const auto               started = std::chrono::steady_clock::now();
    std::optional<Viewpoint> look    = frontier ? std::nullopt : secondLook(*robot);
    if (!look)
    {
        endSecondLook();
    }
    Plan plan = look     ? Plan{ PlanStatus::kViewpoint, std::move(*look), {} } :
                frontier ? planner_.nextFrontier(plan_cells_, geometry_, *robot) :
                           planner_.nextCoverage(coverage_, room_labels_, *robot, plan_cells_);
    // The frontier pass leaves corners of the map too small to walk to, behind a wardrobe or in a
    // notch of a room, and the camera pass maps most of them on its way: the rest get a look.
    if (!frontier && plan.status == PlanStatus::kDone)
    {
        Plan pocket =
            planner_.nextPocketLook(plan_cells_, floorPlan() != kUnknown, geometry_, *robot);
        if (pocket.status == PlanStatus::kViewpoint)
        {
            RCLCPP_INFO(
                get_logger(),
                "looking into a pocket of unknown from (%.2f, %.2f), %.0f cells of its edge "
                "unknown; %s",
                pocket.viewpoint.x,
                pocket.viewpoint.y,
                pocket.viewpoint.gain,
                pocket.reason.c_str());
            plan = std::move(pocket);
        }
        else if (pocket.status == PlanStatus::kDone)
        {
            plan.reason += "; " + pocket.reason;
        }
    }
    const double took_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

    response->message = plan.reason;
    switch (plan.status)
    {
        case PlanStatus::kDone:
            response->status = Response::STATUS_DONE;
            RCLCPP_INFO(
                get_logger(),
                "%s done: %s",
                frontier ? "frontier" : "coverage",
                plan.reason.c_str());
            dirty_ = true;
            heading_to_.reset();
            return;
        case PlanStatus::kUnavailable:
            response->status = Response::STATUS_UNAVAILABLE;
            return;
        case PlanStatus::kStuck:
            response->status = Response::STATUS_STUCK;
            RCLCPP_WARN(get_logger(), "%s", plan.reason.c_str());
            return;
        case PlanStatus::kViewpoint:
            break;
    }
    const Viewpoint& viewpoint     = plan.viewpoint;
    heading_to_                    = viewpoint;
    response->status               = Response::STATUS_VIEWPOINT;
    response->viewpoint_id         = viewpoint.id;
    response->pose.header.frame_id = map_frame_;
    response->pose.header.stamp    = now();
    response->pose.pose            = poseOf(
        viewpoint.x,
        viewpoint.y,
        0.0,
        viewpoint.headings.empty() ? 0.0 : viewpoint.headings.front());
    for (const double heading : viewpoint.headings)
    {
        response->headings.push_back(static_cast<float>(heading));
    }
    if (const RoomState* room = roomByLabel(roomLabelAt(viewpoint.x, viewpoint.y)))
    {
        response->room_id = room->id;
    }
    response->expected_gain = static_cast<float>(viewpoint.gain);
    // The mapped area rides along, as the frontier pass's stopping rule counts it, and what became
    // of the detector's masks on the way here.
    RCLCPP_INFO(
        get_logger(),
        "viewpoint %u at (%.2f, %.2f), %zu headings, gain %.0f, cost %.1f s, planned in %.0f ms, "
        "%.1f m2 mapped; since the last: %d keyframes, %d still frames turning; mask frames %d "
        "used, %d moving, %d without "
        "depth, %d without pose, %d dropped; work ms mean/max (count): depth %.1f/%.1f (%d), "
        "masks %.1f/%.1f (%d), cloud %.1f/%.1f (%d), state %.1f/%.1f (%d)",
        viewpoint.id,
        viewpoint.x,
        viewpoint.y,
        viewpoint.headings.size(),
        viewpoint.gain,
        viewpoint.cost,
        took_ms,
        cv::countNonZero(cells_ != kUnknown) * geometry_.resolution * geometry_.resolution,
        keyframes_taken_,
        views_moving_,
        mask_tally_.used,
        mask_tally_.moving,
        mask_tally_.no_depth,
        mask_tally_.no_pose,
        mask_tally_.dropped,
        depth_timing_.meanMs(),
        depth_timing_.max_ms,
        depth_timing_.count,
        mask_timing_.meanMs(),
        mask_timing_.max_ms,
        mask_timing_.count,
        cloud_timing_.meanMs(),
        cloud_timing_.max_ms,
        cloud_timing_.count,
        state_timing_.meanMs(),
        state_timing_.max_ms,
        state_timing_.count);
    mask_tally_      = {};
    depth_tally_     = {};
    keyframes_taken_ = 0;
    views_moving_    = 0;
    depth_timing_    = {};
    mask_timing_     = {};
    cloud_timing_    = {};
    state_timing_    = {};
    predicted_on_    = geometry_;
    visits_.push_back({ viewpoint.x, viewpoint.y, viewpoint.id, look.has_value(), std::nullopt });
}

std::optional<Viewpoint> WorldModelNode::secondLook(const Pose2D& robot)
{
    const double        stamp         = now().seconds();
    const MappedObject* best          = nullptr;
    double              best_distance = second_look_reach_;
    bool                prepared      = false;
    // Past confirm_s a glimpse is dropped whatever a look shows.
    const auto due = [&](const MappedObject& object) {
        return !looked_again_.contains(object.id) &&
               stamp - object.first_seen <= objects_.params().confirm_s;
    };
    for (const MappedObject* object : objects_.glimpses())
    {
        if (!due(*object))
        {
            continue;
        }
        const double distance =
            std::hypot(object->seen_from.x() - robot.x, object->seen_from.y() - robot.y);
        if (distance > best_distance)
        {
            continue;
        }
        // Only where a viewpoint may stand, reached over traversable floor: the map may have grown
        // around the spot since, and a stop inside an obstacle's inflation leaves Nav2 no way out.
        if (!prepared)
        {
            planner_.prepare(plan_cells_, geometry_, robot);
            prepared = true;
        }
        if (!planner_.standable(geometry_, object->seen_from.x(), object->seen_from.y()))
        {
            // Never looked at again, a glimpse is dropped at confirm_s: say why it was passed over.
            RCLCPP_INFO(
                get_logger(),
                "No second look at object %d: where it was seen from is no longer a "
                "place to stand",
                object->id);
            continue;
        }
        best          = object;
        best_distance = distance;
    }
    if (best == nullptr)
    {
        return std::nullopt;
    }
    const Eigen::Vector2d spot = best->seen_from;
    std::vector<Glimpse>  candidates;
    for (const MappedObject* object : objects_.glimpses())
    {
        if (due(*object))
        {
            candidates.push_back({ .id         = object->id,
                                   .seen_from  = object->seen_from,
                                   .box_centre = object->box_centre });
        }
    }
    const GlimpseGroup group = groupGlimpses(candidates, spot, second_look_limits_);
    Viewpoint          view  = planner_.glance(spot.x(), spot.y(), 0.0);
    view.headings            = group.headings_rad;
    looked_again_.claim(view.id, group.ids);
    second_look_spot_ = spot;
    for (CameraFeed& camera : cameras_)
    {
        camera.force_keyframe = true;
    }
    RCLCPP_INFO(
        get_logger(),
        "second look at %zu glimpses seen from (%.2f, %.2f), %zu headings",
        group.ids.size(),
        spot.x(),
        spot.y(),
        view.headings.size());
    return view;
}

void WorldModelNode::onReportViewpoint(
    const canopy_msgs::srv::ReportViewpoint::Request::SharedPtr& request,
    const canopy_msgs::srv::ReportViewpoint::Response::SharedPtr& /*response*/)
{
    // What the stop delivered against what was predicted of it, before report() writes anything
    // off: a stop far short lost its frames to the stillness gate, the queue, or where it stood.
    const auto robot = robotPose();
    if (request->reached && robot && heading_to_ && heading_to_->id == request->viewpoint_id &&
        !heading_to_->predicted.empty() && predicted_on_ == geometry_)
    {
        // Seen of predicted, by kind: floor, faces, surfaces.
        const int                         count = static_cast<int>(geometry_.cellCount());
        std::array<std::array<int, 2>, 3> tally{};
        for (const int target : heading_to_->predicted)
        {
            const bool surface = target >= count;
            const auto kind    = surface ? 2 : coverage_.kind(target) == TargetKind::kFace ? 1 : 0;
            const bool missed =
                surface ? coverage_.surfacePending(target - count) : coverage_.pending(target);
            ++tally.at(kind).at(1);
            tally.at(kind).at(0) += static_cast<int>(!missed);
        }
        const double last =
            heading_to_->headings.empty() ? robot->yaw : heading_to_->headings.back();
        RCLCPP_INFO(
            get_logger(),
            "viewpoint %u reached: saw %d/%d floor, %d/%d faces, %d/%d surfaces predicted; depth "
            "frames %d used, %d moving, %d dropped, %d without pose; stopped %.2f m off, facing "
            "%.0f deg off the last heading",
            request->viewpoint_id,
            tally[0][0],
            tally[0][1],
            tally[1][0],
            tally[1][1],
            tally[2][0],
            tally[2][1],
            depth_tally_.used,
            depth_tally_.moving,
            depth_tally_.dropped,
            depth_tally_.no_pose,
            std::hypot(robot->x - heading_to_->x, robot->y - heading_to_->y),
            std::abs(std::remainder(robot->yaw - last, 2.0 * std::numbers::pi)) * 180.0 /
                std::numbers::pi);
    }
    planner_.report(coverage_, request->viewpoint_id, request->reached);
    looked_again_.settle(request->viewpoint_id, request->reached);
    if (heading_to_ && heading_to_->id == request->viewpoint_id)
    {
        endSecondLook();
    }
    const auto visit = std::ranges::find(visits_, request->viewpoint_id, &Visit::id);
    if (visit != visits_.end())
    {
        visit->reached = request->reached;
    }
    // The last heading's frame, after its dwell: a settled, unblurred look at the room.
    if (describe_ && request->reached)
    {
        storeRoomView();
    }
    dirty_ = true;
}

std::vector<std::pair<const MappedObject*, double>> WorldModelNode::matchObjects(
    const std::string& query, const std::string& room,
    const std::vector<float>& query_embedding) const
{
    const RoomState* in_room = room.empty() ? nullptr : roomByText(room);
    std::vector<std::pair<const MappedObject*, double>> matches;
    if (!room.empty() && in_room == nullptr)
    {
        return matches;  // A room nobody knows: "not found", never "found somewhere else".
    }
    // "dustbin" finds what the detector calls a trash can.
    const std::string wanted = room_types_.canonical(query);
    const bool        everything =
        query_embedding.empty() && namesNothing(query, search_everything_words_);
    for (const MappedObject& object : objects_.objects())
    {
        if (!shown(object))
        {
            continue;
        }
        if (in_room != nullptr &&
            roomByLabel(roomLabelAt(object.box_centre.x(), object.box_centre.y())) != in_room)
        {
            continue;
        }
        double score = 0.0;
        // Nothing named is everything there, as "what is in the bedroom" asks.
        if (everything || lowered(query) == lowered(objectId(object.id)))
        {
            score = 1.0;
        }
        else if (!query.empty())
        {
            if (room_types_.canonical(object.label()) == wanted ||
                room_types_.canonical(object.name) == wanted)
            {
                score = 1.0;
            }
            else if (
                containsWord(object.label(), query) || containsWord(query, object.label()) ||
                containsWord(object.name, query) || containsWord(object.name, wanted))
            {
                score = 0.8;
            }
            else if (containsWord(object.caption, query))
            {
                score = 0.6;
            }
            else
            {
                // A runner-up label: worth something in proportion to its share of the votes.
                float total = 0.0F;
                float vote  = 0.0F;
                for (const auto& [label, weight] : object.votes)
                {
                    total += weight;
                    vote += room_types_.canonical(label) == wanted ? weight : 0.0F;
                }
                if (total > 0.0F)
                {
                    score = 0.5 * static_cast<double>(vote / total);
                }
            }
        }
        // No embedding on either side is -1, which scores nothing.
        const double cosine = ObjectMap::similarity(query_embedding, object.embedding);
        score               = std::max(
            score,
            std::clamp((cosine - search_embedding_floor_) / search_embedding_span_, 0.0, 1.0));
        if (object.state == ObjectState::kStale)
        {
            score *= 0.5;
        }
        if (score > 0.0)
        {
            matches.emplace_back(&object, score);
        }
    }
    std::sort(matches.begin(), matches.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    return matches;
}

void WorldModelNode::onFindObjects(
    const canopy_msgs::srv::FindObjects::Request::SharedPtr&  request,
    const canopy_msgs::srv::FindObjects::Response::SharedPtr& response)
{
    const auto matches = matchObjects(request->query, request->room, request->query_embedding);
    const auto limit   = request->max_results == 0 ? std::size_t{ 10 } :
                                                     static_cast<std::size_t>(request->max_results);
    for (std::size_t i = 0; i < matches.size() && i < limit; ++i)
    {
        response->objects.push_back(toMessage(*matches[i].first));
        response->scores.push_back(static_cast<float>(matches[i].second));
    }
    response->found = !matches.empty() && matches.front().second >= search_found_score_;

    // What share of the searched rooms the camera has seen: a "no" is only as good as this.
    const std::vector<CoverageTally> tallies =
        coverage_.tally(room_labels_, static_cast<int>(rooms_.size()));
    const RoomState* in_room = request->room.empty() ? nullptr : roomByText(request->room);
    double           seen    = 0.0;
    double           total   = 0.0;
    for (std::size_t slot = 0; slot < rooms_.size(); ++slot)
    {
        if (in_room != nullptr && in_room != &rooms_[slot])
        {
            continue;
        }
        const CoverageTally& tally = tallies[slot + 1];
        seen += tally.floor_seen + tally.face_seen;
        total += tally.floor + tally.face;
    }
    response->searched_coverage = total > 0.0 ? static_cast<float>(seen / total) : 0.0F;
    if (!request->room.empty() && in_room == nullptr)
    {
        response->message = "no room called '" + request->room + "'";
    }
    else if (request->query_embedding.empty() && namesNothing(request->query, search_everything_words_))
    {
        // Asked for everything, the count is the answer, whatever the list is cut to.
        response->message = std::format(
            "{} objects{}{}",
            matches.size(),
            request->room.empty() ? "" : " in " + request->room,
            matches.size() > limit ? std::format("; the first {} listed", limit) : "");
    }
    else if (!response->found)
    {
        response->message = "not in the " +
                            std::to_string(static_cast<int>(100.0 * response->searched_coverage)) +
                            "% of the searched area the camera has seen";
    }

    // The rooms of what is listed by what they are called: given ids alone, a model named the
    // rooms itself, and wrongly.
    std::string                   rooms;
    std::vector<const RoomState*> named;
    for (const auto& object : response->objects)
    {
        const RoomState* room = roomByText(object.room_id);
        if (room != nullptr && std::ranges::find(named, room) == named.end())
        {
            named.push_back(room);
            rooms +=
                (rooms.empty() ? "" : ", ") + room->id + " " + roomWord(room->name, room->type);
        }
    }
    if (!rooms.empty())
    {
        response->message += (response->message.empty() ? "in " : "; in ") + rooms;
    }
}

void WorldModelNode::onObjectHistory(
    const canopy_msgs::srv::ObjectHistory::Request::SharedPtr&  request,
    const canopy_msgs::srv::ObjectHistory::Response::SharedPtr& response) const
{
    const double since  = rclcpp::Time(request->since).seconds();
    const auto   most   = request->max_events == 0 ? std::size_t{ 50 } :
                                                     static_cast<std::size_t>(request->max_events);
    auto         events = objects_.history(request->query, since, most);
    // A described object, "the red mug", is no label's whole: the search's best matches, each
    // as good as the first, stand in.
    if (events.empty() && !request->query.empty())
    {
        const auto    matches = matchObjects(request->query, "", {});
        std::set<int> ids;
        for (const auto& [object, score] : matches)
        {
            if (score < search_found_score_ || score < matches.front().second - 1e-6)
            {
                break;
            }
            ids.insert(object->id);
        }
        events = objects_.history(std::move(ids), since, most);
    }
    for (const ObjectEvent& event : events)
    {
        canopy_msgs::msg::ObjectEvent out;
        out.stamp      = rclcpp::Time(static_cast<std::int64_t>(event.stamp * 1e9));
        out.id         = objectId(event.id);
        out.label      = event.label;
        out.kind       = std::string(kindName(event.kind));
        out.position.x = event.at.x();
        out.position.y = event.at.y();
        if (const RoomState* room = roomByLabel(roomLabelAt(event.at.x(), event.at.y())))
        {
            out.room_id = room->id;
        }
        out.other_id = event.other != 0 ? objectId(event.other) : std::string{};
        out.detail   = event.detail;
        response->events.push_back(std::move(out));
    }
    if (response->events.empty())
    {
        response->message = request->query.empty() ?
                                "nothing has happened to any object yet" :
                                "nothing is kept about '" + request->query + "'";
    }
}

void WorldModelNode::onGetApproachPose(
    const canopy_msgs::srv::GetApproachPose::Request::SharedPtr&  request,
    const canopy_msgs::srv::GetApproachPose::Response::SharedPtr& response)
{
    const auto robot = robotPose();
    if (cells_.empty() || !robot)
    {
        response->message = cells_.empty() ? "no map yet" : "no robot pose on TF yet";
        return;
    }
    planner_.prepare(plan_cells_, geometry_, *robot);

    Footprint   footprint;
    std::string target_id;
    if (const RoomState* room = roomByText(request->target))
    {
        // A room: its most open spot, facing into it.
        const cv::Mat& clearance = planner_.clearance();
        double         best      = -1.0;
        CellIndex      spot;
        for (int y = 0; y < geometry_.height; ++y)
        {
            for (int x = 0; x < geometry_.width; ++x)
            {
                if (room_labels_.at<int>(y, x) == room->region.label &&
                    clearance.at<float>(y, x) > best &&
                    std::isfinite(
                        planner_.travel()[static_cast<std::size_t>(geometry_.index(x, y))]))
                {
                    best = clearance.at<float>(y, x);
                    spot = { x, y };
                }
            }
        }
        if (best < approach_params_.robot_radius)
        {
            response->message = room->name + " has no reachable open spot";
            return;
        }
        const double x                 = geometry_.centreX(spot.x);
        const double y                 = geometry_.centreY(spot.y);
        response->success              = true;
        response->target_id            = room->id;
        response->pose.header.frame_id = map_frame_;
        response->pose.header.stamp    = now();
        response->pose.pose            = poseOf(x, y, 0.0, std::atan2(y - robot->y, x - robot->x));
        response->message              = "the middle of " + room->name;
        return;
    }

    const auto          matches = matchObjects(request->target, request->room, {});
    const MappedObject* object  = nullptr;
    double              nearest = std::numeric_limits<double>::infinity();
    for (const auto& [candidate, score] : matches)
    {
        if (score < matches.front().second - 1e-6 || candidate->state != ObjectState::kActive)
        {
            continue;
        }
        // Among equally good matches, the one nearest the robot.
        const double distance =
            std::hypot(candidate->box_centre.x() - robot->x, candidate->box_centre.y() - robot->y);
        if (distance < nearest)
        {
            nearest = distance;
            object  = candidate;
        }
    }
    if (object == nullptr)
    {
        if (!request->room.empty() && roomByText(request->room) == nullptr)
        {
            response->message = "no room called '" + request->room + "'";
            return;
        }
        response->message = "nothing matching '" + request->target + "'" +
                            (request->room.empty() ? std::string{} : " in " + request->room) +
                            " is on the map";
        return;
    }
    footprint = footprintOf(*object);
    target_id = objectId(object->id);
    // Every standoff out to it is sampled: a bogus one would allocate without end.
    if (!(request->standoff <= kMaxStandoff))
    {
        response->message = std::format("a standoff over {} m", kMaxStandoff);
        return;
    }
    const auto pose = approachPose(
        cells_,
        planner_.travel(),
        geometry_,
        footprint,
        request->standoff,
        approach_params_);
    if (!pose)
    {
        response->message = "no reachable spot near " + target_id;
        return;
    }
    response->success              = true;
    response->target_id            = target_id;
    response->pose.header.frame_id = map_frame_;
    response->pose.header.stamp    = now();
    response->pose.pose            = poseOf(pose->x, pose->y, 0.0, pose->yaw);
    response->message              = "facing " + object->label() + " " + target_id;
}

void WorldModelNode::onReload(const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    response->success = false;
    if (world_dir_.empty())
    {
        response->message = "world_dir is not set";
        return;
    }
    std::string                  error;
    std::optional<WorldStamp>    stamp;
    std::optional<WorldSnapshot> snapshot;
    {
        const WorldLock lock(world_dir_, false);
        stamp    = worldStamp(world_dir_);
        snapshot = loadWorld(world_dir_, error);
    }
    if (!snapshot)
    {
        response->message = error;  // Whatever was waiting to be restored still is.
        return;
    }
    world_stamp_     = stamp;
    pending_restore_ = std::move(snapshot);
    // Without a map yet it waits, as the startup restore does, for the first one.
    if (cells_.empty())
    {
        response->success = true;
        response->message = "queued until the first map arrives";
        return;
    }
    response->success = applyRestore();
    response->message = response->success ?
                            "reloaded " + world_dir_ :
                            "the world on disk was built on another map or voxel size; it was "
                            "moved aside and this node's world kept";
}

void WorldModelNode::onCleanUp(const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    const std::vector<std::string> removed = objects_.cleanUp(cleanup_params_);
    objects_.noteChanges(now().seconds());
    for (const std::string& line : removed)
    {
        RCLCPP_INFO(get_logger(), "clean-up removed %s", line.c_str());
    }
    // Their surfaces go with them; they stay in the world, marked, for a person to restore.
    coverage_.setSurfaces(objects_.surfaces());
    dirty_            = dirty_ || !removed.empty();
    response->success = true;
    response->message = std::format("removed {} objects", removed.size());
}

void WorldModelNode::onSave(
    const std_srvs::srv::Trigger::Request::SharedPtr& /*request*/,
    const std_srvs::srv::Trigger::Response::SharedPtr& response)
{
    if (world_dir_.empty())
    {
        // Saving is switched off, not failing: a mission that ends by saving has still succeeded.
        response->success = true;
        response->message = "world_dir is not set; nothing saved";
        return;
    }
    const std::string failure = saveNow();
    response->success         = failure.empty();
    response->message         = failure.empty() ? "saved to " + world_dir_ : failure;
}

std::string WorldModelNode::saveNow()
{
    if (world_dir_.empty() || cells_.empty())
    {
        return "nothing to save";
    }
    const WorldLock lock(world_dir_, true);
    // Written by someone else since, most likely a map editor: theirs is the newer world.
    if (const auto stamp = worldStamp(world_dir_); stamp && stamp != world_stamp_)
    {
        return "world.yaml changed on disk since this node wrote it; ~/reload takes the edits";
    }
    WorldSnapshot snapshot;
    snapshot.next_object = objects_.nextId();
    snapshot.geometry    = geometry_;
    snapshot.voxel       = objects_.params().voxel;
    snapshot.cells.assign(cells_.datastart, cells_.dataend);
    const cv::Mat plan = floorPlan();
    snapshot.plan.assign(plan.datastart, plan.dataend);
    const bool walls = structure_hits_.size() == geometry_.cellCount();
    snapshot.structure_hits =
        walls ? structure_hits_ : std::vector<std::uint16_t>(snapshot.cells.size());
    snapshot.band_clear = walls ? band_clear_ : std::vector<std::uint16_t>(snapshot.cells.size());
    snapshot.next_room  = next_room_;
    for (const RoomState& room : rooms_)
    {
        // A point inside the room: its peak clearance cell would do; its centroid usually does.
        double x = room.region.centroid_x;
        double y = room.region.centroid_y;
        if (roomLabelAt(x, y) != room.region.label)
        {
            for (int index = 0; index < static_cast<int>(geometry_.cellCount()); ++index)
            {
                if (room_labels_.ptr<int>(0)[index] == room.region.label)
                {
                    x = geometry_.centreX(index % geometry_.width);
                    y = geometry_.centreY(index / geometry_.width);
                    break;
                }
            }
        }
        RoomRecord record{ .id              = room.id,
                           .name            = room.name,
                           .type            = room.type,
                           .type_confidence = room.type_confidence,
                           .type_source     = room.type_source,
                           .x               = x,
                           .y               = y,
                           .checked         = room.checked,
                           .outline         = {} };
        for (const cv::Point2d& corner : room.region.outline)
        {
            record.outline.emplace_back(corner.x, corner.y);
        }
        snapshot.rooms.push_back(std::move(record));
    }
    // The boxes as shown: the map's outline where it gave one.
    snapshot.objects = objects_.objects();
    snapshot.events.assign(objects_.events().begin(), objects_.events().end());
    for (MappedObject& object : snapshot.objects)
    {
        const Footprint box = footprintOf(object);
        object.box_centre   = box.centre;
        object.box_size     = box.size;
        object.box_yaw      = box.yaw;
    }
    const auto layers        = coverage_.layers();
    snapshot.quality         = *layers[0];
    snapshot.surface_quality = *layers[1];
    snapshot.flags           = *layers[2];
    std::string failure      = saveWorld(world_dir_, snapshot);
    if (failure.empty())
    {
        world_stamp_                      = worldStamp(world_dir_);
        const std::filesystem::path crops = std::filesystem::path(world_dir_) / "crops";
        std::error_code             error;
        std::filesystem::create_directories(crops, error);
        // Only objects that still exist: a merged or pruned one's crop would show beside nothing.
        std::erase_if(crops_, [this](const auto& entry) {
            return objects_.find(entry.first) == nullptr;
        });
        for (const auto& entry : std::filesystem::directory_iterator(crops, error))
        {
            const std::string stem = entry.path().stem().string();
            int               id   = 0;
            if (stem.size() > 1 && stem[0] == 'O' &&
                std::from_chars(stem.data() + 1, stem.data() + stem.size(), id).ec == std::errc{} &&
                objects_.find(id) == nullptr)
            {
                std::filesystem::remove(entry.path(), error);
            }
        }
        for (const auto& [id, jpeg] : crops_)
        {
            std::ofstream out(crops / (objectId(id) + ".jpg"), std::ios::binary | std::ios::trunc);
            out.write(
                reinterpret_cast<const char*>(jpeg.data()),
                static_cast<std::streamsize>(jpeg.size()));
        }
        // The map the world was built on, and a picture of both, beside it.
        failure = saveOccupancy(world_dir_, plan, geometry_);
        if (failure.empty() && !cv::imwrite(
                                   (std::filesystem::path(world_dir_) / "semantic_map.png").string(),
                                   renderSemanticMap()))
        {
            failure = "cannot write semantic_map.png";
        }
        // The LiDAR's wall-height returns the plan closes its walls on, north up like map.pgm:
        // with coverage.bin's map they rebuild the floor plan offline.
        if (failure.empty())
        {
            cv::Mat hits;
            cv::flip(wallMask(0), hits, 0);
            if (!cv::imwrite((std::filesystem::path(world_dir_) / "wall_hits.png").string(), hits))
            {
                failure = "cannot write wall_hits.png";
            }
        }
        dirty_ = !failure.empty();
    }
    return failure;
}

nav_msgs::msg::OccupancyGrid WorldModelNode::gridMessage(const cv::Mat& cells) const
{
    nav_msgs::msg::OccupancyGrid grid;
    grid.header.stamp              = now();
    grid.header.frame_id           = map_frame_;
    grid.info.resolution           = static_cast<float>(geometry_.resolution);
    grid.info.width                = static_cast<std::uint32_t>(geometry_.width);
    grid.info.height               = static_cast<std::uint32_t>(geometry_.height);
    grid.info.origin.position.x    = geometry_.origin_x;
    grid.info.origin.position.y    = geometry_.origin_y;
    grid.info.origin.orientation.w = 1.0;
    grid.data.resize(geometry_.cellCount());
    for (std::size_t index = 0; index < grid.data.size(); ++index)
    {
        const std::uint8_t cell = cells.ptr<std::uint8_t>(0)[index];
        grid.data[index] =
            static_cast<std::int8_t>(cell == kOccupied ? 100 : (cell == kFree ? 0 : -1));
    }
    return grid;
}

cv::Mat WorldModelNode::renderSemanticMap() const
{
    std::vector<RenderRoom> rooms;
    for (const RoomState& room : rooms_)
    {
        std::string text = room.id + " " + (room.type.empty() ? room.name : room.type);
        rooms.push_back({ std::move(text), room.region.centroid_x, room.region.centroid_y });
    }
    std::vector<RenderObject> objects;
    for (const MappedObject& object : objects_.objects())
    {
        if (object.state == ObjectState::kActive && objects_.confirmed(object))
        {
            objects.push_back({ footprintOf(object), object.label() });
        }
    }
    const cv::Mat plan = floorPlan();
    return renderWorld(plan, geometry_, claimUnlabelledFloor(room_labels_, plan), rooms, objects);
}

// --- publishing -----------------------------------------------------------------------------

canopy_msgs::msg::WorldObject WorldModelNode::toMessage(const MappedObject& object) const
{
    canopy_msgs::msg::WorldObject out;
    out.id         = objectId(object.id);
    out.label      = object.label();
    out.name       = object.name;
    out.caption    = object.caption;
    out.confidence = object.confidence();
    if (const RoomState* room =
            roomByLabel(roomLabelAt(object.box_centre.x(), object.box_centre.y())))
    {
        out.room_id = room->id;
    }
    out.support_id      = object.support > 0 ? objectId(object.support) : std::string{};
    const Footprint box = footprintOf(object);
    out.pose = poseOf(box.centre.x(), box.centre.y(), 0.5 * (object.z_min + object.z_max), box.yaw);
    out.size.x       = box.size.x();
    out.size.y       = box.size.y();
    out.size.z       = object.height();
    out.observations = static_cast<std::uint32_t>(object.observations);
    out.first_seen   = rclcpp::Time(static_cast<std::int64_t>(object.first_seen * 1e9));
    out.last_seen    = rclcpp::Time(static_cast<std::int64_t>(object.last_seen * 1e9));
    out.state        = static_cast<std::uint8_t>(object.state);
    return out;
}

void WorldModelNode::publishState()
{
    if (cells_.empty())
    {
        return;
    }
    // Walls keep arriving from the LiDAR while the robot explores; rooms follow them.
    const int  seen       = structure_cells_ + cleared_cells_;
    const bool walls_grew = structure_cells_ >= structure_min_cells_ &&
                            seen > structure_cells_segmented_ + (structure_cells_segmented_ / 20);

    if ((map_changed_ || walls_grew) && (now() - last_segmented_).seconds() >= resegment_period_s_)
    {
        resegment();
    }
    typeRooms();
    // The map's outline under each floor object, its sides then set by what they face.
    const cv::Mat plan = structureReady() ? floorPlan() : cv::Mat();
    fitted_ = fitToMap(objects_.objects(), furnitureCells(plan), geometry_, map_fit_params_, plan);
    settleSides(fitted_, plan, wallMask(0), geometry_, map_fit_params_);

    const auto                       stamp = now();
    const std::vector<CoverageTally> tallies =
        coverage_.tally(room_labels_, static_cast<int>(rooms_.size()));
    std::vector<int> object_counts(rooms_.size() + 1, 0);
    for (const MappedObject& object : objects_.objects())
    {
        if (shown(object))
        {
            ++object_counts[static_cast<std::size_t>(std::clamp(
                roomLabelAt(object.box_centre.x(), object.box_centre.y()),
                0,
                static_cast<int>(rooms_.size())))];
        }
    }

    canopy_msgs::msg::RoomArray rooms;
    rooms.header.stamp    = stamp;
    rooms.header.frame_id = map_frame_;
    for (std::size_t slot = 0; slot < rooms_.size(); ++slot)
    {
        const RoomState&       state = rooms_[slot];
        const CoverageTally&   tally = tallies[slot + 1];
        canopy_msgs::msg::Room room;
        room.id              = state.id;
        room.name            = state.name;
        room.type            = state.type;
        room.type_confidence = static_cast<float>(state.type_confidence);
        room.type_source     = state.type_source;
        for (const cv::Point2d& corner : state.region.outline)
        {
            geometry_msgs::msg::Point32 point;
            point.x = static_cast<float>(corner.x);
            point.y = static_cast<float>(corner.y);
            room.outline.points.push_back(point);
        }
        room.centroid.x = state.region.centroid_x;
        room.centroid.y = state.region.centroid_y;
        room.area       = static_cast<float>(state.region.area);
        for (const RegionContact& contact : state.region.contacts)
        {
            canopy_msgs::msg::Doorway doorway;
            if (const RoomState* other = roomByLabel(contact.to_label))
            {
                doorway.to_room = other->id;
            }
            doorway.centre.x = contact.x;
            doorway.centre.y = contact.y;
            doorway.width    = static_cast<float>(contact.width);
            room.doorways.push_back(doorway);
        }
        const auto share = [](int seen, int total) {
            return total > 0 ? static_cast<float>(seen) / static_cast<float>(total) : 0.0F;
        };
        room.floor_coverage     = share(tally.floor_seen, tally.floor);
        room.face_coverage      = share(tally.face_seen, tally.face);
        room.surface_coverage   = share(tally.surface_seen, tally.surface);
        room.unobservable_cells = static_cast<std::uint32_t>(tally.unobservable);
        room.object_count       = static_cast<std::uint32_t>(object_counts[slot + 1]);
        rooms.rooms.push_back(std::move(room));
    }
    rooms_pub_->publish(rooms);

    canopy_msgs::msg::WorldObjectArray objects;
    objects.header = rooms.header;
    for (const MappedObject& object : objects_.objects())
    {
        if (shown(object))
        {
            objects.objects.push_back(toMessage(object));
        }
    }
    objects_pub_->publish(objects);

    nav_msgs::msg::OccupancyGrid coverage;
    coverage.header                    = rooms.header;
    coverage.info.resolution           = static_cast<float>(geometry_.resolution);
    coverage.info.width                = static_cast<std::uint32_t>(geometry_.width);
    coverage.info.height               = static_cast<std::uint32_t>(geometry_.height);
    coverage.info.origin.position.x    = geometry_.origin_x;
    coverage.info.origin.position.y    = geometry_.origin_y;
    coverage.info.origin.orientation.w = 1.0;
    coverage.data                      = coverage_.statusGrid();
    coverage_pub_->publish(coverage);

    publishMarkers(tallies);
    extendTrail();
}

void WorldModelNode::publishMarkers(const std::vector<CoverageTally>& tallies)
{
    visualization_msgs::msg::MarkerArray markers;
    visualization_msgs::msg::Marker      clear;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    markers.markers.push_back(clear);

    const auto stamp = now();
    int        id    = 0;
    const auto base  = [&](const std::string& ns, int type) {
        return newMarker(map_frame_, stamp, ns, id++, type);
    };

    // Each room a tinted floor in its own colour, so the segmentation reads at a glance; the
    // same colours as the saved semantic_map.png.
    std::vector<visualization_msgs::msg::Marker> areas(rooms_.size());
    const int                                    step = std::max(1, geometry_.cellsFor(0.2));
    for (std::size_t slot = 0; slot < rooms_.size(); ++slot)
    {
        areas[slot]         = base("room_areas", visualization_msgs::msg::Marker::CUBE_LIST);
        areas[slot].scale.x = areas[slot].scale.y = geometry_.resolution * step;
        areas[slot].scale.z                       = 0.01;
        paint(areas[slot], roomColour(slot), 0.35F);
    }
    if (!room_labels_.empty())
    {
        for (int y = step / 2; y < geometry_.height; y += step)
        {
            for (int x = step / 2; x < geometry_.width; x += step)
            {
                const int label = room_labels_.at<int>(y, x);
                if (label > 0 && label <= static_cast<int>(rooms_.size()))
                {
                    areas[static_cast<std::size_t>(label - 1)].points.push_back(
                        point(geometry_.centreX(x), geometry_.centreY(y), 0.005));
                }
            }
        }
    }
    for (std::size_t slot = 0; slot < rooms_.size(); ++slot)
    {
        if (!areas[slot].points.empty())
        {
            markers.markers.push_back(areas[slot]);
        }
        const RoomState& room = rooms_[slot];
        auto outline          = base("room_outlines", visualization_msgs::msg::Marker::LINE_STRIP);
        outline.scale.x       = 0.05;
        paint(outline, roomColour(slot), 0.9F);
        for (const cv::Point2d& corner : room.region.outline)
        {
            outline.points.push_back(point(corner.x, corner.y, 0.02));
        }
        if (!outline.points.empty())
        {
            outline.points.push_back(outline.points.front());
            markers.markers.push_back(outline);
        }

        const CoverageTally& tally = tallies[slot + 1];
        const int            seen  = tally.floor_seen + tally.face_seen;
        const int            total = std::max(1, tally.floor + tally.face);
        auto text = base("room_names", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
        text.pose.position.x = room.region.centroid_x;
        text.pose.position.y = room.region.centroid_y;
        text.pose.position.z = 1.2;
        text.scale.z         = 0.4;
        paint(text, { 1.0F, 1.0F, 1.0F }, 1.0F);
        text.text = room.id + ": " + (room.type.empty() ? room.name : room.type) + "\n" +
                    std::to_string((100 * seen) / total) + "% seen";
        markers.markers.push_back(text);

        for (const RegionContact& contact : room.region.contacts)
        {
            auto door            = base("doorways", visualization_msgs::msg::Marker::CYLINDER);
            door.pose.position.x = contact.x;
            door.pose.position.y = contact.y;
            door.pose.position.z = 0.03;
            // A marker in the gap, not a disc across it: a doorway is a place, not an area.
            door.scale.x = door.scale.y = std::min(contact.width, 0.5);
            door.scale.z                = 0.04;
            paint(door, { 0.2F, 0.9F, 0.3F }, 0.5F);
            markers.markers.push_back(door);
        }
    }

    // Objects in their room's colour, a shade darker, named above.
    for (const MappedObject& object : objects_.objects())
    {
        if (!shown(object))
        {
            continue;
        }
        const Footprint box  = footprintOf(object);
        const int       room = roomLabelAt(box.centre.x(), box.centre.y());
        const cv::Vec3f rgb  = room > 0 ? roomColour(static_cast<std::size_t>(room - 1)) * 0.75F :
                                          cv::Vec3f(0.6F, 0.6F, 0.6F);
        auto            cube = base("objects", visualization_msgs::msg::Marker::CUBE);
        cube.pose =
            poseOf(box.centre.x(), box.centre.y(), 0.5 * (object.z_min + object.z_max), box.yaw);
        cube.scale.x = box.size.x();
        cube.scale.y = box.size.y();
        cube.scale.z = std::max(0.02, object.height());
        paint(cube, rgb, object.state == ObjectState::kStale ? 0.25F : 0.6F);
        markers.markers.push_back(cube);

        auto label = base("object_names", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
        label.pose.position = point(box.centre.x(), box.centre.y(), object.z_max + 0.15);
        label.scale.z       = 0.15;
        paint(label, { 1.0F, 1.0F, 1.0F }, 1.0F);
        label.text = object.label();
        if (!object.name.empty() && object.name != object.label())
        {
            label.text += " (" + object.name + ")";
        }
        markers.markers.push_back(label);
    }

    // Where the robot is headed and what it will face there.
    if (heading_to_)
    {
        auto spot    = base("viewpoint", visualization_msgs::msg::Marker::CYLINDER);
        spot.pose    = poseOf(heading_to_->x, heading_to_->y, 0.02, 0.0);
        spot.scale.x = spot.scale.y = 0.3;
        spot.scale.z                = 0.04;
        paint(spot, { 1.0F, 0.85F, 0.1F }, 0.9F);
        markers.markers.push_back(spot);
        for (const double heading : heading_to_->headings)
        {
            auto arrow = base("viewpoint", visualization_msgs::msg::Marker::ARROW);
            arrow.points.push_back(point(heading_to_->x, heading_to_->y, 0.1));
            arrow.points.push_back(point(
                heading_to_->x + (0.7 * std::cos(heading)),
                heading_to_->y + (0.7 * std::sin(heading)),
                0.1));
            arrow.scale.x = 0.05;
            arrow.scale.y = 0.12;
            arrow.scale.z = 0.15;
            paint(arrow, { 1.0F, 0.85F, 0.1F }, 0.9F);
            markers.markers.push_back(arrow);
        }
    }
    appendRunMarkers(markers, stamp, id);
    markers_pub_->publish(markers);
}

void WorldModelNode::appendRunMarkers(
    visualization_msgs::msg::MarkerArray& markers, const rclcpp::Time& stamp, int& id) const
{
    const auto base = [&](const std::string& ns, int type) {
        return newMarker(map_frame_, stamp, ns, id++, type);
    };

    // Every viewpoint so far, to follow the order the robot takes: reached green, refused red,
    // second looks violet, the one it is walking to yellow; the last few numbered.
    if (!visits_.empty())
    {
        auto dots    = base("visited", visualization_msgs::msg::Marker::SPHERE_LIST);
        dots.scale.x = dots.scale.y = dots.scale.z = 0.12;
        paint(dots, { 1.0F, 1.0F, 1.0F }, 1.0F);
        for (const Visit& visit : visits_)
        {
            const cv::Vec3f rgb = !visit.reached  ? cv::Vec3f(1.0F, 0.85F, 0.1F) :
                                  !*visit.reached ? cv::Vec3f(0.9F, 0.2F, 0.2F) :
                                  visit.glance    ? cv::Vec3f(0.7F, 0.4F, 1.0F) :
                                                    cv::Vec3f(0.2F, 0.8F, 0.3F);
            dots.points.push_back(point(visit.x, visit.y, 0.06));
            dots.colors.push_back(colourOf(rgb, 1.0F));
        }
        markers.markers.push_back(dots);
        const std::size_t first =
            visits_.size() > kNumberedVisits ? visits_.size() - kNumberedVisits : 0;
        for (std::size_t i = first; i < visits_.size(); ++i)
        {
            auto number = base("visit_numbers", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
            number.pose.position = point(visits_[i].x, visits_[i].y, 0.35);
            number.scale.z       = 0.2;
            paint(number, { 1.0F, 1.0F, 1.0F }, 1.0F);
            number.text = std::to_string(i + 1);
            markers.markers.push_back(number);
        }
    }

    // Objects seen once, not yet shown: a wire box and a question mark until a second sighting.
    for (const MappedObject* glimpse : objects_.glimpses())
    {
        auto frame    = base("glimpses", visualization_msgs::msg::Marker::LINE_LIST);
        frame.scale.x = 0.02;
        paint(frame, { 0.85F, 0.85F, 0.85F }, 0.9F);
        // Each corner's bottom and top edge to the next corner, and its upright.
        const auto ring = corners(glimpse->box());
        for (std::size_t i = 0; i < ring.size(); ++i)
        {
            const Eigen::Vector2d& from = ring.at(i);
            const Eigen::Vector2d& to   = ring.at((i + 1) % ring.size());
            for (const double z : { glimpse->z_min, glimpse->z_max })
            {
                frame.points.push_back(point(from.x(), from.y(), z));
                frame.points.push_back(point(to.x(), to.y(), z));
            }
            frame.points.push_back(point(from.x(), from.y(), glimpse->z_min));
            frame.points.push_back(point(from.x(), from.y(), glimpse->z_max));
        }
        markers.markers.push_back(frame);
        auto label = base("glimpses", visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
        label.pose.position =
            point(glimpse->box_centre.x(), glimpse->box_centre.y(), glimpse->z_max + 0.15);
        label.scale.z = 0.15;
        paint(label, { 0.85F, 0.85F, 0.85F }, 1.0F);
        label.text = glimpse->label() + "?";
        markers.markers.push_back(label);
    }

    // Where each camera looks now: its image's corners on the floor, out to coverage range.
    const double                   range = coverage_.params().max_range;
    const std::array<cv::Vec3f, 3> colours{
        { { 1.0F, 0.85F, 0.1F }, { 0.2F, 0.85F, 1.0F }, { 1.0F, 0.4F, 0.8F } }
    };
    std::size_t shade = 0;
    for (const CameraFeed& camera : cameras_)
    {
        const cv::Vec3f& colour = colours.at(shade++ % colours.size());
        if (!camera.intrinsics || camera.frame.empty())
        {
            continue;
        }
        const auto pose = mapFrom(camera.frame, builtin_interfaces::msg::Time{});
        if (!pose)
        {
            continue;
        }
        const Intrinsics& k    = *camera.intrinsics;
        auto              view = base("camera_view", visualization_msgs::msg::Marker::LINE_STRIP);
        view.scale.x           = 0.03;
        paint(view, colour, 0.8F);
        const auto width  = static_cast<double>(k.width);
        const auto height = static_cast<double>(k.height);
        for (const auto& [u, v] : std::array<std::pair<double, double>, 5>{
                 { { 0.0, 0.0 }, { width, 0.0 }, { width, height }, { 0.0, height }, { 0.0, 0.0 } } })
        {
            const Eigen::Vector3d ray =
                (pose->linear() * Eigen::Vector3d((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0))
                    .normalized();
            const double to_floor    = ray.z() < -1e-3 ? -pose->translation().z() / ray.z() : range;
            const Eigen::Vector3d at = pose->translation() + (std::min(to_floor, range) * ray);
            view.points.push_back(point(at.x(), at.y(), 0.03));
        }
        markers.markers.push_back(view);
    }
}

void WorldModelNode::extendTrail()
{
    const auto robot = robotPose();
    if (!robot)
    {
        return;
    }
    if (!trail_.poses.empty())
    {
        const auto& last = trail_.poses.back().pose.position;
        if (std::hypot(robot->x - last.x, robot->y - last.y) < kTrailSpacing)
        {
            return;
        }
    }
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = map_frame_;
    pose.header.stamp    = now();
    pose.pose            = poseOf(robot->x, robot->y, 0.02, robot->yaw);
    trail_.poses.push_back(pose);
    trail_.header = pose.header;
    trail_pub_->publish(trail_);
}

void WorldModelNode::requestDescriptions()
{
    if (!describe_)
    {
        return;
    }
    const double now_s       = now().seconds();
    const auto   asked_since = [&](const std::string& id) {
        const auto asked = requested_at_.find(id);
        return asked != requested_at_.end() && now_s - asked->second < describe_retry_s_;
    };

    // Rooms first: few, and a room's type steers every search in it. Only once the camera has
    // seen most of one, and only where its objects leave the type in doubt.
    std::vector<CoverageTally> tallies;
    for (std::size_t slot = 0; slot < rooms_.size(); ++slot)
    {
        const RoomState& room  = rooms_[slot];
        const auto       views = room_views_.find(room.id);
        if (views == room_views_.end() || room.type_source == "operator" ||
            room.type_source == "describer" ||
            (!room.type.empty() && room.type_confidence >= describe_rooms_below_) ||
            asked_since(room.id))
        {
            continue;
        }
        if (tallies.empty())
        {
            tallies = coverage_.tally(room_labels_, static_cast<int>(rooms_.size()));
        }
        const CoverageTally& tally = tallies[slot + 1];
        if (tally.floor == 0 ||
            static_cast<double>(tally.floor_seen) < describe_room_coverage_ * tally.floor)
        {
            continue;
        }
        canopy_msgs::msg::DescribeRequest request;
        request.subject_id = room.id;
        request.task       = canopy_msgs::msg::DescribeRequest::TASK_ROOM;
        for (const std::vector<std::uint8_t>& jpeg : views->second)
        {
            sensor_msgs::msg::CompressedImage image;
            image.format = "jpeg";
            image.data   = jpeg;
            request.images.push_back(std::move(image));
        }
        std::map<std::string, int> counts;
        for (const MappedObject& object : objects_.objects())
        {
            if (object.state == ObjectState::kActive && objects_.confirmed(object) &&
                roomLabelAt(object.box_centre.x(), object.box_centre.y()) ==
                    static_cast<int>(slot) + 1)
            {
                ++counts[object.label()];
            }
        }
        for (const auto& [label, count] : counts)
        {
            request.labels.push_back(label);
            request.votes.push_back(static_cast<float>(count));
        }
        describe_pub_->publish(request);
        requested_at_[room.id] = now_s;
        return;  // One at a time: the describer is rate limited anyway.
    }

    for (const MappedObject& object : objects_.objects())
    {
        const std::string id = objectId(object.id);
        if (object.state != ObjectState::kActive || object.observations < describe_after_ ||
            described_.contains(object.id) || !crops_.contains(object.id))
        {
            continue;
        }
        if (asked_since(id))
        {
            continue;
        }
        canopy_msgs::msg::DescribeRequest request;
        request.subject_id = id;
        request.task       = canopy_msgs::msg::DescribeRequest::TASK_OBJECT;
        sensor_msgs::msg::CompressedImage image;
        image.format = "jpeg";
        image.data   = crops_.at(object.id);
        request.images.push_back(std::move(image));
        for (const auto& [label, weight] : object.votes)
        {
            request.labels.push_back(label);
            request.votes.push_back(weight);
        }
        describe_pub_->publish(request);
        requested_at_[id] = now_s;
        return;  // One at a time: the describer is rate limited anyway.
    }
}

}  // namespace canopy
