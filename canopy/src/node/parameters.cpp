/**
 * @file parameters.cpp
 * @brief The node's parameters: declared, checked, and read into the models and settings.
 */

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "canopy/node/world_model_node.hpp"

namespace canopy
{

namespace
{

/// Declares @p name with @p value as its default and leaves the parameter's value in @p value.
template <typename T>
void declareInto(rclcpp_lifecycle::LifecycleNode& node, const std::string& name, T& value)
{
    if constexpr (std::is_same_v<T, int>)
    {
        value = static_cast<int>(node.declare_parameter<int>(name, value));
    }
    else
    {
        value = node.declare_parameter<T>(name, value);
    }
}

/// The coverage.* parameters: what counts as a good view of the floor, faces and surfaces.
CoverageParams coverageParams(rclcpp_lifecycle::LifecycleNode& node)
{
    CoverageParams coverage;
    declareInto(node, "coverage.min_range", coverage.min_range);
    declareInto(node, "coverage.good_range", coverage.good_range);
    declareInto(node, "coverage.max_range", coverage.max_range);
    declareInto(node, "coverage.well_seen", coverage.well_seen);
    declareInto(node, "coverage.face_redraw_reach", coverage.face_redraw_reach);
    declareInto(node, "coverage.max_age_s", coverage.max_age_s);
    declareInto(node, "coverage.pixel_stride", coverage.pixel_stride);
    declareInto(node, "coverage.floor_incidence_limit", coverage.floor_incidence_limit);
    declareInto(node, "coverage.face_incidence_limit", coverage.face_incidence_limit);
    declareInto(node, "coverage.surface_incidence_limit", coverage.surface_incidence_limit);
    return coverage;
}

/// Calls @p with for the name and value of each planner.* parameter: the robot's size and speed,
/// and how viewpoints are chosen.
template <typename With>
void eachPlannerParam(PlannerParams& planner, With&& with)
{
    with("robot_radius", planner.robot_radius);
    with("clearance_margin", planner.clearance_margin);
    with("frontier_clearance", planner.frontier_clearance);
    with("travel_margin", planner.travel_margin);
    with("candidate_spacing", planner.candidate_spacing);
    with("ray_count", planner.ray_count);
    with("heading_count", planner.heading_count);
    with("face_weight", planner.face_weight);
    with("surface_weight", planner.surface_weight);
    with("frontier_gap_close", planner.frontier_gap_close);
    with("blacklist_radius", planner.blacklist_radius);
    with("max_headings", planner.max_headings);
    with("min_heading_gain", planner.min_heading_gain);
    with("min_viewpoint_gain", planner.min_viewpoint_gain);
    with("min_viewpoint_rate", planner.min_viewpoint_rate);
    with("room_floor_goal", planner.room_floor_goal);
    with("room_face_goal", planner.room_face_goal);
    with("tour_size", planner.tour_size);
    with("pocket_min_area", planner.pocket_min_area);
    with("pocket_look_range", planner.pocket_look_range);
    with("pocket_min_edge", planner.pocket_min_edge);
    with("travel_speed", planner.travel_speed);
    with("turn_speed", planner.turn_speed);
    with("dwell_time", planner.dwell_time);
    with("goal_overhead", planner.goal_overhead);
    with("room_switch_factor", planner.room_switch_factor);
    with("max_candidates", planner.max_candidates);
    with("min_frontier_size", planner.min_frontier_size);
    with("frontier_stand_back", planner.frontier_stand_back);
    with("min_frontier_unknown", planner.min_frontier_unknown);
    with("frontier_seen_radius", planner.frontier_seen_radius);
    with("frontier_stall_visits", planner.frontier_stall_visits);
    with("min_frontier_growth", planner.min_frontier_growth);
    with("way_on_unknown", planner.way_on_unknown);
    with("way_on_distance", planner.way_on_distance);
    with("max_attempts", planner.max_attempts);
    with("max_room_failures", planner.max_room_failures);
    with("max_stuck_answers", planner.max_stuck_answers);
    with("max_failures_in_a_row", planner.max_failures_in_a_row);
}

/// Calls @p with for the name and value of each approach.* parameter: how the robot stands before a
/// thing.
template <typename With>
void eachApproachParam(ApproachParams& approach, With&& with)
{
    with("standoff", approach.standoff);
    with("max_standoff", approach.max_standoff);
    with("margin", approach.margin);
    with("off_middle_weight", approach.off_middle_weight);
}

/**
 * @brief The objects.* parameters that shape the object map.
 * @throws std::invalid_argument When objects.self_box_m does not hold six values.
 */
ObjectMapParams objectMapParams(rclcpp_lifecycle::LifecycleNode& node)
{
    ObjectMapParams objects;
    declareInto(node, "objects.voxel", objects.voxel);
    declareInto(node, "objects.max_depth", objects.max_depth);
    // Six zeros (ROS parameters cannot hold an empty list) or any box without volume: no box.
    const auto self_box = node.declare_parameter<std::vector<double>>(
        "objects.self_box_m",
        std::vector<double>(6, 0.0));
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
    declareInto(node, "objects.min_score", objects.min_score);
    declareInto(node, "objects.min_match", objects.min_match);
    declareInto(node, "objects.position_tolerance", objects.position_tolerance);
    // Whether objects are still there: a belief, worn down by each label's lifetime.
    ExistenceParams& existence = objects.existence;
    declareInto(node, "objects.existence.stale_below", existence.stale_below);
    declareInto(node, "objects.existence.remove_below", existence.remove_below);
    declareInto(node, "objects.existence.staying_share", existence.staying_share);
    existence.default_mean_life_s = 3600.0 * node.declare_parameter<double>(
                                                 "objects.existence.default_mean_life_h",
                                                 existence.default_mean_life_s / 3600.0);
    existence.labels = node.declare_parameter<std::vector<std::string>>(
        "objects.existence.labels",
        std::vector<std::string>{});
    const auto lives_h = node.declare_parameter<std::vector<double>>(
        "objects.existence.mean_life_h",
        std::vector<double>{});
    if (lives_h.size() != existence.labels.size())
    {
        throw std::invalid_argument(std::format(
            "objects.existence.mean_life_h has {} values for {} labels",
            lives_h.size(),
            existence.labels.size()));
    }
    existence.mean_life_s.clear();
    for (const double life_h : lives_h)
    {
        if (!(life_h > 0.0))
        {
            throw std::invalid_argument("objects.existence.mean_life_h must all be positive");
        }
        existence.mean_life_s.push_back(3600.0 * life_h);
    }
    if (!(existence.default_mean_life_s > 0.0) || !(existence.remove_below > 0.0) ||
        !(existence.remove_below < existence.stale_below) || !(existence.stale_below < 1.0) ||
        !(existence.staying_share >= 0.0) || !(existence.staying_share < 1.0))
    {
        throw std::invalid_argument(
            "objects.existence: default_mean_life_h must be positive, 0 < remove_below < "
            "stale_below < 1, and staying_share at least 0 and below 1");
    }
    declareInto(node, "objects.merge_gap", objects.merge_gap);
    declareInto(node, "objects.support_merge_gap", objects.support_merge_gap);
    declareInto(node, "objects.top_layer_share", objects.top_layer_share);
    declareInto(node, "objects.top_clutter_height", objects.top_clutter_height);
    declareInto(node, "objects.max_merged_extent", objects.max_merged_extent);
    declareInto(node, "objects.min_observations", objects.min_observations);
    declareInto(node, "objects.move_distance", objects.move_distance);
    declareInto(node, "objects.relink_s", objects.relink_s);
    declareInto(node, "objects.held_reach_m", objects.held_reach_m);
    AlignmentParams& alignment = objects.alignment;
    declareInto(node, "objects.align.max_shift_m", alignment.max_shift_m);
    declareInto(node, "objects.align.max_turn_rad", alignment.max_turn_rad);
    declareInto(node, "objects.align.agree_m", alignment.agree_m);
    ExpectationParams& expected = objects.expectation;
    declareInto(node, "objects.expected.reach_m", expected.reach_m);
    declareInto(node, "objects.expected.belief", expected.belief);
    declareInto(node, "objects.expected.told_weight", expected.told_weight);
    declareInto(node, "objects.expected.seen_weight", expected.seen_weight);
    declareInto(node, "objects.expected.doubted", expected.doubted);
    expected.return_s =
        3600.0 *
        node.declare_parameter<double>("objects.expected.return_h", expected.return_s / 3600.0);
    declareInto(node, "objects.expected.max_places", expected.max_places);
    if (!(expected.reach_m > 0.0) || !(expected.belief > objects.existence.stale_below) ||
        !(expected.belief < 1.0) || !(expected.told_weight > 0.0) ||
        !(expected.seen_weight > 0.0) || !(expected.doubted > 0.0) || !(expected.doubted < 1.0) ||
        !(expected.return_s > 0.0) || expected.max_places < 1)
    {
        throw std::invalid_argument(
            "objects.expected: reach_m, the weights and return_h must be positive, belief between "
            "objects.existence.stale_below and 1, doubted between 0 and 1, and max_places at least "
            "1");
    }
    declareInto(node, "objects.relink_misses", objects.relink_misses);
    declareInto(node, "objects.move_margin_m", objects.move_margin_m);
    declareInto(node, "objects.move_settle_s", objects.move_settle_s);
    if (objects.move_margin_m < 0.0 || objects.move_settle_s < 0.0)
    {
        throw std::invalid_argument(
            "objects.move_margin_m and objects.move_settle_s must be at least 0");
    }
    if (objects.relink_misses < 1)
    {
        throw std::invalid_argument(
            std::format("objects.relink_misses must be at least 1, got {}", objects.relink_misses));
    }
    declareInto(node, "objects.moving_pose_error_rad", objects.moving_pose_error_rad);
    declareInto(node, "objects.still_pose_error_rad", objects.still_pose_error_rad);
    declareInto(node, "objects.view_absence_gap_s", objects.view_absence_gap_s);
    declareInto(node, "objects.scan_absence_gap_s", objects.scan_absence_gap_s);
    declareInto(node, "objects.scan_bin_rad", objects.scan_bin_rad);
    declareInto(node, "objects.max_events", objects.max_events);
    declareInto(node, "objects.confirm_s", objects.confirm_s);
    declareInto(node, "objects.sighting_gap_s", objects.sighting_gap_s);
    declareInto(node, "objects.housekeeping_period_s", objects.housekeeping_period_s);
    declareInto(node, "objects.kin_similarity", objects.kin_similarity);
    declareInto(node, "objects.support_labels", objects.support_labels);
    return objects;
}

}  // namespace

void WorldModelNode::declareParameters()
{
    declareInto(*this, "map_frame", map_frame_);
    declareInto(*this, "base_frame", base_frame_);
    declareInto(*this, "world_dir", world_dir_);
    declareInto(*this, "require_stillness", require_stillness_);
    declareInto(*this, "still_linear", still_linear_);
    declareInto(*this, "still_angular", still_angular_);
    declareInto(*this, "settle_s", settle_s_);
    declareInto(*this, "moving.max_angular_speed", moving_max_turn_rate_);
    declareInto(*this, "moving.max_tf_age_s", moving_max_tf_age_s_);
    declareInto(*this, "tf_wait_s", tf_wait_s_);
    declareInto(*this, "resegment_period_s", resegment_period_s_);
    declareInto(*this, "map_catch_up_s", map_catch_up_s_);
    if (!(map_catch_up_s_ > 0.0))
    {
        throw std::invalid_argument(
            "map_catch_up_s must be positive, got " + std::to_string(map_catch_up_s_));
    }
    declareInto(*this, "autosave_period_s", autosave_period_s_);
    declareInto(*this, "timing_period_s", timing_period_s_);
    if (!(timing_period_s_ >= 0.0))
    {
        throw std::invalid_argument(
            "timing_period_s must be 0 or more, got " + std::to_string(timing_period_s_));
    }
    for (const auto& [name, period] : { std::pair{ "integrate_period_s", &integrate_period_s_ },
                                        std::pair{ "publish_period_s", &publish_period_s_ },
                                        std::pair{ "describe_period_s", &describe_period_s_ } })
    {
        declareInto(*this, name, *period);
        if (!(*period > 0.0))
        {
            throw std::invalid_argument(
                std::string(name) + " must be positive, got " + std::to_string(*period));
        }
    }
    declareInto(*this, "describe", describe_);
    DescribeParams describing;
    declareInto(*this, "describe_after", describing.after);
    declareInto(*this, "describe_retry_s", describing.retry_s);
    declareInto(*this, "describe_min_crop", describe_min_crop_);
    declareInto(*this, "describe_room_views", describe_room_views_);
    declareInto(*this, "describe_view_max_px", describe_view_max_px_);
    if (describe_view_max_px_ <= 0)
    {
        throw std::invalid_argument(
            "describe_view_max_px must be positive, got " + std::to_string(describe_view_max_px_));
    }
    declareInto(*this, "describe_rooms_below", describing.rooms_below);
    declareInto(*this, "describe_room_coverage", describing.room_coverage);
    describe_scheduler_ = DescribeScheduler(describing);
    declareInto(*this, "search.embedding_floor", search_.embedding_floor);
    declareInto(*this, "search.embedding_span", search_.embedding_span);
    declareInto(*this, "search.found_score", search_.found_score);
    search_.everything_words = declare_parameter<std::vector<std::string>>(
        "search.everything_words",
        std::vector<std::string>{});
    declareInto(*this, "structure.enabled", structure_enabled_);
    declareInto(*this, "structure.dilate", structure_dilate_);
    WallParams walls;
    declareInto(*this, "structure.min_z", walls.min_z);
    declareInto(*this, "structure.max_z", walls.max_z);
    declareInto(*this, "structure.min_hits", walls.min_hits);
    declareInto(*this, "structure.min_cells", walls.min_cells);
    declareInto(*this, "structure.min_clear", walls.min_clear);
    walls_ = WallLayers(walls);

    coverage_ = CoverageMap(coverageParams(*this));
    eachPlannerParam(planner_params_, [this](const std::string& name, auto& value) {
        declareInto(*this, "planner." + name, value);
    });
    declareInto(*this, "floor_plan.max_wall_gap", max_wall_gap_);
    declareInto(*this, "floor_plan.max_furniture_depth", max_furniture_depth_);
    declareInto(*this, "floor_plan.min_wall_run", min_wall_run_);
    declareInto(*this, "floor_plan.max_wall_crack", max_wall_crack_);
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

    ObjectMapParams objects = objectMapParams(*this);
    objects.support_labels  = room_types_.withSynonyms(objects.support_labels);
    objects_                = ObjectMap(objects);
    // A moved object is looked for in its own room; read on the fusing thread only.
    objects_.setRoomLookup([this](const Eigen::Vector2d& at) {
        const Room* room = rooms_.byLabel(rooms_.labelAt(at.x(), at.y()));
        return room != nullptr ?
                   RoomAt{ .room = room->id, .space = rooms_.openSpaceAt(at.x(), at.y()) } :
                   RoomAt{};
    });
    declareInto(*this, "objects.fit_reach", map_fit_params_.reach);
    declareInto(*this, "objects.fit_max_growth", map_fit_params_.max_growth);
    declareInto(*this, "objects.fit_min_share", map_fit_params_.min_share);
    declareInto(*this, "objects.fit_max_stretch", map_fit_params_.max_stretch);
    declareInto(*this, "objects.fit_edge_bleed", map_fit_params_.edge_bleed);
    declareInto(*this, "objects.fit_wall_reach", map_fit_params_.wall_reach);
    declareInto(*this, "objects.fit_adrift_free", map_fit_params_.adrift_free);
    declareInto(*this, "objects.fit_min_adrift_share", map_fit_params_.min_adrift_share);
    declareInto(*this, "objects.fit_min_depth", min_furniture_depth_);
    declareInto(*this, "objects.second_look_reach", second_look_reach_);
    declareInto(*this, "objects.second_look_same_spot_m", second_look_limits_.same_spot_m);
    declareInto(*this, "objects.second_look_same_heading_rad", second_look_limits_.same_heading_rad);

    declareInto(*this, "cleanup.floor_top", cleanup_params_.floor_top);
    declareInto(*this, "cleanup.floor_extent", cleanup_params_.floor_extent);
    declareInto(*this, "cleanup.flat_labels", cleanup_params_.flat_labels);
    declareInto(*this, "cleanup.floor_standing", cleanup_params_.floor_standing);
    declareInto(*this, "cleanup.fragment_share", cleanup_params_.fragment_share);
    declareInto(*this, "cleanup.fragment_ratio", cleanup_params_.fragment_ratio);

    declareInto(*this, "rooms.min_persistence", segmentation_params_.min_persistence);
    declareInto(*this, "rooms.min_peak", segmentation_params_.min_peak);
    declareInto(*this, "rooms.max_doorway_width", segmentation_params_.max_doorway_width);
    declareInto(*this, "rooms.max_pinch_ratio", segmentation_params_.max_pinch_ratio);
    declareInto(*this, "rooms.min_room_area", segmentation_params_.min_room_area);
    declareInto(*this, "rooms.split", segmentation_params_.split);
    declareInto(*this, "rooms.drawn_slack", segmentation_params_.drawn_slack);
    declareInto(*this, "rooms.uses.enabled", room_uses_.enabled);
    declareInto(*this, "rooms.uses.min_gain", room_uses_.min_gain);
    declareInto(*this, "rooms.uses.min_kinds", room_uses_.min_kinds);
    declareInto(*this, "rooms.uses.min_area", room_uses_.min_area);

    eachApproachParam(approach_params_, [this](const std::string& name, auto& value) {
        declareInto(*this, "approach." + name, value);
    });

    declareInto(*this, "route_graph.margin", route_params_.margin);
    declareInto(*this, "route_graph.spacing", route_params_.spacing);
    declareInto(*this, "route_graph.reach", route_params_.reach);
    // Written so that a value that is no number is refused too.
    if (!(route_params_.margin >= 0.0) || !(route_params_.spacing > 0.0) ||
        !(route_params_.reach > route_params_.spacing))
    {
        throw std::invalid_argument(
            "route_graph.margin must be at least 0 and route_graph.reach more than "
            "route_graph.spacing, which must be positive");
    }
    std::vector<std::string> slow_types;
    std::vector<double>      slow_percent;
    declareInto(*this, "route_graph.slow_types", slow_types);
    declareInto(*this, "route_graph.slow_percent", slow_percent);
    if (slow_types.size() != slow_percent.size() ||
        std::ranges::any_of(slow_percent, [](double p) { return !(p > 0.0) || !(p <= 100.0); }))
    {
        throw std::invalid_argument(
            "route_graph.slow_types and route_graph.slow_percent must be of one length, each "
            "percentage above 0 and at most 100");
    }
    for (std::size_t n = 0; n < slow_types.size(); ++n)
    {
        route_speeds_[slow_types[n]] = slow_percent[n];
    }
    declareInto(*this, "route_graph.server", route_server_);

    declareInto(*this, "still_view_rad", still_view_rad_);
    declareInto(*this, "keyframe.min_turn_rad", keyframe_rule_.min_turn_rad);
    declareInto(*this, "keyframe.min_move_m", keyframe_rule_.min_move_m);
    declareInto(*this, "keyframe.period_s", keyframe_rule_.period_s);
    keyframe_max_ = static_cast<std::size_t>(std::max<std::int64_t>(
        1,
        declare_parameter<int>("keyframe.max", static_cast<int>(keyframe_max_))));
    declareInto(*this, "keyframe.max_age_s", keyframe_max_age_s_);
    declareInto(*this, "views.enabled", views_enabled_);
    declareInto(*this, "views.max_mb", views_max_mb_);
    declareInto(*this, "views.min_turn_rad", view_rule_.min_turn_rad);
    declareInto(*this, "views.min_move_m", view_rule_.min_move_m);
    declareInto(*this, "views.period_s", view_rule_.period_s);
    declareInto(*this, "views.segmenter", views_segmenter_);
    declareInto(*this, "views.max_searched", views_max_searched_);
    declareInto(*this, "views.timeout_s", views_timeout_s_);
    if (!(views_max_mb_ > 0.0) || views_max_searched_ < 1 || !(views_timeout_s_ > 0.0))
    {
        throw std::invalid_argument(
            "views.max_mb and views.timeout_s must be above 0 and views.max_searched at least 1");
    }

    const std::string mode  = declare_parameter<std::string>("pace.mode", "auto");
    const auto        named = paceModeNamed(mode);
    if (!named)
    {
        throw ConfigError(std::format("pace.mode is auto, explore or routine, not '{}'", mode));
    }
    pace_mode_ = *named;
    declareInto(*this, "pace.idle_s", pace_idle_s_);
    routine_rule_.min_turn_rad = keyframe_rule_.min_turn_rad;
    routine_rule_.min_move_m   = keyframe_rule_.min_move_m;
    declareInto(*this, "pace.routine.frame_gap_s", routine_rule_.min_gap_s);
    declareInto(*this, "pace.routine.view_period_s", routine_rule_.period_s);
    declareInto(*this, "pace.routine.max_rechecks", routine_rule_.max_rechecks);
    declareInto(*this, "pace.routine.source_gap_s", routine_source_gap_s_);
    declareInto(*this, "pace.routine.autosave_period_s", routine_autosave_period_s_);
    declareInto(*this, "track.gate", track_params_.gate_m);
    declareInto(*this, "track.top_speed", track_params_.top_speed);
    declareInto(*this, "track.lost_s", track_params_.lost_s);
    declareInto(*this, "track.max_depth", track_max_depth_);
    declareInto(*this, "track.answer_s", track_answer_s_);
    for (const double value : { track_params_.gate_m,
                                track_params_.top_speed,
                                track_params_.lost_s,
                                track_max_depth_,
                                track_answer_s_ })
    {
        if (!(value > 0.0))
        {
            throw ConfigError(std::format("track.*: each must be above 0, got {}", value));
        }
    }
    declareInto(*this, "passing.labels", passing_labels_);
    std::erase(passing_labels_, "");
    declareInto(*this, "passing.forget_s", passing_forget_s_);
    if (!(passing_forget_s_ > 0.0))
    {
        throw ConfigError(
            std::format("passing.forget_s must be above 0, got {}", passing_forget_s_));
    }
    passers_.emplace(track_params_, passing_forget_s_);
    declareInto(*this, "look.min_frames", look_rule_.min_frames);
    declareInto(*this, "look.max_frames", look_rule_.max_frames);
    declareInto(*this, "look.timeout_s", look_timeout_s_);
    if (look_rule_.min_frames < 1 || look_rule_.max_frames < look_rule_.min_frames)
    {
        throw ConfigError(std::format(
            "look.min_frames must be 1 or more and look.max_frames no fewer, got {} and {}",
            look_rule_.min_frames,
            look_rule_.max_frames));
    }
    // Frames closer together than an absence's gap would count as one look.
    routine_rule_.recheck_gap_s = objects_.params().view_absence_gap_s;
    look_rule_.gap_s            = objects_.params().view_absence_gap_s;

    // A site's boundary and keep-out zones as Nav2's keepout filter reads them: exploration and
    // the camera pass then plan only where the robot may go. Empty: off.
    declareInto(*this, "planning.keepout_mask_topic", keepout_topic_);
    // Each source's own values sit under source.<name>.; createSources() reads them at configure.
    source_names_ = declare_parameter<std::vector<std::string>>(
        "sources",
        std::vector<std::string>{ "camera", "lidar" });
    // Likewise each strategy under strategy.<name>.; createStrategies() makes them at configure.
    strategy_names_ = declare_parameter<std::vector<std::string>>(
        "strategies",
        std::vector<std::string>{ "room_by_room",
                                  "two_pass",
                                  "frontier",
                                  "coverage",
                                  "target_search",
                                  "reverify" });
    declareInto(*this, "default_strategy", default_strategy_);
    // Several robots: each under robot.<id>.; createRobots() reads them at configure.
    robot_names_ =
        declare_parameter<std::vector<std::string>>("robots", std::vector<std::string>{});
    self_frames_ =
        declare_parameter<std::vector<std::string>>("self_frames", std::vector<std::string>{});
    declareInto(*this, "self_margin_m", self_margin_m_);
    if (!(self_margin_m_ >= 0.0))
    {
        throw ConfigError("self_margin_m must be 0 or above");
    }
    declareInto(*this, "claim_timeout_s", claim_timeout_s_);
    if (!(claim_timeout_s_ > 0.0))
    {
        throw ConfigError("claim_timeout_s must be above 0");
    }
}

void WorldModelNode::readBody(const Params& own, RobotFeed& robot) const
{
    robot.planner = planner_params_;
    eachPlannerParam(robot.planner, [&own](const std::string& name, auto& value) {
        value = own.get("planner." + name, value);
    });
    robot.approach              = approach_params_;
    robot.approach.robot_radius = robot.planner.robot_radius;
    eachApproachParam(robot.approach, [&own](const std::string& name, auto& value) {
        value = own.get("approach." + name, value);
    });
    if (!(robot.planner.robot_radius > 0.0))
    {
        throw ConfigError(std::format("{}.planner.robot_radius must be above 0", own.scope()));
    }
}

}  // namespace canopy
