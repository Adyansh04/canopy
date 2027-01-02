/**
 * @file source_input.cpp
 * @brief The configured sources: cameras and the adapters of every other type, and their step.
 */

#include <chrono>
#include <format>
#include <map>
#include <string>
#include <utility>

#include "canopy/node/detail/tracing.hpp"
#include "canopy/node/world_model_node.hpp"

namespace canopy
{
namespace
{

/// A ROS parameter's value in canopy's own form; nullopt for a type no source reads.
std::optional<ParamValue> paramValue(const rclcpp::ParameterValue& value)
{
    switch (value.get_type())
    {
        case rclcpp::ParameterType::PARAMETER_BOOL:
            return value.get<bool>();
        case rclcpp::ParameterType::PARAMETER_INTEGER:
            return value.get<std::int64_t>();
        case rclcpp::ParameterType::PARAMETER_DOUBLE:
            return value.get<double>();
        case rclcpp::ParameterType::PARAMETER_STRING:
            return value.get<std::string>();
        case rclcpp::ParameterType::PARAMETER_BOOL_ARRAY:
            return value.get<std::vector<bool>>();
        case rclcpp::ParameterType::PARAMETER_INTEGER_ARRAY:
            return value.get<std::vector<std::int64_t>>();
        case rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY:
            return value.get<std::vector<double>>();
        case rclcpp::ParameterType::PARAMETER_STRING_ARRAY:
            return value.get<std::vector<std::string>>();
        default:
            return std::nullopt;
    }
}

}  // namespace

Params WorldModelNode::scopedParams(const std::string& scope)
{
    const std::string                 prefix = scope + ".";
    std::map<std::string, ParamValue> values;
    for (const auto& [key, value] : get_node_parameters_interface()->get_parameter_overrides())
    {
        if (key.starts_with(prefix))
        {
            if (auto converted = paramValue(value))
            {
                values.emplace(key.substr(prefix.size()), std::move(*converted));
            }
        }
    }
    return { scope, std::move(values) };
}

void WorldModelNode::createSources()
{
    source_robots_.clear();
    SourceRegistry registry;
    registerBuiltinSources(registry);
    std::vector<SensorReliability> reliabilities;
    for (std::size_t index = 0; index < source_names_.size(); ++index)
    {
        const std::string& name   = source_names_[index];
        const auto         source = static_cast<SourceId>(index);
        const Params       params = scopedParams("source." + name);
        const auto         type   = params.require<std::string>("type");
        // The robot it rides on: its base and stillness are that robot's.
        const auto robot_id = params.get<std::string>("robot", "");
        const auto robot    = robotNamed(robot_id);
        if (!robot)
        {
            throw ConfigError(std::format("source.{}: no robot '{}' among robots", name, robot_id));
        }
        source_robots_.push_back(*robot);
        // What its detections and absences are worth to the objects' beliefs, any type.
        const SensorReliability reliability{ .p_miss  = params.get("p_miss", 0.1),
                                             .p_false = params.get("p_false", 0.05) };
        const bool              valid = reliability.p_miss >= 0.0 && reliability.p_miss < 1.0 &&
                           reliability.p_false >= 0.0 && reliability.p_false < 1.0;
        if (!valid)
        {
            throw ConfigError(std::format("source.{}: p_miss and p_false must be in [0, 1)", name));
        }
        reliabilities.push_back(reliability);
        if (type == "camera_masks")
        {
            // RealSense's topic names under the source's name unless set; set by a launch.
            camera_specs_.push_back(CameraSpec{
                .name        = name,
                .source      = source,
                .robot       = *robot,
                .depth_topic = params.get<std::string>("depth_topic", name + "/depth/image_raw"),
                .info_topic  = params.get<std::string>("info_topic", name + "/depth/camera_info"),
                .color_topic = params.get<std::string>("color_topic", name + "/color/image_raw"),
                .masks_topic = params.get<std::string>("masks_topic", name + "/instance_masks"),
                .coverage    = params.get("credits_coverage", true),
                .mount_moves = params.get("mount_moves", false) });
        }
        else
        {
            auto adapter = registry.make(type, params);
            adapter->configure(
                *this,
                SourceConfig{ .name    = name,
                              .id      = source,
                              .robot   = static_cast<RobotId>(*robot),
                              .voxel_m = objects_.params().voxel });
            SourceFeed& feed = sources_.emplace_back();
            feed.adapter     = std::move(adapter);
            feed.id          = source;
            feed.robot       = *robot;
        }
        if (const auto unread = params.unread(); !unread.empty())
        {
            std::string keys;
            for (const std::string& key : unread)
            {
                keys += keys.empty() ? key : ", " + key;
            }
            throw ConfigError(
                std::format("source.{} has keys a {} source does not read: {}", name, type, keys));
        }
    }
    objects_.setReliabilities(std::move(reliabilities));
}

void WorldModelNode::askCameras(std::span<const int> missed, double stamp)
{
    for (CameraFeed& camera : cameras_)
    {
        const auto pose = missed.empty() || !camera.intrinsics ?
                              std::nullopt :
                              mapFrom(camera.frame, builtin_interfaces::msg::Time());
        if (!pose)
        {
            continue;
        }
        const Intrinsics&       k               = *camera.intrinsics;
        const Eigen::Isometry3d camera_from_map = pose->inverse();
        const bool              shows           = std::ranges::any_of(missed, [&](int id) {
            const MappedObject*   object = std::as_const(objects_).find(id);
            const Eigen::Vector3d at =
                object != nullptr ? camera_from_map * object->centroid : Eigen::Vector3d::Zero();
            const double u = (k.fx * at.x() / at.z()) + k.cx;
            const double v = (k.fy * at.y() / at.z()) + k.cy;
            return at.z() >= objects_.params().min_depth &&
                   at.z() <= objects_.params().miss_range && u >= 0.0 && u < k.width && v >= 0.0 &&
                   v < k.height;
        });
        if (shows)
        {
            camera.given.doubt(stamp, keyframeRuleOf(camera));
            camera.streamed.doubt(stamp, keyframeRuleOf(camera));
        }
    }
}

void WorldModelNode::askSources(std::span<const int> missed)
{
    for (const int id : missed)
    {
        const MappedObject* object = std::as_const(objects_).find(id);
        for (SourceFeed& source : sources_)
        {
            if (object != nullptr && object->observedBy(source.id) &&
                std::ranges::find(source.missed, id) == source.missed.end())
            {
                source.missed.push_back(id);
            }
        }
    }
}

void WorldModelNode::drainSources()
{
    if (sources_.empty())
    {
        return;
    }
    batch_.clear();
    const TfView             tf(tf_buffer_, map_frame_);
    const double             horizon = now().seconds() - tf_wait_s_;
    std::vector<SourceFeed*> read;
    for (SourceFeed& source : sources_)
    {
        // At the routine pace a source is read now and then, its newest message only, and as often
        // as one look differs from the next while it shows something nobody has settled since.
        const bool in_doubt = source.glimpsed || std::ranges::any_of(source.missed, [this](int id) {
                                  const MappedObject* object = std::as_const(objects_).find(id);
                                  return object != nullptr &&
                                         object->state != ObjectState::kRemoved &&
                                         object->existence.missedSinceDetected();
                              });
        const double gap_s =
            in_doubt ? std::min(objects_.params().view_absence_gap_s, routine_source_gap_s_) :
                       routine_source_gap_s_;
        if (paceOf(source.robot) == Pace::kRoutine && horizon - source.taken_s < gap_s)
        {
            source.adapter->skip(horizon);
            continue;
        }
        const std::size_t before = batch_.observations().size() + batch_.views().size();
        source.adapter->drain(batch_, tf, horizon);
        if (batch_.observations().size() + batch_.views().size() > before)
        {
            source.taken_s = horizon;
            read.push_back(&source);
        }
    }
    passObservations();
    bool scanned = false;
    for (SourceView& view : batch_.views())
    {
        auto* scan = std::get_if<ScanView>(&view);
        if (scan == nullptr)
        {
            continue;
        }
        // Without odometry nobody knows how it moves: its scans count as they come.
        const std::size_t robot = source_robots_[scan->source];
        scan->steady            = robots_[robot].motion.empty() || wasStill(robot, scan->stamp) ||
                       wasSteady(robot, scan->stamp);
        scanned = scanned || scan->steady;
        if (structure_enabled_)
        {
            const auto started = std::chrono::steady_clock::now();
            integrateScan(*scan);
            cloud_timing_.record(std::chrono::steady_clock::now() - started);
        }
    }
    // Scans alone show only what is gone, which needs no more than one look a gap.
    const bool scans_due =
        scanned && horizon - last_scan_fusion_ >= objects_.params().scan_absence_gap_s;
    if (batch_.observations().empty() && !scans_due)
    {
        return;
    }
    last_scan_fusion_           = scans_due ? horizon : last_scan_fusion_;
    const auto          started = std::chrono::steady_clock::now();
    const FusionOutcome fused   = objects_.integrate(batch_, horizon);
    observation_timing_.record(std::chrono::steady_clock::now() - started);
    trace::batchFused(
        "sources",
        horizon,
        static_cast<std::uint32_t>(batch_.observations().size()),
        static_cast<std::uint32_t>(fused.changed_ids.size()));
    dirty_ = true;
    for (SourceFeed* source : read)
    {
        source->missed   = fused.missed;
        source->glimpsed = fused.in_doubt > static_cast<int>(fused.missed.size());
    }
    askSources(fused.missed);
    askCameras(fused.missed, horizon);
    publishEvents(fused.events);
    for (const std::string& label : objects_.takeDropped())
    {
        RCLCPP_INFO(get_logger(), "dropped a '%s' nothing confirmed", label.c_str());
    }
    coverage_.setSurfaces(objects_.surfaces());
}

void WorldModelNode::createRobots()
{
    robots_.clear();
    planners_.clear();
    claims_.reset();
    const bool alone = robot_names_.empty();
    for (const std::string& id : alone ? std::vector<std::string>{ "" } : robot_names_)
    {
        if (!alone && (id.empty() || std::ranges::count(robot_names_, id) > 1))
        {
            throw ConfigError(std::format("robots: '{}' is empty or listed twice", id));
        }
        const Params own = alone ? Params("robot", {}) : scopedParams("robot." + id);
        const auto   of  = [&](const char* key, const std::string& single) {
            return alone ? single : own.get(key, std::format("{}/{}", id, single));
        };
        RobotFeed& robot = robots_.emplace_back(
            RobotFeed{ .id            = id,
                       .base_frame    = of("base_frame", alone ? base_frame_ : "base_footprint"),
                       .odom_topic    = of("odom_topic", "odom"),
                       .pace          = PaceKeeper(pace_mode_, pace_idle_s_),
                       .self_frames   = own.get("self_frames", self_frames_),
                       .self_margin_m = own.get("self_margin_m", self_margin_m_) });
        readBody(own, robot);
        if (const auto unread = own.unread(); !unread.empty())
        {
            throw ConfigError(
                std::format("robot.{} has a key canopy does not read: {}", id, unread.front()));
        }
        if (!(robot.self_margin_m >= 0.0))
        {
            throw ConfigError(std::format("robot.{}.self_margin_m must be 0 or above", id));
        }
    }
    if (!alone)
    {
        claims_ = std::make_unique<RoomClaims>(claim_timeout_s_);
    }

    route_params_.robot_radius = 0.0;
    for (const RobotFeed& robot : robots_)
    {
        planners_.push_back({ .planner = ViewpointPlanner(robot.planner) });
        planners_.back().planner.numberFrom(
            static_cast<std::uint32_t>(planners_.size()),
            static_cast<std::uint32_t>(robots_.size()));
        // Every robot takes the lanes: they fit the widest.
        route_params_.robot_radius =
            std::max(route_params_.robot_radius, robot.planner.robot_radius);
    }
}

std::optional<std::size_t> WorldModelNode::robotNamed(std::string_view id) const
{
    if (id.empty())
    {
        return robots_.empty() ? std::nullopt : std::optional<std::size_t>(0);
    }
    const auto found = std::ranges::find(robots_, id, &RobotFeed::id);
    return found != robots_.end() ? std::optional<std::size_t>(found - robots_.begin()) :
                                    std::nullopt;
}

std::string WorldModelNode::noRobot(std::string_view id) const
{
    std::string known;
    for (const RobotFeed& robot : robots_)
    {
        known += known.empty() ? "" : ", ";
        known += robot.id;
    }
    return std::format(
        "no robot '{}'; {}",
        id,
        known.empty() ? "robots lists none" : "known: " + known);
}

void WorldModelNode::createStrategies()
{
    StrategyRegistry registry;
    registerBuiltinStrategies(registry);
    // A strategy keeps one exploration's state, so each robot has its own.
    strategies_.clear();
    strategies_.resize(robots_.size());
    for (auto& strategies : strategies_)
    {
        for (const std::string& name : strategy_names_)
        {
            const Params params   = scopedParams("strategy." + name);
            auto         strategy = registry.make(params.get<std::string>("type", name), params);
            if (const auto unread = params.unread(); !unread.empty())
            {
                std::string keys;
                for (const std::string& key : unread)
                {
                    keys += keys.empty() ? key : ", " + key;
                }
                throw ConfigError(
                    std::format("strategy.{} has keys it does not read: {}", name, keys));
            }
            strategies[name].strategy = std::move(strategy);
        }
    }
    if (!strategies_.front().contains(default_strategy_))
    {
        throw ConfigError(
            std::format("default_strategy '{}' is not among the strategies", default_strategy_));
    }
}

}  // namespace canopy
