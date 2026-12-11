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
    SourceRegistry registry;
    registerBuiltinSources(registry);
    std::vector<SensorReliability> reliabilities;
    for (std::size_t index = 0; index < source_names_.size(); ++index)
    {
        const std::string& name   = source_names_[index];
        const auto         source = static_cast<SourceId>(index);
        const Params       params = scopedParams("source." + name);
        const auto         type   = params.require<std::string>("type");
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
            // RealSense's topic names under the source's name unless set; remapped by a launch.
            camera_specs_.push_back(CameraSpec{
                .name        = name,
                .source      = source,
                .depth_topic = params.get<std::string>("depth_topic", name + "/depth/image_raw"),
                .info_topic  = params.get<std::string>("info_topic", name + "/depth/camera_info"),
                .color_topic = params.get<std::string>("color_topic", name + "/color/image_raw"),
                .masks_topic = params.get<std::string>("masks_topic", name + "/instance_masks"),
                .coverage    = params.get("credits_coverage", true) });
        }
        else
        {
            auto adapter = registry.make(type, params);
            adapter->configure(
                *this,
                SourceConfig{ .name    = name,
                              .id      = source,
                              .robot   = 0,
                              .voxel_m = objects_.params().voxel });
            sources_.push_back(std::move(adapter));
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

void WorldModelNode::drainSources()
{
    if (sources_.empty())
    {
        return;
    }
    batch_.clear();
    const TfView tf(tf_buffer_, map_frame_);
    const double horizon = now().seconds() - tf_wait_s_;
    for (const auto& source : sources_)
    {
        source->drain(batch_, tf, horizon);
    }
    for (const SourceView& view : batch_.views())
    {
        const auto* scan = std::get_if<ScanView>(&view);
        if (scan != nullptr && structure_enabled_)
        {
            const auto started = std::chrono::steady_clock::now();
            integrateScan(*scan);
            cloud_timing_.record(std::chrono::steady_clock::now() - started);
        }
    }
    // Scans alone show only what is gone, which needs no more than one look a gap.
    const bool scans_due =
        std::ranges::any_of(
            batch_.views(),
            [](const SourceView& view) { return std::holds_alternative<ScanView>(view); }) &&
        horizon - last_scan_fusion_ >= objects_.params().scan_absence_gap_s;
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
    publishEvents(fused.events);
    for (const std::string& label : objects_.takeDropped())
    {
        RCLCPP_INFO(get_logger(), "dropped a '%s' nothing confirmed", label.c_str());
    }
    coverage_.setSurfaces(objects_.surfaces());
}

void WorldModelNode::createStrategies()
{
    StrategyRegistry registry;
    registerBuiltinStrategies(registry);
    strategies_.clear();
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
            throw ConfigError(std::format("strategy.{} has keys it does not read: {}", name, keys));
        }
        strategies_.emplace(name, std::move(strategy));
    }
    if (!strategies_.contains(default_strategy_))
    {
        throw ConfigError(
            std::format("default_strategy '{}' is not among the strategies", default_strategy_));
    }
}

}  // namespace canopy
