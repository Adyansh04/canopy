#ifndef CANOPY__NODE__SOURCES__SOURCE_ADAPTER_HPP_
#define CANOPY__NODE__SOURCES__SOURCE_ADAPTER_HPP_

/**
 * @file source_adapter.hpp
 * @brief Sources of observations other than the cameras: what turns their ROS input into a batch.
 */

#include <Eigen/Geometry>
#include <builtin_interfaces/msg/time.hpp>
#include <optional>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <string>
#include <tf2_ros/buffer.hpp>

#include "canopy/observations/observation.hpp"
#include "canopy/registry/params.hpp"
#include "canopy/registry/registry.hpp"

namespace canopy
{

/// What every source is configured with besides its own parameters.
struct SourceConfig
{
    std::string name;            ///< As the sources parameter lists it.
    SourceId    id      = 0;     ///< Its place in that list.
    RobotId     robot   = 0;     ///< The robot it is mounted on.
    double      voxel_m = 0.04;  ///< The object map's voxel: boxes are sampled this finely, m.
};

/// Transforms into the map frame at a stamp, for sources; a lookup never waits.
class TfView
{
public:
    /// @param buffer The node's TF buffer, which outlives this view.
    TfView(const tf2_ros::Buffer& buffer, std::string map_frame);

    /// The map from @p frame at @p stamp, or nullopt when TF has no transform for it yet.
    [[nodiscard]] std::optional<Eigen::Isometry3d>
    mapFrom(const std::string& frame, const builtin_interfaces::msg::Time& stamp) const;

private:
    const tf2_ros::Buffer* buffer_;
    std::string            map_frame_;
};

/**
 * @class SourceAdapter
 * @brief Turns one configured source's ROS input into observations and views.
 * @details Its subscriptions run on the fusing thread's callback group and only queue what
 * arrives, at most a few messages; drain() moves what is old enough for TF into the step's batch.
 */
class SourceAdapter
{
public:
    SourceAdapter()                                = default;
    SourceAdapter(const SourceAdapter&)            = delete;
    SourceAdapter& operator=(const SourceAdapter&) = delete;
    SourceAdapter(SourceAdapter&&)                 = delete;
    SourceAdapter& operator=(SourceAdapter&&)      = delete;
    virtual ~SourceAdapter()                       = default;

    /// Subscribes to the source's topics; called from on_configure.
    virtual void configure(rclcpp_lifecycle::LifecycleNode& node, const SourceConfig& config) = 0;

    /**
     * @brief Moves what arrived, measured before @p horizon, into @p batch. Fusing thread only.
     *
     * @param batch   The step's batch.
     * @param tf      Transforms into the map frame.
     * @param horizon Measurements newer than this wait for their transforms, s.
     */
    virtual void drain(ObservationBatch& batch, const TfView& tf, double horizon) = 0;

    /**
     * @brief Drops what arrived, measured before @p horizon, unread. Fusing thread only.
     * @param horizon Measurements newer than this stay queued, s.
     */
    virtual void skip(double horizon) = 0;
};

using SourceRegistry = Registry<SourceAdapter>;

/**
 * @brief Adds the source types canopy has besides cameras: `observations_3d`
 *        (canopy_msgs/Observation3DArray), `detections_3d` (vision_msgs/Detection3DArray) and
 *        `scan_view` (a LiDAR's sensor_msgs/PointCloud2).
 */
void registerBuiltinSources(SourceRegistry& registry);

}  // namespace canopy

#endif  // CANOPY__NODE__SOURCES__SOURCE_ADAPTER_HPP_
