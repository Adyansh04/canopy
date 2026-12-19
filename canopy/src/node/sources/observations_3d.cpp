/**
 * @file observations_3d.cpp
 * @brief The `observations_3d` source: canopy_msgs/Observation3DArray from any 3D detector.
 */

#include <algorithm>
#include <canopy_msgs/msg/observation3_d_array.hpp>
#include <deque>
#include <memory>
#include <string>
#include <tf2_eigen/tf2_eigen.hpp>

#include "canopy/node/sources/detail/builtin_sources.hpp"
#include "canopy/observations/box_sampling.hpp"

namespace canopy::detail
{
namespace
{

/**
 * Parameters (`source.<name>.`): `topic` (`observations_3d`), `queue` (messages kept until their
 * transform exists, 10).
 */
class Observations3dSource : public SourceAdapter
{
public:
    explicit Observations3dSource(const Params& params)
      : topic_(params.get<std::string>("topic", "observations_3d"))
      , queue_(static_cast<std::size_t>(std::max(1, params.get("queue", 10))))
    {}

    void configure(rclcpp_lifecycle::LifecycleNode& node, const SourceConfig& config) override
    {
        config_ = config;
        // Reliable: every array is a detector's whole answer, and one lost is a frame unseen.
        subscription_ = node.create_subscription<canopy_msgs::msg::Observation3DArray>(
            topic_,
            rclcpp::QoS(rclcpp::KeepLast(queue_)).reliable(),
            [this](canopy_msgs::msg::Observation3DArray::ConstSharedPtr array) {
                if (pending_.size() >= queue_)
                {
                    pending_.pop_front();
                }
                pending_.push_back(std::move(array));
            });
    }

    void drain(ObservationBatch& batch, const TfView& tf, double horizon) override
    {
        while (!pending_.empty() && seconds(pending_.front()->header.stamp) <= horizon)
        {
            const auto array = std::move(pending_.front());
            pending_.pop_front();
            const auto pose = tf.mapFrom(array->header.frame_id, array->header.stamp);
            if (!pose)
            {
                continue;  // No transform for a measurement this old: it never will have one.
            }
            for (const auto& seen : array->observations)
            {
                add(batch, seen, *pose, seconds(array->header.stamp));
            }
        }
    }

    void skip(double horizon) override
    {
        while (!pending_.empty() && seconds(pending_.front()->header.stamp) <= horizon)
        {
            pending_.pop_front();
        }
    }

private:
    void
    add(ObservationBatch& batch, const canopy_msgs::msg::Observation3D& seen,
        const Eigen::Isometry3d& map_from_sensor, double stamp) const
    {
        Observation observation;
        observation.source        = config_.id;
        observation.robot         = config_.robot;
        observation.stamp         = stamp;
        observation.label         = batch.keepText(seen.label);
        observation.score         = seen.score;
        observation.sensor_origin = map_from_sensor.translation().cast<float>();
        observation.points        = mapPoints(seen.points, map_from_sensor, batch);
        if (seen.has_box)
        {
            Eigen::Isometry3d box_pose;
            tf2::fromMsg(seen.box_pose, box_pose);
            const Eigen::Isometry3d in_map = map_from_sensor * box_pose;
            observation.box = OrientedBox{ .centre = in_map.translation().cast<float>(),
                                           .size   = Eigen::Vector3f(
                                               static_cast<float>(seen.box_size.x),
                                               static_cast<float>(seen.box_size.y),
                                               static_cast<float>(seen.box_size.z)),
                                           .yaw = yawOf(Eigen::Quaterniond(in_map.rotation())) };
            if (observation.points.empty())
            {
                if (!usableBox(*observation.box))
                {
                    return;  // A NaN or a 100 m box would stall fusion sampling it.
                }
                // A box alone was measured whole, its top included.
                observation.points   = sampleBox(*observation.box, config_.voxel_m, batch);
                observation.top_seen = true;
            }
        }
        if (observation.points.empty())
        {
            return;
        }
        if (!seen.embedding.empty())
        {
            const std::span<float> embedding = batch.allocateFloats(seen.embedding.size());
            std::ranges::copy(seen.embedding, embedding.begin());
            observation.embedding = embedding;
        }
        batch.add(observation);
    }

    std::string                                                           topic_;
    std::size_t                                                           queue_;
    SourceConfig                                                          config_;
    rclcpp::Subscription<canopy_msgs::msg::Observation3DArray>::SharedPtr subscription_;
    std::deque<canopy_msgs::msg::Observation3DArray::ConstSharedPtr>      pending_;
};

}  // namespace

std::unique_ptr<SourceAdapter> makeObservations3d(const Params& params)
{
    return std::make_unique<Observations3dSource>(params);
}

}  // namespace canopy::detail
