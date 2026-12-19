/**
 * @file detections_3d.cpp
 * @brief The `detections_3d` source: vision_msgs/Detection3DArray, boxes from 3D detectors.
 */

#include <algorithm>
#include <deque>
#include <memory>
#include <string>
#include <tf2_eigen/tf2_eigen.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>

#include "canopy/node/sources/detail/builtin_sources.hpp"
#include "canopy/observations/box_sampling.hpp"

namespace canopy::detail
{
namespace
{

/**
 * Parameters (`source.<name>.`): `topic` (`detections_3d`), `queue` (messages kept until their
 * transform exists, 10). A detection's label is its best hypothesis's class_id, and its box is
 * sampled into points.
 */
class Detections3dSource : public SourceAdapter
{
public:
    explicit Detections3dSource(const Params& params)
      : topic_(params.get<std::string>("topic", "detections_3d"))
      , queue_(static_cast<std::size_t>(std::max(1, params.get("queue", 10))))
    {}

    void configure(rclcpp_lifecycle::LifecycleNode& node, const SourceConfig& config) override
    {
        config_       = config;
        subscription_ = node.create_subscription<vision_msgs::msg::Detection3DArray>(
            topic_,
            rclcpp::QoS(rclcpp::KeepLast(queue_)).reliable(),
            [this](vision_msgs::msg::Detection3DArray::ConstSharedPtr array) {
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
            for (const auto& detection : array->detections)
            {
                add(batch, detection, *pose, seconds(array->header.stamp));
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
    add(ObservationBatch& batch, const vision_msgs::msg::Detection3D& detection,
        const Eigen::Isometry3d& map_from_sensor, double stamp) const
    {
        const auto best =
            std::ranges::max_element(detection.results, [](const auto& a, const auto& b) {
                return a.hypothesis.score < b.hypothesis.score;
            });
        if (best == detection.results.end())
        {
            return;  // Nothing named: nothing to map.
        }
        Eigen::Isometry3d box_pose;
        tf2::fromMsg(detection.bbox.center, box_pose);
        const Eigen::Isometry3d in_map = map_from_sensor * box_pose;
        const OrientedBox       box{ .centre = in_map.translation().cast<float>(),
                                     .size   = Eigen::Vector3f(
                                   static_cast<float>(detection.bbox.size.x),
                                   static_cast<float>(detection.bbox.size.y),
                                   static_cast<float>(detection.bbox.size.z)),
                                     .yaw = yawOf(Eigen::Quaterniond(in_map.rotation())) };
        if (!usableBox(box))
        {
            return;  // A NaN or a 100 m box would stall fusion sampling it.
        }
        Observation observation;
        observation.source        = config_.id;
        observation.robot         = config_.robot;
        observation.stamp         = stamp;
        observation.label         = batch.keepText(best->hypothesis.class_id);
        observation.score         = static_cast<float>(best->hypothesis.score);
        observation.box           = box;
        observation.points        = sampleBox(box, config_.voxel_m, batch);
        observation.top_seen      = true;  // A box is measured whole, its top included.
        observation.sensor_origin = map_from_sensor.translation().cast<float>();
        batch.add(observation);
    }

    std::string                                                         topic_;
    std::size_t                                                         queue_;
    SourceConfig                                                        config_;
    rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr subscription_;
    std::deque<vision_msgs::msg::Detection3DArray::ConstSharedPtr>      pending_;
};

}  // namespace

std::unique_ptr<SourceAdapter> makeDetections3d(const Params& params)
{
    return std::make_unique<Detections3dSource>(params);
}

}  // namespace canopy::detail
