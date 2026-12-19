/**
 * @file scan_view.cpp
 * @brief The `scan_view` source: a LiDAR's clouds, for the wall band and the free space they show.
 */

#include <memory>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <string>

#include "canopy/node/sources/detail/builtin_sources.hpp"

namespace canopy::detail
{
namespace
{

/**
 * Parameters (`source.<name>.`): `topic` (`cloud`). One cloud is held until its transform
 * exists: walls do not move, so the sweeps that arrive meanwhile are dropped at no cost.
 */
class ScanViewSource : public SourceAdapter
{
public:
    explicit ScanViewSource(const Params& params)
      : topic_(params.get<std::string>("topic", "cloud"))
    {}

    void configure(rclcpp_lifecycle::LifecycleNode& node, const SourceConfig& config) override
    {
        config_       = config;
        subscription_ = node.create_subscription<sensor_msgs::msg::PointCloud2>(
            topic_,
            rclcpp::QoS(rclcpp::KeepLast(2)).best_effort().durability_volatile(),
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) {
                if (pending_ == nullptr)
                {
                    pending_ = std::move(cloud);
                }
            });
    }

    void drain(ObservationBatch& batch, const TfView& tf, double horizon) override
    {
        if (pending_ == nullptr || seconds(pending_->header.stamp) > horizon)
        {
            return;
        }
        // Taken first: a cloud that cannot be read is dropped, not retried on every step.
        const auto cloud = std::move(pending_);
        pending_         = nullptr;
        const auto pose  = tf.mapFrom(cloud->header.frame_id, cloud->header.stamp);
        if (!pose)
        {
            return;
        }
        batch.add(SourceView{ ScanView{ .source = config_.id,
                                        .stamp  = seconds(cloud->header.stamp),
                                        .points = mapPoints(*cloud, *pose, batch),
                                        .origin = pose->translation().cast<float>() } });
    }

    void skip(double horizon) override
    {
        if (pending_ != nullptr && seconds(pending_->header.stamp) <= horizon)
        {
            pending_ = nullptr;
        }
    }

private:
    std::string                                                    topic_;
    SourceConfig                                                   config_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr subscription_;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr                  pending_;
};

}  // namespace

std::unique_ptr<SourceAdapter> makeScanView(const Params& params)
{
    return std::make_unique<ScanViewSource>(params);
}

}  // namespace canopy::detail
