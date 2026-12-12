/**
 * @file structure.cpp
 * @brief The LiDAR's walls, the floor plan they close, and the furniture on it.
 */

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "canopy/node/world_model_node.hpp"

namespace canopy
{

void WorldModelNode::integrateScan(const ScanView& scan)
{
    for (const Eigen::Vector3f& point : scan.points)
    {
        walls_.addReturn(scan.origin, point);
    }
    if (walls_.ready())
    {
        RCLCPP_INFO_ONCE(get_logger(), "walls seen by the LiDAR: rooms are segmented on them now");
    }
}

bool WorldModelNode::structureReady() const { return structure_enabled_ && walls_.ready(); }

cv::Mat WorldModelNode::structureCells() const
{
    if (!structureReady())
    {
        return cells_;
    }
    // A wall's returns scatter a cell or two either side of the line the scan map drew. Only
    // cells the LiDAR has looked across at wall height are cleared: an unseen wall stays a wall.
    const cv::Mat walls = walls_.walls(std::max(1, geometry_.cellsFor(structure_dilate_)));
    cv::Mat       rooms = cells_.clone();
    rooms.setTo(kFree, (cells_ == kOccupied) & (walls == 0) & (walls_.cleared() != 0));
    // Furniture the band never looked across, and the unseen inside of all of it, still stands
    // there: gone too, unless it touches a wall.
    return clearFreestanding(rooms, walls_.walls(1));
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
    cv::Mat   furniture = (plan == kOccupied) & (walls_.walls(1) == 0);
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
                                  walls_.walls(0),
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
    const auto fitted = fitted_->find(object.id);
    return fitted != fitted_->end() ? fitted->second : object.box();
}

}  // namespace canopy
