#ifndef CANOPY__TEST__PLANNER_WORLD_HPP_
#define CANOPY__TEST__PLANNER_WORLD_HPP_

/**
 * @file planner_world.hpp
 * @brief A synthetic world for the planner's tests: two rooms and a corridor, a ray-cast camera,
 * and coverage totals.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>

#include "canopy/map/coverage_map.hpp"
#include "canopy/map/grid.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/rooms/room_segmentation.hpp"

namespace canopy
{

inline constexpr double kResolution = 0.05;

inline constexpr double kWallHeight = 2.5;

inline int cellsOf(double metres) { return static_cast<int>(std::lround(metres / kResolution)); }

/// A floor plan with a height per cell: 0 free, the obstacle's top otherwise.
struct World
{
    cv::Mat      heights;  // CV_32F
    cv::Mat      cells;    // CV_8U Cell
    GridGeometry geometry;

    void box(double x0, double y0, double x1, double y1, float height)
    {
        cv::rectangle(
            heights,
            cv::Point(cellsOf(x0), cellsOf(y0)),
            cv::Point(cellsOf(x1) - 1, cellsOf(y1) - 1),
            cv::Scalar(height),
            cv::FILLED);
    }

    void finish()
    {
        cells = cv::Mat(heights.size(), CV_8UC1);
        for (int y = 0; y < heights.rows; ++y)
        {
            for (int x = 0; x < heights.cols; ++x)
            {
                cells.at<std::uint8_t>(y, x) = heights.at<float>(y, x) > 0.0F ? kOccupied : kFree;
            }
        }
        geometry = { kResolution, 0.0, 0.0, heights.cols, heights.rows };
    }
};

/// Two 5 x 5 m rooms over a 1.6 m corridor, a table in one of them.
inline World twoRoomsAndACorridor()
{
    World world;
    world.heights = cv::Mat(cellsOf(7.0), cellsOf(10.2), CV_32F, cv::Scalar(kWallHeight));
    world.box(0.1, 0.1, 10.1, 1.7, 0.0F);
    world.box(0.1, 1.8, 5.0, 6.9, 0.0F);
    world.box(5.1, 1.8, 10.1, 6.9, 0.0F);
    world.box(1.9, 1.7, 3.1, 1.8, 0.0F);
    world.box(6.9, 1.7, 8.1, 1.8, 0.0F);
    world.box(2.0, 4.0, 3.2, 4.8, 0.75F);  // A table.
    world.finish();
    return world;
}

/// The simulated camera: 848 x 480, 58 degrees vertical, pitched 47.6 degrees down.
struct Camera
{
    Intrinsics  intrinsics{ 433.0, 433.0, 424.0, 240.0, 848, 480 };
    CameraModel model;
    int         stride = 4;

    Camera()
    {
        model.height         = 1.21;
        model.pitch          = 0.8307767;
        model.vertical_fov   = 2.0 * std::atan(intrinsics.height / (2.0 * intrinsics.fy));
        model.horizontal_fov = 2.0 * std::atan(intrinsics.width / (2.0 * intrinsics.fx));
    }

    [[nodiscard]] Eigen::Isometry3d pose(double x, double y, double yaw) const
    {
        const Eigen::Vector3d forward(
            std::cos(model.pitch) * std::cos(yaw),
            std::cos(model.pitch) * std::sin(yaw),
            -std::sin(model.pitch));
        const Eigen::Vector3d right(std::sin(yaw), -std::cos(yaw), 0.0);
        const Eigen::Vector3d down = forward.cross(right);
        Eigen::Isometry3d     pose = Eigen::Isometry3d::Identity();
        pose.linear().col(0)       = right;
        pose.linear().col(1)       = down;
        pose.linear().col(2)       = forward;
        pose.translation()         = Eigen::Vector3d(x, y, model.height);
        return pose;
    }

    /// Marches each sampled pixel through the height field; unsampled pixels stay NaN.
    [[nodiscard]] std::vector<float> render(const World& world, const Eigen::Isometry3d& pose) const
    {
        std::vector<float> depth(
            static_cast<std::size_t>(intrinsics.width) * intrinsics.height,
            std::numeric_limits<float>::quiet_NaN());
        for (int v = stride / 2; v < intrinsics.height; v += stride)
        {
            for (int u = stride / 2; u < intrinsics.width; u += stride)
            {
                const Eigen::Vector3d in_camera(
                    (u - intrinsics.cx) / intrinsics.fx,
                    (v - intrinsics.cy) / intrinsics.fy,
                    1.0);
                const Eigen::Vector3d direction = pose.linear() * in_camera.normalized();
                for (int step = 5; step < 600; ++step)
                {
                    const double          t     = 0.01 * step;
                    const Eigen::Vector3d point = pose.translation() + (t * direction);
                    const CellIndex       cell  = world.geometry.toCell(point.x(), point.y());
                    if (!world.geometry.contains(cell))
                    {
                        break;
                    }
                    if (point.z() <= 0.0 || point.z() <= world.heights.at<float>(cell.y, cell.x))
                    {
                        depth[(static_cast<std::size_t>(v) * intrinsics.width) + u] =
                            static_cast<float>(t / in_camera.norm());
                        break;
                    }
                }
            }
        }
        return depth;
    }
};

struct Totals
{
    double floor_share;
    double face_share;
    int    unobservable;
};

inline Totals totals(const CoverageMap& coverage)
{
    int floor        = 0;
    int floor_seen   = 0;
    int face         = 0;
    int face_seen    = 0;
    int unobservable = 0;
    for (int index = 0; index < static_cast<int>(coverage.geometry().cellCount()); ++index)
    {
        if (coverage.unobservable(index))
        {
            ++unobservable;
            continue;
        }
        if (coverage.kind(index) == TargetKind::kFloor)
        {
            ++floor;
            floor_seen += static_cast<int>(coverage.wellSeen(index));
        }
        else if (coverage.kind(index) == TargetKind::kFace)
        {
            ++face;
            face_seen += static_cast<int>(coverage.wellSeen(index));
        }
    }
    return { static_cast<double>(floor_seen) / std::max(floor, 1),
             static_cast<double>(face_seen) / std::max(face, 1),
             unobservable };
}

}  // namespace canopy

#endif  // CANOPY__TEST__PLANNER_WORLD_HPP_
