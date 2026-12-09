/**
 * @file bench_core.cpp
 * @brief Timings of canopy's per-second map work and per-frame updates, on the example apartment
 * map and an 848 x 480 depth frame of its floor.
 *
 * Built with `-DCANOPY_BENCHMARKS=ON`, run as `build/canopy/bench_canopy`; not a test.
 */

#include <benchmark/benchmark.h>

#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/map/grid.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/rooms/room_segmentation.hpp"

namespace canopy
{
namespace
{

constexpr double kResolution = 0.05;  // m, as the maps were saved.

/// The apartment's scan map as Cell values, row 0 at the map's bottom edge.
cv::Mat apartment()
{
    const cv::Mat image =
        cv::imread(std::string(CANOPY_BENCH_MAPS) + "/apartment.pgm", cv::IMREAD_GRAYSCALE);
    cv::Mat cells(image.size(), CV_8UC1, cv::Scalar(kUnknown));
    cells.setTo(kFree, image >= 250);
    cells.setTo(kOccupied, image <= 50);
    cv::flip(cells, cells, 0);
    return cells;
}

GridGeometry geometryOf(const cv::Mat& cells)
{
    return { kResolution, 0.0, 0.0, cells.cols, cells.rows };
}

/// The free cell farthest from anything else: a spot in the middle of the largest room, m.
Eigen::Vector2d openestSpot(const cv::Mat& cells, const GridGeometry& geometry)
{
    cv::Mat distance;
    cv::distanceTransform(cells == kFree, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    cv::Point best;
    cv::minMaxLoc(distance, nullptr, nullptr, nullptr, &best);
    return { geometry.origin_x + ((best.x + 0.5) * geometry.resolution),
             geometry.origin_y + ((best.y + 0.5) * geometry.resolution) };
}

/// A head camera 1.21 m up, pitched 47.6 degrees down, looking along +x from @p at.
struct FloorView
{
    Intrinsics         intrinsics{ 433.0, 433.0, 424.0, 240.0, 848, 480 };
    Eigen::Isometry3d  pose = Eigen::Isometry3d::Identity();
    std::vector<float> depth;

    explicit FloorView(const Eigen::Vector2d& at)
    {
        const double          pitch = 0.8307767;
        const Eigen::Vector3d forward(std::cos(pitch), 0.0, -std::sin(pitch));
        const Eigen::Vector3d right(0.0, -1.0, 0.0);
        pose.linear().col(0) = right;
        pose.linear().col(1) = forward.cross(right);
        pose.linear().col(2) = forward;
        pose.translation()   = Eigen::Vector3d(at.x(), at.y(), 1.21);
        depth.assign(
            static_cast<std::size_t>(intrinsics.width) * intrinsics.height,
            std::numeric_limits<float>::quiet_NaN());
        for (int v = 0; v < intrinsics.height; ++v)
        {
            for (int u = 0; u < intrinsics.width; ++u)
            {
                const Eigen::Vector3d ray(
                    (u - intrinsics.cx) / intrinsics.fx,
                    (v - intrinsics.cy) / intrinsics.fy,
                    1.0);
                const double down = (pose.linear() * ray).z();
                // Depth along the optical axis to the floor; above the horizon nothing returns.
                if (down < -1e-3)
                {
                    depth[(static_cast<std::size_t>(v) * intrinsics.width) + u] =
                        static_cast<float>(pose.translation().z() / -down);
                }
            }
        }
    }

    [[nodiscard]] DepthImage image() const
    {
        return { depth.data(),
                 intrinsics.width,
                 intrinsics.height,
                 static_cast<std::size_t>(intrinsics.width) };
    }
};

void segmentTheApartment(benchmark::State& state)
{
    const cv::Mat      cells    = apartment();
    const GridGeometry geometry = geometryOf(cells);
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(segmentRooms(cells, geometry, {}));
    }
}
BENCHMARK(segmentTheApartment)->Unit(benchmark::kMillisecond);

void completeTheApartment(benchmark::State& state)
{
    const cv::Mat      cells    = apartment();
    const GridGeometry geometry = geometryOf(cells);
    const cv::Mat      walls    = cells == kOccupied;
    const double       yaw      = dominantAxis(cells);
    // canopy.yaml's floor_plan limits: 2.5 m, 1.2 m, 0.3 m and 0.3 m.
    const PlanGaps limits{ geometry.cellsFor(2.5),
                           geometry.cellsFor(1.2),
                           geometry.cellsFor(0.3),
                           geometry.cellsFor(0.3) };
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(completeMap(cells, walls, yaw, limits));
    }
}
BENCHMARK(completeTheApartment)->Unit(benchmark::kMillisecond);

void creditADepthFrame(benchmark::State& state)
{
    const cv::Mat      cells    = apartment();
    const GridGeometry geometry = geometryOf(cells);
    const FloorView    view(openestSpot(cells, geometry));
    CoverageMap        coverage;
    coverage.setMap(cells, geometry);
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(coverage.integrate(view.image(), view.intrinsics, view.pose));
    }
}
BENCHMARK(creditADepthFrame)->Unit(benchmark::kMillisecond);

/// Eight 96 x 72 px masks across the frame, as a detector returns for a cluttered view.
void fuseAFramesMasks(benchmark::State& state)
{
    const cv::Mat                   cells = apartment();
    const FloorView                 view(openestSpot(cells, geometryOf(cells)));
    const std::vector<std::uint8_t> filled(96 * 72, 255);
    std::vector<MaskInput>          masks;
    for (int i = 0; i < 8; ++i)
    {
        masks.push_back({ .label  = "box",
                          .score  = 0.8F,
                          .x      = 40 + (i % 4) * 200,
                          .y      = 260 + (i / 4) * 100,
                          .width  = 96,
                          .height = 72,
                          .mask   = filled.data() });
    }
    const FrameInput frame{ .stamp           = 1.0,
                            .depth           = view.image(),
                            .intrinsics      = view.intrinsics,
                            .map_from_camera = view.pose };
    for (auto _ : state)
    {
        state.PauseTiming();
        ObjectMap map;
        state.ResumeTiming();
        benchmark::DoNotOptimize(map.integrate(masks, frame));
    }
}
BENCHMARK(fuseAFramesMasks)->Unit(benchmark::kMillisecond);

/// The first coverage plan of an unseen apartment, from its most open spot: the heaviest call
/// the planner answers.
void planTheApartmentsCoverage(benchmark::State& state)
{
    const cv::Mat         cells    = apartment();
    const GridGeometry    geometry = geometryOf(cells);
    const Segmentation    rooms    = segmentRooms(cells, geometry, {});
    const Eigen::Vector2d spot     = openestSpot(cells, geometry);
    const Pose2D          robot{ spot.x(), spot.y(), 0.0 };
    for (auto _ : state)
    {
        state.PauseTiming();
        CoverageMap coverage;
        coverage.setMap(cells, geometry);
        ViewpointPlanner planner({}, CameraModel{});
        state.ResumeTiming();
        benchmark::DoNotOptimize(planner.nextCoverage(coverage, rooms.labels, robot));
    }
}
BENCHMARK(planTheApartmentsCoverage)->Unit(benchmark::kMillisecond);

/// The next frontier with the apartment's east half still unknown.
void findAFrontier(benchmark::State& state)
{
    cv::Mat            cells    = apartment();
    const GridGeometry geometry = geometryOf(cells);
    cells(cv::Rect(cells.cols / 2, 0, cells.cols - (cells.cols / 2), cells.rows)).setTo(kUnknown);
    const Eigen::Vector2d spot = openestSpot(cells, geometry);
    const Pose2D          robot{ spot.x(), spot.y(), 0.0 };
    for (auto _ : state)
    {
        state.PauseTiming();
        ViewpointPlanner planner({}, CameraModel{});
        state.ResumeTiming();
        benchmark::DoNotOptimize(planner.nextFrontier(cells, geometry, robot));
    }
}
BENCHMARK(findAFrontier)->Unit(benchmark::kMillisecond);

}  // namespace
}  // namespace canopy

BENCHMARK_MAIN();
