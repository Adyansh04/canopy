/**
 * @file bench_planning.cpp
 * @brief Timings of canopy's map work and planning on the example apartment: room segmentation,
 * floor-plan completion, frontiers, and coverage plans.
 *
 * Built with `-DCANOPY_BENCHMARKS=ON`, run as `build/canopy/bench_canopy`; not a test.
 */

#include <benchmark/benchmark.h>

#include <Eigen/Geometry>

#include "bench_fixtures.hpp"
#include "canopy/map/coverage_map.hpp"
#include "canopy/map/grid.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/rooms/room_segmentation.hpp"

namespace canopy::bench
{
namespace
{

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

/// A second coverage plan from the same state: what each call after the first costs while the
/// robot is still on its way.
void replanTheApartmentsCoverage(benchmark::State& state)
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
        benchmark::DoNotOptimize(planner.nextCoverage(coverage, rooms.labels, robot));
        state.ResumeTiming();
        benchmark::DoNotOptimize(planner.nextCoverage(coverage, rooms.labels, robot));
    }
}
BENCHMARK(replanTheApartmentsCoverage)->Unit(benchmark::kMillisecond);

/// The copy of the coverage map a camera-pass plan takes on the fusion thread before handing the
/// plan to the planner's thread, after the camera has credited a frame (so its rays exist).
void copyTheApartmentsCoverage(benchmark::State& state)
{
    const cv::Mat      cells    = apartment();
    const GridGeometry geometry = geometryOf(cells);
    const FloorView    view(openestSpot(cells, geometry));
    CoverageMap        coverage;
    coverage.setMap(cells, geometry);
    coverage.integrate(view.image(), view.intrinsics, view.pose);
    for (auto _ : state)
    {
        CoverageMap copy = coverage;
        benchmark::DoNotOptimize(copy);
    }
}
BENCHMARK(copyTheApartmentsCoverage)->Unit(benchmark::kMillisecond);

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
}  // namespace canopy::bench
