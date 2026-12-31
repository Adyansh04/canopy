/**
 * @file bench_planning.cpp
 * @brief Timings of canopy's map work and planning on the example apartment: room segmentation,
 * floor-plan completion, frontiers, coverage plans, and five viewpoints from each of four
 * built-in strategies.
 *
 * Built with `-DCANOPY_BENCHMARKS=ON`, run as `build/canopy/bench_canopy`; not a test.
 */

#include <benchmark/benchmark.h>

#include <Eigen/Geometry>
#include <memory>
#include <string>

#include "bench_fixtures.hpp"
#include "canopy/map/coverage_map.hpp"
#include "canopy/map/grid.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/registry/params.hpp"
#include "canopy/rooms/room_model.hpp"
#include "canopy/rooms/room_segmentation.hpp"
#include "canopy/strategies/exploration_strategy.hpp"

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

/// Five viewpoints in a row from one built-in strategy on the unseen apartment, each reported
/// reached where it stood: the planner's work as each strategy asks for it.
void planFiveViewpoints(benchmark::State& state, const std::string& type)
{
    const cv::Mat         cells    = apartment();
    const GridGeometry    geometry = geometryOf(cells);
    const Eigen::Vector2d spot     = openestSpot(cells, geometry);
    auto                  rooms    = std::make_shared<RoomModel>();
    rooms->resegment(cells, geometry, {});
    WorldSnapshot snapshot;
    snapshot.geometry                   = geometry;
    snapshot.cells                      = cells;
    snapshot.plan                       = cells;
    snapshot.rooms                      = rooms;
    const cv::Mat           floor_known = cells == kFree;
    const RoomTypeTable     types;
    const SearchParams      search;
    const ApproachParams    approach;
    const ExpectationParams expectation;
    StrategyRegistry        registry;
    registerBuiltinStrategies(registry);
    for (auto _ : state)
    {
        state.PauseTiming();
        CoverageMap coverage;
        coverage.setMap(cells, geometry);
        ViewpointPlanner planner({}, CameraModel{});
        const auto       strategy = registry.make(type, Params("strategy." + type, {}));
        Pose2D           robot{ spot.x(), spot.y(), 0.0 };
        state.ResumeTiming();
        for (int step = 0; step < 5; ++step)
        {
            PlanningContext    context{ .world       = &snapshot,
                                        .robot       = robot,
                                        .planner     = &planner,
                                        .coverage    = &coverage,
                                        .second_look = std::nullopt,
                                        .floor_known = floor_known,
                                        .target      = "mug",
                                        .room_id     = {},
                                        .now_s       = 0.0,
                                        .room_types  = &types,
                                        .search      = &search,
                                        .approach    = &approach,
                                        .expectation = &expectation };
            const StrategyPlan planned = strategy->next(context);
            if (planned.plan.status != PlanStatus::kViewpoint)
            {
                break;
            }
            const Viewpoint& view = planned.plan.viewpoint;
            planner.report(coverage, view.id, true);
            robot = { view.x, view.y, view.headings.back() };
        }
    }
}
BENCHMARK_CAPTURE(planFiveViewpoints, room_by_room, std::string("room_by_room"))
    ->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(planFiveViewpoints, two_pass, std::string("two_pass"))
    ->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(planFiveViewpoints, coverage, std::string("coverage"))
    ->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(planFiveViewpoints, target_search, std::string("target_search"))
    ->Unit(benchmark::kMillisecond);

}  // namespace
}  // namespace canopy::bench
