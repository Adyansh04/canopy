/**
 * @file test_room_by_room.cpp
 * @brief The room_by_room strategy on the two rooms and their corridor: each room entered once,
 *        its viewpoints together, and the whole seen.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/registry/params.hpp"
#include "canopy/rooms/room_model.hpp"
#include "canopy/strategies/exploration_strategy.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

/// Stands at @p viewpoint and integrates a frame per heading; the pose the robot ends in.
Pose2D
look(const World& world, const Camera& camera, CoverageMap& coverage, const Viewpoint& viewpoint)
{
    for (const double heading : viewpoint.headings)
    {
        const Eigen::Isometry3d  pose  = camera.pose(viewpoint.x, viewpoint.y, heading);
        const std::vector<float> depth = camera.render(world, pose);
        coverage.integrate(
            { depth.data(),
              camera.intrinsics.width,
              camera.intrinsics.height,
              static_cast<std::size_t>(camera.intrinsics.width) },
            camera.intrinsics,
            pose);
    }
    return { viewpoint.x, viewpoint.y, viewpoint.headings.back() };
}

/// What a run of one strategy to done did: each viewpoint's room, and the time it predicted.
struct Exploration
{
    std::vector<std::string> rooms;
    double                   predicted_s = 0.0;
    PlanStatus               status      = PlanStatus::kViewpoint;

    /// How many times a room left was entered again.
    [[nodiscard]] int returns() const
    {
        std::vector<std::string> order;
        int                      count = 0;
        for (const std::string& room : rooms)
        {
            if (!order.empty() && order.back() == room)
            {
                continue;
            }
            count += std::ranges::count(order, room) > 0 ? 1 : 0;
            order.push_back(room);
        }
        return count;
    }
};

Exploration explore(const World& world, const std::string& type, Pose2D robot, int limit)
{
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    auto rooms = std::make_shared<RoomModel>();
    rooms->resegment(world.cells, world.geometry, {});
    WorldSnapshot snapshot;
    snapshot.geometry = world.geometry;
    snapshot.cells    = world.cells;
    snapshot.plan     = world.cells;
    snapshot.rooms    = rooms;
    ViewpointPlanner planner({}, camera.model);
    StrategyRegistry registry;
    registerBuiltinStrategies(registry);
    const auto  strategy = registry.make(type, Params("strategy." + type, {}));
    Exploration run;
    for (int step = 0; step < limit; ++step)
    {
        PlanningContext    context{ .world       = &snapshot,
                                    .robot       = robot,
                                    .planner     = &planner,
                                    .coverage    = &coverage,
                                    .second_look = std::nullopt,
                                    .floor_known = world.cells == kFree,
                                    .target      = {},
                                    .room_id     = {} };
        const StrategyPlan planned = strategy->next(context);
        run.status                 = planned.plan.status;
        if (run.status != PlanStatus::kViewpoint)
        {
            break;
        }
        const Viewpoint& view = planned.plan.viewpoint;
        const Room*      room = rooms->byLabel(rooms->labelAt(view.x, view.y));
        run.rooms.push_back(room != nullptr ? room->id : std::string("-"));
        run.predicted_s += view.cost;
        robot = look(world, camera, coverage, view);
        planner.report(coverage, view.id, true);
    }
    return run;
}

TEST(RoomByRoom, IsNoSlowerThanTwoPassOnTheApartment)
{
    const cv::Mat image =
        cv::imread(std::string(CANOPY_TEST_MAPS) + "/apartment.pgm", cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(image.empty());
    cv::Mat flipped;
    cv::flip(image, flipped, 0);
    World world;
    world.heights = cv::Mat(flipped.size(), CV_32F, cv::Scalar(kWallHeight));
    world.heights.setTo(0.0F, flipped >= 250);
    world.finish();
    cv::Mat distance;
    cv::distanceTransform(world.cells == kFree, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    cv::Point open;
    cv::minMaxLoc(distance, nullptr, nullptr, nullptr, &open);
    const Pose2D      start{ world.geometry.centreX(open.x), world.geometry.centreY(open.y), 0.0 };
    const Exploration two_pass     = explore(world, "two_pass", start, 200);
    const Exploration room_by_room = explore(world, "room_by_room", start, 200);
    std::printf(
        "two_pass: %zu viewpoints, %.0f s predicted, %d room returns; room_by_room: %zu, %.0f s, "
        "%d\n",
        two_pass.rooms.size(),
        two_pass.predicted_s,
        two_pass.returns(),
        room_by_room.rooms.size(),
        room_by_room.predicted_s,
        room_by_room.returns());
    RecordProperty("two_pass_s", static_cast<int>(two_pass.predicted_s));
    RecordProperty("room_by_room_s", static_cast<int>(room_by_room.predicted_s));
    EXPECT_EQ(two_pass.status, PlanStatus::kDone);
    EXPECT_EQ(room_by_room.status, PlanStatus::kDone);
    EXPECT_EQ(room_by_room.returns(), 0);
    EXPECT_LE(room_by_room.predicted_s, 1.1 * two_pass.predicted_s);
}

TEST(RoomByRoom, EntersEachRoomOnceAndSeesThemAll)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    auto rooms = std::make_shared<RoomModel>();
    rooms->resegment(world.cells, world.geometry, {});
    ASSERT_GE(rooms->rooms().size(), 2U);
    WorldSnapshot snapshot;
    snapshot.geometry = world.geometry;
    snapshot.cells    = world.cells;
    snapshot.plan     = world.cells;
    snapshot.rooms    = rooms;
    ViewpointPlanner planner({}, camera.model);

    StrategyRegistry registry;
    registerBuiltinStrategies(registry);
    const auto strategy = registry.make("room_by_room", Params("strategy.room_by_room", {}));

    Pose2D                   robot{ 1.0, 0.9, 0.0 };
    std::vector<std::string> visited;  // The room of each viewpoint, in order.
    PlanStatus               status = PlanStatus::kViewpoint;
    for (int step = 0; step < 80 && status == PlanStatus::kViewpoint; ++step)
    {
        PlanningContext    context{ .world       = &snapshot,
                                    .robot       = robot,
                                    .planner     = &planner,
                                    .coverage    = &coverage,
                                    .second_look = std::nullopt,
                                    .floor_known = world.cells == kFree,
                                    .target      = {},
                                    .room_id     = {} };
        const StrategyPlan planned = strategy->next(context);
        status                     = planned.plan.status;
        if (status != PlanStatus::kViewpoint)
        {
            break;
        }
        const Viewpoint& view = planned.plan.viewpoint;
        const Room*      room = rooms->byLabel(rooms->labelAt(view.x, view.y));
        visited.push_back(room != nullptr ? room->id : std::string("-"));
        robot = look(world, camera, coverage, view);
        planner.report(coverage, view.id, true);
    }
    EXPECT_EQ(status, PlanStatus::kDone);
    // No room comes back once left.
    std::vector<std::string> order;
    for (const std::string& room : visited)
    {
        if (order.empty() || order.back() != room)
        {
            EXPECT_THAT(order, ::testing::Not(::testing::Contains(room)))
                << "room " << room << " entered again; order " << ::testing::PrintToString(visited);
            order.push_back(room);
        }
    }
    const Totals result = totals(coverage);
    EXPECT_GE(result.floor_share, 0.95);
    EXPECT_GE(result.face_share, 0.90);
}

}  // namespace
}  // namespace canopy
