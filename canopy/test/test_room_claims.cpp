/**
 * @file test_room_claims.cpp
 * @brief Rooms claimed by robots: held until given up or run out, and two robots exploring the
 *        two rooms and their corridor room by room without ever working in one room together.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/objects/object_search.hpp"
#include "canopy/planning/approach_pose.hpp"
#include "canopy/registry/params.hpp"
#include "canopy/rooms/room_model.hpp"
#include "canopy/rooms/room_typing.hpp"
#include "canopy/strategies/exploration_strategy.hpp"
#include "canopy/strategies/room_claims.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

TEST(RoomClaims, HoldARoomForOneRobotUntilGivenUpOrRunOut)
{
    RoomClaims claims(10.0);
    EXPECT_TRUE(claims.claim("R1", "a", 0.0));
    EXPECT_FALSE(claims.claim("R1", "b", 1.0));
    EXPECT_EQ(claims.holder("R1", 1.0), "a");
    EXPECT_TRUE(claims.openTo("R1", "a", 1.0));
    EXPECT_FALSE(claims.openTo("R1", "b", 1.0));
    EXPECT_TRUE(claims.claim("R1", "a", 5.0));  // Renewed: now held to 15 s.
    EXPECT_FALSE(claims.openTo("R1", "b", 12.0));
    EXPECT_TRUE(claims.openTo("R1", "b", 15.5));  // Run out.
    claims.release("R1", "b");                    // Not b's to give up.
    EXPECT_EQ(claims.holder("R1", 14.0), "a");
    claims.release("R1", "a");
    EXPECT_TRUE(claims.holder("R1", 14.0).empty());
    EXPECT_TRUE(claims.claim("R1", "b", 14.0));
}

/// Stands at @p view and integrates a frame per heading; the pose the robot ends in.
Pose2D look(const World& world, const Camera& camera, CoverageMap& coverage, const Viewpoint& view)
{
    for (const double heading : view.headings)
    {
        const Eigen::Isometry3d  pose  = camera.pose(view.x, view.y, heading);
        const std::vector<float> depth = camera.render(world, pose);
        coverage.integrate(
            { depth.data(),
              camera.intrinsics.width,
              camera.intrinsics.height,
              static_cast<std::size_t>(camera.intrinsics.width) },
            camera.intrinsics,
            pose);
    }
    return { view.x, view.y, view.headings.back() };
}

TEST(RoomClaims, KeepTwoRobotsExploringRoomByRoomOutOfEachOthersRooms)
{
    const World   world = twoRoomsAndACorridor();
    const Camera  camera;
    CoverageMap   coverage;
    auto          rooms = std::make_shared<RoomModel>();
    WorldSnapshot snapshot;
    coverage.setMap(world.cells, world.geometry);
    rooms->resegment(world.cells, world.geometry, {});
    snapshot.geometry = world.geometry;
    snapshot.cells    = world.cells;
    snapshot.plan     = world.cells;
    snapshot.rooms    = rooms;
    ViewpointPlanner        planner({}, camera.model);
    const RoomTypeTable     types;
    const SearchParams      search;
    const ApproachParams    approach;
    const ExpectationParams expectation;
    RoomClaims              claims(120.0);
    StrategyRegistry        registry;
    registerBuiltinStrategies(registry);
    struct Robot
    {
        std::string                          id;
        Pose2D                               pose;
        std::unique_ptr<ExplorationStrategy> strategy;
        bool                                 done = false;
    };
    // One in each room, as two robots let in by the two doors would stand.
    std::vector<Robot> robots;
    robots.push_back({ "a", { 2.5, 3.0, 0.0 }, registry.make("room_by_room", Params("s", {})) });
    robots.push_back({ "b", { 7.5, 3.0, 0.0 }, registry.make("room_by_room", Params("s", {})) });
    // Each robot's steps in each room: when it first and last planned there.
    std::map<std::pair<std::string, std::string>, std::pair<int, int>> worked;
    const auto room_at = [&](double x, double y) {
        const Room* room = rooms->byLabel(rooms->labelAt(x, y));
        return room != nullptr ? room->id : std::string("-");
    };
    for (int step = 0; step < 120 && !(robots[0].done && robots[1].done); ++step)
    {
        Robot& robot = robots[static_cast<std::size_t>(step % 2)];
        if (robot.done)
        {
            continue;
        }
        PlanningContext    context{ .world       = &snapshot,
                                    .robot       = robot.pose,
                                    .planner     = &planner,
                                    .coverage    = &coverage,
                                    .second_look = std::nullopt,
                                    .floor_known = world.cells == kFree,
                                    .target      = {},
                                    .room_id     = {},
                                    .now_s       = step * 10.0,
                                    .room_types  = &types,
                                    .search      = &search,
                                    .approach    = &approach,
                                    .expectation = &expectation,
                                    .robot_id    = robot.id,
                                    .claims      = &claims };
        const StrategyPlan planned = robot.strategy->next(context);
        if (planned.plan.status != PlanStatus::kViewpoint)
        {
            robot.done = true;
            continue;
        }
        const Viewpoint& view = planned.plan.viewpoint;
        const auto       key  = std::make_pair(robot.id, room_at(view.x, view.y));
        auto [entry, first]   = worked.try_emplace(key, step, step);
        entry->second.second  = step;
        robot.pose            = look(world, camera, coverage, view);
        planner.report(coverage, view.id, true);
    }
    EXPECT_TRUE(robots[0].done && robots[1].done);
    std::set<std::string> rooms_worked;
    for (const auto& [key, span] : worked)
    {
        rooms_worked.insert(key.second);
        const auto other = worked.find({ key.first == "a" ? "b" : "a", key.second });
        if (other != worked.end() && key.first == "a")
        {
            const bool apart =
                span.second < other->second.first || other->second.second < span.first;
            EXPECT_TRUE(apart) << "a and b both worked in " << key.second << ": steps "
                               << span.first << "-" << span.second << " and " << other->second.first
                               << "-" << other->second.second;
        }
    }
    EXPECT_EQ(rooms_worked.size(), rooms->rooms().size());  // Between them, every room.
    const auto tally = coverage.tally(rooms->labels(), static_cast<int>(rooms->rooms().size()));
    for (const Room& room : rooms->rooms())
    {
        const CoverageTally& seen = tally[static_cast<std::size_t>(room.region.label)];
        EXPECT_GE(seen.floor_seen, 0.9 * seen.floor) << room.id;
    }
}

}  // namespace
}  // namespace canopy
