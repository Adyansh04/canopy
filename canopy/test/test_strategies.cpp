/**
 * @file test_strategies.cpp
 * @brief The built-in exploration strategies: made by name, two_pass moving on to coverage once
 *        no frontier is left, and the coverage pass taking a second look first.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <numbers>
#include <string>
#include <tuple>

#include "canopy/map/coverage_map.hpp"
#include "canopy/registry/params.hpp"
#include "canopy/rooms/room_model.hpp"
#include "canopy/strategies/exploration_strategy.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

/// A fully mapped world, its coverage and a planner: no frontier is left in it.
struct Explored
{
    World            world = twoRoomsAndACorridor();
    Camera           camera;
    CoverageMap      coverage;
    WorldSnapshot    snapshot;
    ViewpointPlanner planner{ {}, camera.model };

    Explored()
    {
        coverage.setMap(world.cells, world.geometry);
        snapshot.geometry = world.geometry;
        snapshot.cells    = world.cells;
        snapshot.plan     = world.cells;
        snapshot.rooms    = std::make_shared<const RoomModel>();
    }

    [[nodiscard]] PlanningContext context()
    {
        return { .world       = &snapshot,
                 .robot       = { 1.0, 0.9, 0.0 },
                 .planner     = &planner,
                 .coverage    = &coverage,
                 .second_look = std::nullopt,
                 .floor_known = world.cells == kFree,
                 .target      = {},
                 .room_id     = {} };
    }
};

std::unique_ptr<ExplorationStrategy> made(const std::string& type)
{
    StrategyRegistry registry;
    registerBuiltinStrategies(registry);
    return registry.make(type, Params("strategy." + type, {}));
}

TEST(Strategies, AreMadeByNameAndAnUnknownOneNamesTheKnown)
{
    StrategyRegistry registry;
    registerBuiltinStrategies(registry);
    EXPECT_THAT(
        registry.types(),
        ::testing::ElementsAre(
            "coverage",
            "frontier",
            "reverify",
            "room_by_room",
            "target_search",
            "two_pass"));
    EXPECT_TRUE(made("target_search")->needs().target);
    EXPECT_FALSE(made("frontier")->needs().cameras);
    EXPECT_TRUE(made("coverage")->needs().second_looks);
    try
    {
        std::ignore = registry.make("room_hopping", Params("strategy.mine", {}));
        FAIL() << "an unknown type was made";
    }
    catch (const ConfigError& error)
    {
        EXPECT_THAT(
            error.what(),
            ::testing::HasSubstr(
                "known: coverage, frontier, reverify, room_by_room, target_search, two_pass"));
    }
}

TEST(Strategies, TwoPassMovesOnToCoverageWhenNoFrontierIsLeft)
{
    Explored        explored;
    PlanningContext context = explored.context();
    EXPECT_EQ(made("frontier")->next(context).plan.status, PlanStatus::kDone);
    const StrategyPlan planned = made("two_pass")->next(context);
    EXPECT_EQ(planned.pass, "coverage");
    EXPECT_EQ(planned.plan.status, PlanStatus::kViewpoint) << planned.plan.reason;
}

TEST(Strategies, CoverageTakesTheSecondLookFirst)
{
    Explored        explored;
    PlanningContext context = explored.context();
    context.second_look =
        SecondLookView{ .spot = { 2.0, 3.0 }, .headings_rad = { 0.0, std::numbers::pi / 2.0 } };
    const StrategyPlan planned = made("coverage")->next(context);
    EXPECT_TRUE(planned.used_second_look);
    ASSERT_EQ(planned.plan.status, PlanStatus::kViewpoint);
    EXPECT_DOUBLE_EQ(planned.plan.viewpoint.x, 2.0);
    EXPECT_DOUBLE_EQ(planned.plan.viewpoint.y, 3.0);
    EXPECT_THAT(
        planned.plan.viewpoint.headings,
        ::testing::ElementsAre(0.0, std::numbers::pi / 2.0));
}

}  // namespace
}  // namespace canopy
