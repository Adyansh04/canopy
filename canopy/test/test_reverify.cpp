/**
 * @file test_reverify.cpp
 * @brief The reverify strategy on the two rooms and their corridor: an object whose belief has
 *        sunk looked at up close, a room seen too long ago looked around, and the patrol done once
 *        everything is fresh.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/objects/object_search.hpp"
#include "canopy/planning/approach_pose.hpp"
#include "canopy/registry/params.hpp"
#include "canopy/rooms/room_model.hpp"
#include "canopy/rooms/room_typing.hpp"
#include "canopy/strategies/exploration_strategy.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

constexpr double kDay = 86400.0;  // s

/// The mapped two rooms and corridor, with a planner and the reverify strategy.
struct Patrol
{
    World                                world = twoRoomsAndACorridor();
    Camera                               camera;
    CoverageMap                          coverage;
    std::shared_ptr<RoomModel>           rooms = std::make_shared<RoomModel>();
    WorldSnapshot                        snapshot;
    ViewpointPlanner                     planner{ {}, camera.model };
    RoomTypeTable                        types;
    SearchParams                         search;
    ApproachParams                       approach;
    ExpectationParams                    expectation;
    std::unique_ptr<ExplorationStrategy> strategy;
    Pose2D                               robot{ 2.5, 3.0, 0.0 };
    double                               now_s = 3.0 * kDay;

    explicit Patrol(std::map<std::string, ParamValue> params = {})
    {
        coverage.setMap(world.cells, world.geometry);
        rooms->resegment(world.cells, world.geometry, {});
        snapshot.geometry = world.geometry;
        snapshot.cells    = world.cells;
        snapshot.plan     = world.cells;
        snapshot.rooms    = rooms;
        StrategyRegistry registry;
        registerBuiltinStrategies(registry);
        strategy = registry.make("reverify", Params("strategy.reverify", std::move(params)));
    }

    [[nodiscard]] StrategyPlan next()
    {
        PlanningContext context{ .world       = &snapshot,
                                 .robot       = robot,
                                 .planner     = &planner,
                                 .coverage    = &coverage,
                                 .second_look = std::nullopt,
                                 .floor_known = world.cells == kFree,
                                 .target      = {},
                                 .room_id     = {},
                                 .now_s       = now_s,
                                 .room_types  = &types,
                                 .search      = &search,
                                 .approach    = &approach,
                                 .expectation = &expectation };
        return strategy->next(context);
    }

    /// Looks round from spots 1.5 m apart over the box (@p x0, @p y0) to (@p x1, @p y1), at
    /// @p stamp_s.
    void seeAround(double x0, double y0, double x1, double y1, double stamp_s)
    {
        const int columns = static_cast<int>(std::floor(((x1 - x0) / 1.5) + 1e-9));
        const int rows    = static_cast<int>(std::floor(((y1 - y0) / 1.5) + 1e-9));
        for (int column = 0; column <= columns; ++column)
        {
            const double x = x0 + (1.5 * column);
            for (int row = 0; row <= rows; ++row)
            {
                const double y = y0 + (1.5 * row);
                for (int step = 0; step < 8; ++step)
                {
                    const Eigen::Isometry3d pose = camera.pose(x, y, step * std::numbers::pi / 4.0);
                    const std::vector<float> depth = camera.render(world, pose);
                    coverage.integrate(
                        { depth.data(),
                          camera.intrinsics.width,
                          camera.intrinsics.height,
                          static_cast<std::size_t>(camera.intrinsics.width) },
                        camera.intrinsics,
                        pose,
                        stamp_s);
                }
            }
        }
    }

    void seeTheCorridor(double stamp_s) { seeAround(0.8, 0.9, 9.8, 0.9, stamp_s); }
    void seeTheTableRoom(double stamp_s) { seeAround(0.8, 2.5, 4.3, 6.2, stamp_s); }
    void seeTheOtherRoom(double stamp_s) { seeAround(5.8, 2.5, 9.3, 6.2, stamp_s); }

    [[nodiscard]] std::string roomAt(double x, double y) const
    {
        const Room* room = rooms->byLabel(rooms->labelAt(x, y));
        return room != nullptr ? room->id : std::string("-");
    }
};

/// A confirmed object at (@p x, @p y), certain when first seen at @p seen_s.
std::shared_ptr<const MappedObject> thing(int id, double x, double y, double seen_s)
{
    auto object            = std::make_shared<MappedObject>();
    object->id             = id;
    object->votes["chair"] = 1.0F;
    object->observations   = 3;
    object->still_seen     = true;
    object->box_centre     = { x, y };
    object->box_size       = { 0.5, 0.5 };
    object->existence      = ExistenceBelief(SurvivalPrior{}, seen_s);
    object->last_seen      = seen_s;
    return object;
}

TEST(Reverify, LooksAgainAtAnObjectWhoseBeliefHasSunk)
{
    Patrol       patrol;
    const double fresh = patrol.now_s - 600.0;
    patrol.seeTheCorridor(fresh);
    patrol.seeTheTableRoom(fresh);
    patrol.seeTheOtherRoom(fresh);
    // Seen three days ago under a 72 h lifetime: believed at about 0.37.
    patrol.snapshot.objects = { thing(4, 8.5, 6.0, 0.0), thing(5, 6.0, 6.0, fresh) };

    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.kind, ViewpointKind::kReverify);
    EXPECT_EQ(look.plan.viewpoint.target, 4);
    EXPECT_LE(std::hypot(look.plan.viewpoint.x - 8.5, look.plan.viewpoint.y - 6.0), 2.5);
    patrol.robot = { look.plan.viewpoint.x, look.plan.viewpoint.y, 0.0 };

    const StrategyPlan after = patrol.next();
    EXPECT_EQ(after.plan.status, PlanStatus::kDone) << after.plan.reason;  // Object 5 is fresh.
}

TEST(Reverify, LooksAgainAtAnObjectNotSeenForAWhileWhenAsked)
{
    // Certain still, but last seen 10 min ago, where it may since have been moved from.
    for (const double unseen_s : { 0.0, 300.0 })
    {
        Patrol       patrol({ { "verify_unseen_s", unseen_s } });
        const double fresh = patrol.now_s - 60.0;
        patrol.seeTheCorridor(fresh);
        patrol.seeTheTableRoom(fresh);
        patrol.seeTheOtherRoom(fresh);
        patrol.snapshot.objects = { thing(4, 8.5, 6.0, patrol.now_s - 600.0),
                                    thing(5, 6.0, 6.0, fresh) };

        const StrategyPlan plan = patrol.next();
        if (unseen_s == 0.0)
        {
            EXPECT_EQ(plan.plan.status, PlanStatus::kDone) << plan.plan.reason;
            continue;
        }
        ASSERT_EQ(plan.plan.status, PlanStatus::kViewpoint) << plan.plan.reason;
        EXPECT_EQ(plan.plan.viewpoint.kind, ViewpointKind::kReverify);
        EXPECT_EQ(plan.plan.viewpoint.target, 4);  // Not 5, seen a minute ago.
    }
}

TEST(Reverify, LooksAroundARoomSeenTooLongAgo)
{
    Patrol patrol;
    patrol.seeTheCorridor(patrol.now_s - 600.0);
    patrol.seeTheTableRoom(patrol.now_s - 600.0);
    patrol.seeTheOtherRoom(0.0);  // Past the coverage map's max_age_s of a day.

    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.kind, ViewpointKind::kReverify);
    EXPECT_EQ(look.plan.viewpoint.target, 0);
    EXPECT_EQ(look.plan.viewpoint.headings.size(), 4U);
    EXPECT_EQ(patrol.roomAt(look.plan.viewpoint.x, look.plan.viewpoint.y), patrol.roomAt(7.5, 4.0));

    const StrategyPlan after = patrol.next();
    EXPECT_EQ(after.plan.status, PlanStatus::kDone) << after.plan.reason;  // Looked round once.
}

TEST(Reverify, IsDoneAtOnceWhenEverythingIsFresh)
{
    Patrol       patrol;
    const double fresh = patrol.now_s - 600.0;
    patrol.seeTheCorridor(fresh);
    patrol.seeTheTableRoom(fresh);
    patrol.seeTheOtherRoom(fresh);
    patrol.snapshot.objects = { thing(5, 6.0, 6.0, fresh) };

    const StrategyPlan plan = patrol.next();
    EXPECT_EQ(plan.plan.status, PlanStatus::kDone) << plan.plan.reason;
}

}  // namespace
}  // namespace canopy
