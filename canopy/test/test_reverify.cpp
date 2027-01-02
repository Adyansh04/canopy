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
#include <optional>
#include <set>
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
    double                               now_s   = 3.0 * kDay;
    bool                                 new_run = false;
    std::optional<SecondLookView>        second_look;  // One that is due.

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

    /// One whose every room the cameras saw @p ago_s ago.
    [[nodiscard]] static Patrol
    fresh(std::map<std::string, ParamValue> params = {}, double ago_s = 600.0)
    {
        constexpr double kSeen = 3.0 * kDay;
        // Rendering the looks takes seconds, so all tests share them.
        static const CoverageMap seen = [] {
            Patrol patrol;
            patrol.seeTheCorridor(kSeen);
            patrol.seeTheTableRoom(kSeen);
            patrol.seeTheOtherRoom(kSeen);
            return patrol.coverage;
        }();
        Patrol patrol(std::move(params));
        patrol.coverage = seen;
        patrol.now_s    = kSeen + ago_s;
        return patrol;
    }

    [[nodiscard]] StrategyPlan next()
    {
        PlanningContext context{ .world       = &snapshot,
                                 .robot       = robot,
                                 .planner     = &planner,
                                 .coverage    = &coverage,
                                 .second_look = second_look,
                                 .floor_known = world.cells == kFree,
                                 .target      = {},
                                 .room_id     = {},
                                 .now_s       = now_s,
                                 .room_types  = &types,
                                 .search      = &search,
                                 .approach    = &approach,
                                 .expectation = &expectation,
                                 .new_run     = new_run };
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
std::shared_ptr<const MappedObject>
thing(int id, double x, double y, double seen_s, const std::string& label = "chair")
{
    auto object          = std::make_shared<MappedObject>();
    object->id           = id;
    object->votes[label] = 1.0F;
    object->first_seen   = seen_s;
    object->observations = 3;
    object->still_seen   = true;
    object->box_centre   = { x, y };
    object->box_size     = { 0.5, 0.5 };
    object->existence    = ExistenceBelief(SurvivalPrior{}, seen_s);
    object->last_seen    = seen_s;
    return object;
}

TEST(Reverify, LooksAgainAtAnObjectWhoseBeliefHasSunk)
{
    Patrol patrol = Patrol::fresh();
    // Seen three days ago under a 72 h lifetime: believed at about 0.37.
    patrol.snapshot.objects = { thing(4, 8.5, 6.0, 0.0), thing(5, 6.0, 6.0, patrol.now_s - 600.0) };

    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.kind, ViewpointKind::kReverify);
    EXPECT_EQ(look.plan.viewpoint.target, 4);
    EXPECT_LE(std::hypot(look.plan.viewpoint.x - 8.5, look.plan.viewpoint.y - 6.0), 2.5);
    patrol.robot = { look.plan.viewpoint.x, look.plan.viewpoint.y, 0.0 };

    // Not settled by it, the object gets one more, from elsewhere.
    const StrategyPlan again = patrol.next();
    ASSERT_EQ(again.plan.status, PlanStatus::kViewpoint) << again.plan.reason;
    EXPECT_EQ(again.plan.viewpoint.target, 4);
    EXPECT_GE(
        std::hypot(
            again.plan.viewpoint.x - look.plan.viewpoint.x,
            again.plan.viewpoint.y - look.plan.viewpoint.y),
        1.0);
    const StrategyPlan after = patrol.next();
    EXPECT_EQ(after.plan.status, PlanStatus::kDone) << after.plan.reason;  // Object 5 is fresh.
}

TEST(Reverify, LooksAgainAtAnObjectNotSeenForAWhileWhenAsked)
{
    // Certain still, but last seen 10 min ago, where it may since have been moved from.
    for (const double unseen_s : { 0.0, 300.0 })
    {
        Patrol patrol           = Patrol::fresh({ { "verify_unseen_s", unseen_s } }, 60.0);
        patrol.snapshot.objects = { thing(4, 8.5, 6.0, patrol.now_s - 600.0),
                                    thing(5, 6.0, 6.0, patrol.now_s - 60.0, "stool") };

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

TEST(Reverify, LooksFromFartherWhereNoNearerStandIsFree)
{
    // Furniture fills the room up to 3.1 m from the thing in its corner.
    Patrol                patrol = Patrol::fresh();
    const Eigen::Vector2d corner(9.6, 6.4);
    cv::Mat               plan = patrol.snapshot.plan.clone();
    cv::circle(
        plan,
        cv::Point(cellsOf(corner.x()), cellsOf(corner.y())),
        cellsOf(3.1 - patrol.planner.params().standClearance()),
        cv::Scalar(kOccupied),
        cv::FILLED);
    patrol.snapshot.plan    = plan;
    patrol.snapshot.objects = { thing(4, corner.x(), corner.y(), 0.0) };
    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.target, 4);
    const double away =
        (Eigen::Vector2d(look.plan.viewpoint.x, look.plan.viewpoint.y) - corner).norm();
    EXPECT_GT(away, 3.0);
    EXPECT_LT(away, 3.4);
}

TEST(Reverify, LooksAtAThingAtAWallFromItsOwnRoom)
{
    Patrol patrol     = Patrol::fresh({ { "verify_unseen_s", 300.0 } });
    patrol.robot      = { 4.0, 1.0, 0.0 };
    auto extinguisher = std::make_shared<MappedObject>(*thing(4, 4.0, 1.85, patrol.now_s - 600.0));
    extinguisher->box_size  = { 0.2, 0.1 };
    patrol.snapshot.objects = { extinguisher };
    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.target, 4);
    EXPECT_GT(look.plan.viewpoint.y, 1.8) << "the corridor is nearer, behind the wall it hangs on";
}

TEST(Reverify, OneStandLooksAtAllThatStandsTogether)
{
    Patrol patrol           = Patrol::fresh();
    patrol.snapshot.objects = { thing(4, 8.5, 6.0, 0.0),
                                thing(5, 8.0, 6.0, 0.0),
                                thing(6, 7.5, 6.0, 0.0) };
    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_THAT(look.plan.reason, ::testing::HasSubstr("and 2 more"));
}

TEST(Reverify, GoesWhereAChangeIsLikelierAndMattersMore)
{
    // One room each; the robot stands in the first.
    for (const bool matters : { false, true })
    {
        std::map<std::string, ParamValue> params;
        if (matters)
        {
            params = { { "important_labels", std::vector<std::string>{ "laptop" } },
                       { "importance", std::vector<double>{ 20.0 } } };
        }
        Patrol patrol           = Patrol::fresh(std::move(params));
        patrol.snapshot.objects = { thing(4, 1.0, 6.0, 0.0), thing(5, 8.5, 6.0, 0.0, "laptop") };
        EXPECT_EQ(patrol.next().plan.viewpoint.target, matters ? 5 : 4);
    }
    // Of two as near, the one seen longer ago.
    Patrol patrol           = Patrol::fresh({ { "verify_below", 0.9 } });
    patrol.snapshot.objects = { thing(4, 1.0, 5.8, 1.5 * kDay), thing(5, 4.0, 5.8, 0.0) };
    EXPECT_EQ(patrol.next().plan.viewpoint.target, 5);
}

TEST(Reverify, DoubtsAThingWhenItsLikeTurnsUpElsewhere)
{
    Patrol patrol           = Patrol::fresh();
    patrol.snapshot.objects = { thing(4, 7.0, 6.0, patrol.now_s - 600.0) };
    EXPECT_EQ(patrol.next().plan.status, PlanStatus::kDone);
    // In the same room, first seen since.
    patrol.snapshot.objects.push_back(thing(5, 8.5, 3.5, patrol.now_s - 60.0));
    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.target, 4);
}

TEST(Reverify, LooksWhereAMissingThingMayBe)
{
    Patrol patrol = Patrol::fresh();
    auto   gone   = std::make_shared<MappedObject>(*thing(4, 1.0, 6.0, 0.0));
    gone->state   = ObjectState::kRemoved;
    gone->existence.observe(patrol.now_s - 900.0, false, {});
    gone->expected          = { { .why   = ExpectedPlace::Why::kStoodHere,
                                  .box   = { { 8.5, 6.0 }, { 0.5, 0.5 }, 0.0 },
                                  .z_max = 0.8 } };
    patrol.snapshot.objects = { gone };
    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_THAT(look.plan.reason, ::testing::HasSubstr("a place O4 may be at"));
    EXPECT_LE(std::hypot(look.plan.viewpoint.x - 8.5, look.plan.viewpoint.y - 6.0), 3.0);
}

TEST(Reverify, LooksAtTheOtherPlaceOnceTheLikelierIsFoundEmpty)
{
    Patrol patrol = Patrol::fresh();
    auto   gone   = std::make_shared<MappedObject>(*thing(4, 2.5, 1.0, 0.0));
    gone->state   = ObjectState::kRemoved;
    gone->existence.observe(patrol.now_s - 900.0, false, {});
    gone->expected.resize(2);
    gone->expected[0].box      = { { 8.5, 6.0 }, { 0.5, 0.5 }, 0.0 };
    gone->expected[1].box      = { { 1.0, 6.0 }, { 0.5, 0.5 }, 0.0 };
    gone->expected[1].times    = 4;
    patrol.snapshot.objects    = { gone };
    const std::string likelier = patrol.roomAt(1.0, 6.0);
    for (int look = 0; look < 2; ++look)
    {
        const Viewpoint at = patrol.next().plan.viewpoint;
        EXPECT_EQ(patrol.roomAt(at.x, at.y), likelier) << look;
    }
    gone->expected[1].last_empty = patrol.now_s;
    const StrategyPlan other     = patrol.next();
    ASSERT_EQ(other.plan.status, PlanStatus::kViewpoint) << other.plan.reason;
    EXPECT_EQ(
        patrol.roomAt(other.plan.viewpoint.x, other.plan.viewpoint.y),
        patrol.roomAt(8.5, 6.0));
}

TEST(Reverify, LooksAgainFirstAtWhatItSawOnce)
{
    Patrol patrol           = Patrol::fresh();
    patrol.snapshot.objects = { thing(4, 8.5, 6.0, 0.0) };
    patrol.second_look      = SecondLookView{ .spot = { 2.5, 3.0 }, .headings_rad = { 1.5 } };
    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_TRUE(look.used_second_look);
    EXPECT_EQ(look.plan.viewpoint.kind, ViewpointKind::kVerify);
    EXPECT_THAT(look.plan.viewpoint.headings, ::testing::ElementsAre(1.5));
    patrol.second_look.reset();
    EXPECT_EQ(patrol.next().plan.viewpoint.target, 4);
}

TEST(Reverify, LooksRoundRoomsUnseenForAsLongAsItsObjects)
{
    // The cameras saw every room ten minutes ago, and nothing in them is in doubt.
    EXPECT_EQ(Patrol::fresh().next().plan.status, PlanStatus::kDone);
    Patrol                patrol = Patrol::fresh({ { "verify_unseen_s", 300.0 } });
    std::set<std::string> rooms;
    for (StrategyPlan look = patrol.next(); look.plan.status == PlanStatus::kViewpoint;
         look              = patrol.next())
    {
        EXPECT_EQ(look.plan.viewpoint.headings.size(), 4U);
        rooms.insert(patrol.roomAt(look.plan.viewpoint.x, look.plan.viewpoint.y));
        ASSERT_LE(rooms.size(), patrol.rooms->rooms().size());
    }
    EXPECT_EQ(rooms.size(), patrol.rooms->rooms().size());
}

TEST(Reverify, LooksAtATopNobodyHasSeenForLong)
{
    Patrol patrol = Patrol::fresh({ { "additions_mean_h", 24.0 } });
    auto   table  = std::make_shared<MappedObject>(*thing(4, 8.5, 6.0, patrol.now_s - 60.0));
    table->z_max = table->top = 0.7;
    patrol.snapshot.objects   = { table };
    // Registered, and never seen well: something may have been put on it.
    patrol.coverage.setSurfaces(
        { { .id        = 4,
            .height    = 0.7,
            .footprint = { { 8.2, 5.7 }, { 8.8, 5.7 }, { 8.8, 6.3 }, { 8.2, 6.3 } } } });
    const StrategyPlan look = patrol.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_THAT(look.plan.reason, ::testing::HasSubstr("the top of O4"));
}

TEST(Reverify, EndsAfterOneRoundHoweverLongItTakes)
{
    const auto ten_minutes = [](Patrol patrol) {
        const double began      = patrol.now_s;
        patrol.snapshot.objects = { thing(4, 8.5, 6.0, 0.0) };
        EXPECT_EQ(patrol.next().plan.viewpoint.target, 4);
        // That stop sees it, and the robot is busy elsewhere for long.
        patrol.snapshot.objects  = { thing(4, 8.5, 6.0, began) };
        patrol.now_s             = began + 600.0;
        const StrategyPlan after = patrol.next();
        EXPECT_EQ(after.plan.status, PlanStatus::kDone) << after.plan.reason;
    };
    ten_minutes(Patrol::fresh({ { "verify_unseen_s", 300.0 } }, 60.0));
    // Rooms seen a day ago, less a minute, are as old as coverage.max_age_s on the way.
    ten_minutes(Patrol::fresh({}, kDay - 60.0));
}

TEST(Reverify, ATopSeenOnTheRoundIsNotDueAgainOnIt)
{
    Patrol patrol   = Patrol::fresh({ { "additions_mean_h", 0.25 } });
    auto   table    = std::make_shared<MappedObject>(*thing(7, 2.6, 4.4, patrol.now_s));
    table->box_size = { 1.2, 0.8 };
    table->z_max = table->top = 0.75;
    patrol.coverage.setSurfaces(
        { { .id        = 7,
            .height    = 0.75,
            .footprint = { { 2.0, 4.0 }, { 3.2, 4.0 }, { 3.2, 4.8 }, { 2.0, 4.8 } } } });
    patrol.seeTheTableRoom(patrol.now_s);
    patrol.snapshot.objects = { table, thing(4, 8.5, 6.0, 0.0) };
    EXPECT_EQ(patrol.next().plan.viewpoint.target, 4);
    // A quarter of an hour on, something has more likely than not been put on it since.
    patrol.now_s += 900.0;
    patrol.snapshot.objects  = { table, thing(4, 8.5, 6.0, patrol.now_s) };
    const StrategyPlan after = patrol.next();
    EXPECT_EQ(after.plan.status, PlanStatus::kDone) << after.plan.reason;
    EXPECT_THAT(patrol.next().plan.reason, ::testing::HasSubstr("the top of O7"))
        << "the next patrol looks";
}

TEST(Reverify, EndsWhenItsTimeIsUp)
{
    Patrol patrol           = Patrol::fresh({ { "budget_s", 60.0 } });
    patrol.snapshot.objects = { thing(4, 8.5, 6.0, 0.0), thing(5, 1.0, 6.0, 0.0) };
    EXPECT_EQ(patrol.next().plan.status, PlanStatus::kViewpoint);
    patrol.now_s += 61.0;
    EXPECT_EQ(patrol.next().plan.status, PlanStatus::kDone);
    // The next patrol has its own.
    EXPECT_EQ(patrol.next().plan.status, PlanStatus::kViewpoint);
}

TEST(Reverify, StartsAnewOnceTheLastPatrolWasGivenUp)
{
    Patrol patrol           = Patrol::fresh({ { "budget_s", 60.0 } });
    patrol.snapshot.objects = { thing(4, 8.5, 6.0, 0.0), thing(5, 1.0, 6.0, 0.0) };
    EXPECT_EQ(patrol.next().plan.status, PlanStatus::kViewpoint);
    patrol.now_s += 600.0;
    patrol.new_run = true;
    EXPECT_EQ(patrol.next().plan.status, PlanStatus::kViewpoint);
}

TEST(Reverify, RefusesSettingsThatCannotBe)
{
    EXPECT_THROW(Patrol({ { "look_range_m", 1.0 } }), ConfigError);
    EXPECT_THROW(Patrol({ { "important_labels", std::vector<std::string>{ "mug" } } }), ConfigError);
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
    Patrol patrol           = Patrol::fresh();
    patrol.snapshot.objects = { thing(5, 6.0, 6.0, patrol.now_s - 600.0) };

    const StrategyPlan plan = patrol.next();
    EXPECT_EQ(plan.plan.status, PlanStatus::kDone) << plan.plan.reason;
}

}  // namespace
}  // namespace canopy
