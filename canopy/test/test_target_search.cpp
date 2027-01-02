/**
 * @file test_target_search.cpp
 * @brief The target_search strategy on the two rooms and their corridor: a match verified up close
 *        and reported found, a glimpse looked at again, the likeliest room searched first, and
 *        the search ending when every room is searched.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <numbers>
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

/// A mug at (@p x, @p y), seen from (@p seen_x, @p seen_y); confirmed unless @p glimpse.
std::shared_ptr<MappedObject>
mug(int id, double x, double y, bool glimpse = false, double seen_x = 0.0, double seen_y = 0.0)
{
    auto object          = std::make_shared<MappedObject>();
    object->id           = id;
    object->votes["mug"] = 1.0F;
    object->observations = glimpse ? 1 : 3;
    object->still_seen   = !glimpse;
    object->box_centre   = { x, y };
    object->box_size     = { 0.1, 0.1 };
    object->seen_from    = { seen_x, seen_y };
    object->z_min        = 0.75;
    object->z_max        = 0.85;
    return object;
}

/// The mapped two rooms and corridor, with a planner, search tables and one strategy.
struct Search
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
    Pose2D                               robot;
    double                               now_s   = 0.0;
    bool                                 new_run = false;

    explicit Search(Pose2D start)
      : robot(start)
    {
        coverage.setMap(world.cells, world.geometry);
        rooms->resegment(world.cells, world.geometry, {});
        snapshot.geometry = world.geometry;
        snapshot.cells    = world.cells;
        snapshot.plan     = world.cells;
        snapshot.rooms    = rooms;
        StrategyRegistry registry;
        registerBuiltinStrategies(registry);
        strategy = registry.make("target_search", Params("strategy.target_search", {}));
    }

    /// Plans on a copy of the coverage map and keeps what the plan wrote off, as the node does.
    [[nodiscard]] StrategyPlan next()
    {
        CoverageMap copy = coverage;
        copy.startJournal();
        PlanningContext context{ .world       = &snapshot,
                                 .robot       = robot,
                                 .planner     = &planner,
                                 .coverage    = &copy,
                                 .second_look = std::nullopt,
                                 .floor_known = world.cells == kFree,
                                 .target      = "mug",
                                 .room_id     = {},
                                 .now_s       = now_s,
                                 .room_types  = &types,
                                 .search      = &search,
                                 .approach    = &approach,
                                 .expectation = &expectation,
                                 .new_run     = new_run };
        StrategyPlan    plan = strategy->next(context);
        coverage.replay(copy.takeJournal());
        return plan;
    }

    /// Stands at @p view and lets the cameras see from it, as the exploration loop does.
    void visit(const Viewpoint& view)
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
                pose,
                now_s);
        }
        planner.report(coverage, view.id, true);
        robot = { view.x, view.y, view.headings.back() };
    }

    [[nodiscard]] std::string roomAt(double x, double y) const
    {
        const Room* room = rooms->byLabel(rooms->labelAt(x, y));
        return room != nullptr ? room->id : std::string("-");
    }
};

TEST(TargetSearch, VerifiesAMatchUpCloseThenReportsItFound)
{
    Search     run({ 7.5, 4.0, 0.0 });
    const auto seen      = mug(7, 2.6, 4.4);  // On the table in the far room.
    run.snapshot.objects = { seen };

    const StrategyPlan verify = run.next();
    ASSERT_EQ(verify.plan.status, PlanStatus::kViewpoint) << verify.plan.reason;
    EXPECT_EQ(verify.plan.viewpoint.kind, ViewpointKind::kVerify);
    EXPECT_EQ(verify.plan.viewpoint.target, 7);
    EXPECT_TRUE(verify.decides);  // By new pictures alone.
    const double range = std::hypot(verify.plan.viewpoint.x - 2.6, verify.plan.viewpoint.y - 4.4);
    EXPECT_LE(range, 2.5);  // verify_max_range_m: its depth there is worth trusting.
    const double facing = std::atan2(4.4 - verify.plan.viewpoint.y, 2.6 - verify.plan.viewpoint.x);
    EXPECT_NEAR(
        std::remainder(verify.plan.viewpoint.headings.front() - facing, 2.0 * std::numbers::pi),
        0.0,
        0.5);

    run.visit(verify.plan.viewpoint);
    run.now_s = 20.0;
    seen->existence.observe(run.now_s, true, {});  // The close look sees it.
    const StrategyPlan found = run.next();
    EXPECT_EQ(found.plan.status, PlanStatus::kDone);
    EXPECT_EQ(found.plan.viewpoint.target, 7);
    EXPECT_THAT(found.plan.reason, ::testing::HasSubstr("found mug O7"));
}

TEST(TargetSearch, SearchesOnWhenTheCloseLookBringsNoSighting)
{
    Search run({ 7.5, 4.0, 0.0 });
    run.snapshot.objects      = { mug(7, 2.6, 4.4) };
    const StrategyPlan verify = run.next();
    ASSERT_EQ(verify.plan.viewpoint.kind, ViewpointKind::kVerify);
    // At the spot, but its frames never reached the map: the old sightings alone are no find.
    run.visit(verify.plan.viewpoint);
    run.now_s = 20.0;

    const StrategyPlan after = run.next();
    ASSERT_EQ(after.plan.status, PlanStatus::kViewpoint) << after.plan.reason;
    EXPECT_NE(after.plan.viewpoint.kind, ViewpointKind::kVerify);
}

TEST(TargetSearch, SearchesOnWhenTheMatchIsNoLongerBelievedUpClose)
{
    Search run({ 7.5, 4.0, 0.0 });
    run.snapshot.objects      = { mug(7, 2.6, 4.4) };
    const StrategyPlan verify = run.next();
    ASSERT_EQ(verify.plan.viewpoint.kind, ViewpointKind::kVerify);
    run.visit(verify.plan.viewpoint);
    run.now_s = 3.0 * 86400.0;  // Three days unseen: its belief has decayed below found_belief.

    const StrategyPlan after = run.next();
    ASSERT_EQ(after.plan.status, PlanStatus::kViewpoint) << after.plan.reason;
    EXPECT_NE(after.plan.viewpoint.kind, ViewpointKind::kVerify);  // Verified once only.
}

TEST(TargetSearch, LooksAtAMatchWhereItStandsOnceItWasCarriedElsewhere)
{
    Search run({ 7.5, 4.0, 0.0 });
    run.snapshot.objects     = { mug(7, 2.6, 4.4) };
    const StrategyPlan first = run.next();
    ASSERT_EQ(first.plan.viewpoint.target, 7) << first.plan.reason;
    run.visit(first.plan.viewpoint);
    run.now_s                = 20.0;
    const StrategyPlan after = run.next();
    ASSERT_NE(after.plan.viewpoint.kind, ViewpointKind::kVerify);  // It is not there.

    // It keeps its id. Seen from across the building, its new place is one to look at up close.
    run.robot        = { 2.0, 0.9, 0.0 };
    run.now_s        = 40.0;
    const auto moved = mug(7, 8.5, 5.5);
    moved->existence.observe(run.now_s, true, {});
    run.snapshot.objects   = { moved };
    const StrategyPlan now = run.next();
    ASSERT_EQ(now.plan.status, PlanStatus::kViewpoint) << now.plan.reason;
    EXPECT_EQ(now.plan.viewpoint.kind, ViewpointKind::kVerify);
    EXPECT_EQ(now.plan.viewpoint.target, 7);
    EXPECT_LE(std::hypot(now.plan.viewpoint.x - 8.5, now.plan.viewpoint.y - 5.5), 2.5);
}

TEST(TargetSearch, LooksAgainWhereAMatchWasSeenSinceTheCloseLookButNotForEver)
{
    Search     run({ 7.5, 4.0, 0.0 });
    const auto seen      = mug(7, 2.6, 4.4);
    run.snapshot.objects = { seen };
    int looks            = 0;
    for (int round = 0; round < 6; ++round)
    {
        // Only from afar does the detector take it for one: a poster, say.
        run.robot = { 7.5, 4.0, 0.0 };
        run.now_s += 10.0;
        seen->existence.observe(run.now_s, true, {});
        const StrategyPlan plan = run.next();
        ASSERT_EQ(plan.plan.status, PlanStatus::kViewpoint) << plan.plan.reason;
        looks += plan.plan.viewpoint.kind == ViewpointKind::kVerify ? 1 : 0;
        run.visit(plan.plan.viewpoint);
        run.now_s += 10.0;
        const StrategyPlan after = run.next();
        EXPECT_NE(after.plan.viewpoint.kind, ViewpointKind::kVerify) << "nothing showed it since";
    }
    EXPECT_EQ(looks, 3);
}

TEST(TargetSearch, TakesAMatchThatAnyLookShowsFromCloseBy)
{
    Search             run({ 7.5, 0.9, 0.0 });
    const StrategyPlan look = run.next();
    ASSERT_EQ(look.plan.viewpoint.kind, ViewpointKind::kLookAround);
    EXPECT_FALSE(look.decides);
    run.visit(look.plan.viewpoint);
    run.now_s       = 5.0;
    const auto near = mug(7, 8.5, 0.9);
    near->existence.observe(run.now_s, true, {});
    run.snapshot.objects     = { near };
    const StrategyPlan found = run.next();
    EXPECT_EQ(found.plan.status, PlanStatus::kDone) << found.plan.reason;
    EXPECT_EQ(found.plan.viewpoint.target, 7);
}

TEST(TargetSearch, FindsALongThingFromItsEnd)
{
    // 5 m of it in the corridor: whoever looks at its end from 0.8 m is 3.3 m from its middle.
    Search     run({ 3.2, 0.9, 0.0 });
    const auto counter      = mug(7, 6.5, 0.9);
    counter->box_size       = { 5.0, 0.5 };
    counter->z_min          = 0.0;
    run.snapshot.objects    = { counter };
    const StrategyPlan look = run.next();
    ASSERT_EQ(look.plan.viewpoint.target, 7) << look.plan.reason;
    run.now_s = 5.0;
    counter->existence.observe(run.now_s, true, {});
    EXPECT_EQ(run.next().plan.status, PlanStatus::kDone);
}

TEST(TargetSearch, LooksAtAMatchUpCloseOnceASpotNearItIsKnown)
{
    Search run({ 7.5, 4.0, 0.0 });
    run.snapshot.objects = { mug(7, 2.6, 4.4) };
    // The table's room not mapped yet: no spot near the mug can be walked to.
    run.snapshot.plan = run.world.cells.clone();
    run.snapshot.plan(cv::Rect(0, 0, cellsOf(5.0), run.snapshot.plan.rows)).setTo(kUnknown);

    const StrategyPlan before = run.next();
    ASSERT_EQ(before.plan.status, PlanStatus::kViewpoint) << before.plan.reason;
    EXPECT_NE(before.plan.viewpoint.kind, ViewpointKind::kVerify);  // The search goes on meanwhile.

    run.snapshot.plan        = run.world.cells.clone();  // Mapped.
    const StrategyPlan after = run.next();
    ASSERT_EQ(after.plan.status, PlanStatus::kViewpoint) << after.plan.reason;
    EXPECT_EQ(after.plan.viewpoint.kind, ViewpointKind::kVerify);
    EXPECT_EQ(after.plan.viewpoint.target, 7);
}

TEST(TargetSearch, LooksAtAMatchAtAWallFromItsOwnRoom)
{
    Search run({ 4.0, 1.0, 0.0 });  // In the corridor, behind the wall the mug hangs on.
    run.snapshot.objects      = { mug(7, 4.0, 1.86) };
    const StrategyPlan verify = run.next();
    ASSERT_EQ(verify.plan.status, PlanStatus::kViewpoint) << verify.plan.reason;
    EXPECT_EQ(verify.plan.viewpoint.target, 7);
    EXPECT_GT(verify.plan.viewpoint.y, 1.8);
}

TEST(TargetSearch, TakesAMatchSeenFromAfarOnlyWhenNothingIsLeftToSearch)
{
    Search run({ 7.5, 4.0, 0.0 });
    run.snapshot.objects      = { mug(7, 2.6, 4.4) };
    run.approach.robot_radius = 4.0;  // No spot anywhere is clear enough to stand at.
    StrategyPlan planned;
    int          searched = 0;
    for (int step = 0; step < 80; ++step)
    {
        planned = run.next();
        if (planned.plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        ++searched;
        run.visit(planned.plan.viewpoint);
    }
    EXPECT_GT(searched, 3);  // The rooms were searched before the far match was taken.
    ASSERT_EQ(planned.plan.status, PlanStatus::kDone) << planned.plan.reason;
    EXPECT_EQ(planned.plan.viewpoint.target, 7);
    EXPECT_THAT(planned.plan.reason, ::testing::HasSubstr("not seen again up close"));
}

TEST(TargetSearch, LooksAgainAtAGlimpseOfItFromWhereItWasSeen)
{
    Search run({ 7.5, 3.0, 0.0 });
    run.snapshot.objects = { mug(9, 8.5, 5.5, true, 7.5, 3.0) };

    const StrategyPlan glimpse = run.next();
    ASSERT_EQ(glimpse.plan.status, PlanStatus::kViewpoint) << glimpse.plan.reason;
    EXPECT_EQ(glimpse.plan.viewpoint.kind, ViewpointKind::kVerify);
    EXPECT_EQ(glimpse.plan.viewpoint.target, 9);
    EXPECT_NEAR(glimpse.plan.viewpoint.x, 7.5, 1e-9);
    EXPECT_NEAR(glimpse.plan.viewpoint.y, 3.0, 1e-9);
    EXPECT_NEAR(glimpse.plan.viewpoint.headings.front(), std::atan2(2.5, 1.0), 1e-9);
    EXPECT_TRUE(glimpse.decides);

    const StrategyPlan after = run.next();
    EXPECT_NE(after.plan.viewpoint.target, 9);  // The look did not show it.
    EXPECT_FALSE(after.decides);
}

TEST(TargetSearch, LooksAtAGlimpseUntilTheMapTakesItForSeen)
{
    Search run({ 7.5, 3.0, 0.0 });
    run.snapshot.min_observations = 4;
    const auto glimpse            = mug(9, 8.5, 5.5, true, 7.5, 3.0);
    run.snapshot.objects          = { glimpse };
    for (const int sightings : { 1, 2, 3 })
    {
        glimpse->observations   = sightings;
        glimpse->still_seen     = true;
        const StrategyPlan look = run.next();
        ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
        EXPECT_EQ(look.plan.viewpoint.target, 9) << "after " << sightings << " sightings";
    }
    EXPECT_NE(run.next().plan.viewpoint.target, 9);  // The last look did not show it.
}

TEST(TargetSearch, SearchesTheRoomItsKindIsLikeliestInFirst)
{
    // Nearer the bedroom's doorway than the kitchen's.
    Search     run({ 2.5, 0.9, 0.0 });
    const auto bedroom   = run.roomAt(2.5, 4.0);
    const auto kitchen   = run.roomAt(7.5, 4.0);
    run.types.types      = { "kitchen", "bedroom" };
    run.types.likelihood = { { "mug", { 0.9, 0.1 } } };
    ASSERT_TRUE(run.rooms->takeDescription(bedroom, "bedroom", 0.9));
    ASSERT_TRUE(run.rooms->takeDescription(kitchen, "kitchen", 0.9));

    const StrategyPlan look = run.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.kind, ViewpointKind::kLookAround);  // On entering the corridor.
    EXPECT_EQ(look.plan.viewpoint.headings.size(), 4U);
    run.visit(look.plan.viewpoint);

    const StrategyPlan first = run.next();
    ASSERT_EQ(first.plan.status, PlanStatus::kViewpoint) << first.plan.reason;
    EXPECT_EQ(run.roomAt(first.plan.viewpoint.x, first.plan.viewpoint.y), kitchen);
}

TEST(TargetSearch, WaitsForTheFrontiersBeforeARoomItIsUnlikelyIn)
{
    // Only the bedroom side is mapped; the kitchen, where mugs are, is past the frontier.
    Search  run({ 2.5, 0.9, 0.0 });
    cv::Mat partial = run.world.cells.clone();
    partial(cv::Rect(cellsOf(5.1), 0, partial.cols - cellsOf(5.1), partial.rows)).setTo(kUnknown);
    run.snapshot.cells = partial;
    run.snapshot.plan  = partial;
    run.coverage.setMap(partial, run.world.geometry);
    run.rooms->resegment(partial, run.world.geometry, {});
    const auto bedroom   = run.roomAt(2.5, 4.0);
    run.types.types      = { "kitchen", "bedroom" };
    run.types.likelihood = { { "mug", { 0.9, 0.1 } } };
    ASSERT_TRUE(run.rooms->takeDescription(bedroom, "bedroom", 0.9));

    StrategyPlan plan = run.next();
    if (plan.plan.viewpoint.kind == ViewpointKind::kLookAround)
    {
        run.visit(plan.plan.viewpoint);  // On entering the corridor.
        plan = run.next();
    }
    ASSERT_EQ(plan.plan.status, PlanStatus::kViewpoint) << plan.plan.reason;
    EXPECT_EQ(plan.pass, "frontier");
    EXPECT_EQ(plan.plan.viewpoint.kind, ViewpointKind::kFrontier);
}

/// A place of the reason @p why for something 0.1 m wide at (@p x, @p y), on O3.
ExpectedPlace expectedAt(ExpectedPlace::Why why, double x, double y, double since = 1.0)
{
    ExpectedPlace place;
    place.why        = why;
    place.box.centre = { x, y };
    place.box.size   = { 0.1, 0.1 };
    place.z_min      = 0.75;
    place.z_max      = 0.85;
    place.support    = 3;
    place.since      = since;
    return place;
}

TEST(TargetSearch, LooksFirstWhereAPersonSaidItIs)
{
    // The mug was last seen in the far room; a person says it is on O3, in this one.
    Search     run({ 2.0, 0.9, 0.0 });
    const auto seen      = mug(7, 2.6, 4.4);
    run.snapshot.objects = { seen };
    seen->existence.doubt(run.expectation.doubted, 0.0);
    seen->expected           = { expectedAt(ExpectedPlace::Why::kTold, 7.4, 4.4) };
    seen->expected[0].detail = "Ana";

    const StrategyPlan first = run.next();
    ASSERT_EQ(first.plan.status, PlanStatus::kViewpoint) << first.plan.reason;
    EXPECT_EQ(first.plan.viewpoint.kind, ViewpointKind::kVerify);
    EXPECT_EQ(first.plan.viewpoint.target, 7);
    EXPECT_LE(std::hypot(first.plan.viewpoint.x - 7.4, first.plan.viewpoint.y - 4.4), 2.5);
    EXPECT_THAT(first.plan.reason, ::testing::HasSubstr("as told by Ana on O3"));
    run.visit(first.plan.viewpoint);

    // Not there: then where it was last seen.
    seen->expected[0].last_empty = run.now_s;
    const StrategyPlan second    = run.next();
    ASSERT_EQ(second.plan.status, PlanStatus::kViewpoint) << second.plan.reason;
    EXPECT_LE(std::hypot(second.plan.viewpoint.x - 2.6, second.plan.viewpoint.y - 4.4), 2.5);
}

TEST(TargetSearch, LooksAtEachOfTheThingsOnePictureShows)
{
    Search run({ 7.5, 4.0, 0.0 });
    run.snapshot.told = std::make_shared<const std::vector<ToldThing>>(std::vector<ToldThing>{
        { .words  = "mug",
          .places = { expectedAt(ExpectedPlace::Why::kSeenThen, 7.4, 4.4),
                      expectedAt(ExpectedPlace::Why::kSeenThen, 2.6, 4.4) } } });
    std::set<bool> looked;  // Whether in the room of the second.
    for (int look = 0; look < 2; ++look)
    {
        const StrategyPlan plan = run.next();
        ASSERT_EQ(plan.plan.status, PlanStatus::kViewpoint) << plan.plan.reason;
        EXPECT_EQ(plan.plan.viewpoint.kind, ViewpointKind::kVerify) << plan.plan.reason;
        looked.insert(plan.plan.viewpoint.x < 5.0);
        run.visit(plan.plan.viewpoint);
    }
    EXPECT_EQ(looked.size(), 2U);
}

TEST(TargetSearch, LooksWhereAGoneOneStoodBeforeAndTakesAnyFindThere)
{
    Search     run({ 7.5, 4.0, 0.0 });
    const auto gone      = mug(7, 7.4, 4.4);
    gone->state          = ObjectState::kRemoved;
    gone->existence      = ExistenceBelief::restored({}, { .probability = 0.01 });
    gone->expected       = { expectedAt(ExpectedPlace::Why::kStoodHere, 2.6, 4.4) };
    run.snapshot.objects = { gone };

    const StrategyPlan look = run.next();
    ASSERT_EQ(look.plan.status, PlanStatus::kViewpoint) << look.plan.reason;
    EXPECT_EQ(look.plan.viewpoint.kind, ViewpointKind::kVerify);
    EXPECT_LE(std::hypot(look.plan.viewpoint.x - 2.6, look.plan.viewpoint.y - 4.4), 2.5);
    EXPECT_THAT(look.plan.reason, ::testing::HasSubstr("stood on O3 before"));
    run.visit(look.plan.viewpoint);

    // One is there, under an id of its own.
    run.now_s        = 20.0;
    const auto other = mug(8, 2.6, 4.4);
    other->existence = ExistenceBelief({}, 19.0);
    other->existence.observe(run.now_s, true, {});
    run.snapshot.objects     = { gone, other };
    const StrategyPlan found = run.next();
    EXPECT_EQ(found.plan.status, PlanStatus::kDone);
    EXPECT_EQ(found.plan.viewpoint.target, 8);
}

TEST(TargetSearch, LooksThroughTheRoomAPersonNamedFirstAndReportsASearchInVain)
{
    // Nothing on the map is a mug, and by its kind it would be in the other room.
    Search     run({ 7.5, 0.9, 0.0 });
    const auto bedroom   = run.roomAt(2.5, 4.0);
    const auto kitchen   = run.roomAt(7.5, 4.0);
    run.types.types      = { "kitchen", "bedroom" };
    run.types.likelihood = { { "mug", { 0.9, 0.1 } } };
    ASSERT_TRUE(run.rooms->takeDescription(bedroom, "bedroom", 0.9));
    ASSERT_TRUE(run.rooms->takeDescription(kitchen, "kitchen", 0.9));
    ExpectedPlace somewhere;
    somewhere.why     = ExpectedPlace::Why::kTold;
    somewhere.room    = bedroom;
    run.now_s         = 50.0;
    run.snapshot.told = std::make_shared<const std::vector<ToldThing>>(
        std::vector<ToldThing>{ { .words = "Mug", .places = { somewhere } } });

    StrategyPlan plan = run.next();
    ASSERT_EQ(plan.plan.viewpoint.kind, ViewpointKind::kLookAround);  // On entering the corridor.
    run.visit(plan.plan.viewpoint);
    plan = run.next();
    ASSERT_EQ(plan.plan.status, PlanStatus::kViewpoint) << plan.plan.reason;
    EXPECT_EQ(run.roomAt(plan.plan.viewpoint.x, plan.plan.viewpoint.y), bedroom);
    EXPECT_FALSE(plan.in_vain.has_value());

    for (int step = 0; step < 80 && plan.plan.status == PlanStatus::kViewpoint; ++step)
    {
        run.visit(plan.plan.viewpoint);
        run.now_s += 1.0;
        plan = run.next();
    }
    ASSERT_EQ(plan.plan.status, PlanStatus::kDone);
    ASSERT_TRUE(plan.in_vain.has_value());
    EXPECT_EQ(plan.in_vain->target, "mug");
    EXPECT_THAT(plan.in_vain->rooms, ::testing::IsSupersetOf({ bedroom, kitchen }));
    EXPECT_DOUBLE_EQ(plan.in_vain->since_s, 50.0);
}

TEST(TargetSearch, LooksThroughABuildingAnewThatWasSeenBeforeTheSearch)
{
    Search run({ 1.0, 0.9, 0.0 });
    for (int step = 0; step < 80; ++step)
    {
        const Plan plan = run.planner.nextCoverage(run.coverage, run.rooms->labels(), run.robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        run.visit(plan.viewpoint);
    }
    // An hour later somebody asks for a mug: that no camera saw one then says little.
    run.now_s = 3600.0;
    std::set<std::string> searched;
    StrategyPlan          planned = run.next();
    for (int step = 0; step < 80 && planned.plan.status == PlanStatus::kViewpoint; ++step)
    {
        searched.insert(run.roomAt(planned.plan.viewpoint.x, planned.plan.viewpoint.y));
        run.visit(planned.plan.viewpoint);
        run.now_s += 5.0;
        planned = run.next();
    }
    EXPECT_EQ(planned.plan.status, PlanStatus::kDone) << planned.plan.reason;
    EXPECT_EQ(searched.size(), run.rooms->rooms().size());
}

TEST(TargetSearch, GivesUpOnFloorThatSomethingNewHides)
{
    Search run({ 7.5, 4.0, 0.0 });
    for (int step = 0; step < 80; ++step)
    {
        const Plan plan = run.planner.nextCoverage(run.coverage, run.rooms->labels(), run.robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        run.visit(plan.viewpoint);
    }
    // A box stands where the map has floor, which the cameras saw before it came.
    run.world.box(7.0, 4.0, 8.0, 5.0, 1.0F);
    run.now_s         = 3600.0;
    StrategyPlan plan = run.next();
    for (int step = 0; step < 80 && plan.plan.status == PlanStatus::kViewpoint; ++step)
    {
        run.visit(plan.plan.viewpoint);
        run.now_s += 5.0;
        plan = run.next();
    }
    EXPECT_EQ(plan.plan.status, PlanStatus::kDone) << plan.plan.reason;
}

TEST(TargetSearch, ARoomNobodyGetsIntoWasNotSearchedInVain)
{
    Search     run({ 7.5, 0.9, 0.0 });
    const auto shut   = run.roomAt(2.5, 4.0);
    const auto open   = run.roomAt(7.5, 4.0);
    run.snapshot.plan = run.world.cells.clone();
    // Its doorway is blocked.
    run.snapshot.plan(cv::Rect(cellsOf(1.8), cellsOf(1.6), cellsOf(1.4), cellsOf(0.3)))
        .setTo(kOccupied);
    StrategyPlan plan = run.next();
    for (int step = 0; step < 80 && plan.plan.status == PlanStatus::kViewpoint; ++step)
    {
        run.visit(plan.plan.viewpoint);
        run.now_s += 1.0;
        plan = run.next();
    }
    ASSERT_EQ(plan.plan.status, PlanStatus::kDone) << plan.plan.reason;
    ASSERT_TRUE(plan.in_vain.has_value());
    EXPECT_THAT(plan.in_vain->rooms, ::testing::Contains(open));
    EXPECT_THAT(plan.in_vain->rooms, ::testing::Not(::testing::Contains(shut)));
}

TEST(TargetSearch, StartsAnewOnceTheLastSearchWasGivenUp)
{
    Search             run({ 2.5, 0.9, 0.0 });
    const StrategyPlan first = run.next();
    ASSERT_EQ(first.plan.viewpoint.kind, ViewpointKind::kLookAround);  // On entering the corridor.
    run.visit(first.plan.viewpoint);
    EXPECT_NE(run.next().plan.viewpoint.kind, ViewpointKind::kLookAround);
    run.new_run = true;
    EXPECT_EQ(run.next().plan.viewpoint.kind, ViewpointKind::kLookAround);
}

TEST(TargetSearch, EndsWhenEveryRoomIsSearchedWithoutAFind)
{
    Search                   run({ 1.0, 0.9, 0.0 });
    std::vector<std::string> searched;
    StrategyPlan             planned;
    for (int step = 0; step < 80; ++step)
    {
        planned = run.next();
        if (planned.plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        searched.push_back(run.roomAt(planned.plan.viewpoint.x, planned.plan.viewpoint.y));
        run.visit(planned.plan.viewpoint);
    }
    EXPECT_EQ(planned.plan.status, PlanStatus::kDone) << planned.plan.reason;
    EXPECT_THAT(planned.plan.reason, ::testing::HasSubstr("no mug found"));
    for (const Room& room : run.rooms->rooms())
    {
        EXPECT_THAT(searched, ::testing::Contains(room.id)) << room.id << " was not searched";
    }
}

}  // namespace
}  // namespace canopy
