/**
 * @file test_viewpoint_planner.cpp
 * @brief The camera pass and the planner's bookkeeping: viewpoints, rooms, failures and the end of the pass.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <set>

#include "canopy/map/coverage_map.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/rooms/room_segmentation.hpp"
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

TEST(ViewpointPlanner, CoversTwoRoomsAndACorridor)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    ViewpointPlanner   planner({}, camera.model);

    Pose2D     robot{ 1.0, 0.9, 0.0 };
    int        viewpoints = 0;
    int        headings   = 0;
    double     longest_ms = 0.0;
    PlanStatus status     = PlanStatus::kViewpoint;
    while (viewpoints < 60)
    {
        const auto start = std::chrono::steady_clock::now();
        const Plan plan  = planner.nextCoverage(coverage, rooms.labels, robot);
        longest_ms       = std::max(
            longest_ms,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count());
        status = plan.status;
        if (status != PlanStatus::kViewpoint)
        {
            break;
        }
        ++viewpoints;
        headings += static_cast<int>(plan.viewpoint.headings.size());
        robot = look(world, camera, coverage, plan.viewpoint);
        planner.report(coverage, plan.viewpoint.id, true);
    }

    ASSERT_EQ(status, PlanStatus::kDone);
    const Totals result = totals(coverage);
    RecordProperty("viewpoints", viewpoints);
    RecordProperty("headings", headings);
    RecordProperty("longest_plan_ms", static_cast<int>(longest_ms));
    std::printf(
        "viewpoints %d, headings %d, floor %.3f, faces %.3f, unobservable %d, slowest plan %.1f "
        "ms\n",
        viewpoints,
        headings,
        result.floor_share,
        result.face_share,
        result.unobservable,
        longest_ms);
    EXPECT_GE(result.floor_share, 0.95);
    EXPECT_GE(result.face_share, 0.90);
    EXPECT_LE(viewpoints, 30);
}

TEST(ViewpointPlanner, ChargesTheSameTargetsWhenSlamRegridsBeforeTheReport)
{
    // Planned on one grid; SLAM grows the map a metre west while the robot walks there.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    CoverageMap      unmoved = coverage;
    ViewpointPlanner planner({}, camera.model);
    const Plan       plan = planner.nextCoverage(coverage, {}, { 1.0, 0.9, 0.0 });
    ASSERT_EQ(plan.status, PlanStatus::kViewpoint);
    ASSERT_FALSE(plan.viewpoint.predicted.empty());
    ViewpointPlanner same({}, camera.model);
    const Plan       twin = same.nextCoverage(unmoved, {}, { 1.0, 0.9, 0.0 });
    ASSERT_EQ(twin.viewpoint.predicted, plan.viewpoint.predicted);
    same.report(unmoved, twin.viewpoint.id, true);

    const int pad = cellsOf(1.0);
    cv::Mat   grown(world.cells.rows, world.cells.cols + pad, CV_8UC1, cv::Scalar(kUnknown));
    const GridGeometry wider{ kResolution, -1.0, 0.0, grown.cols, grown.rows };
    world.cells.copyTo(grown(cv::Rect(pad, 0, world.cells.cols, world.cells.rows)));
    coverage.setMap(grown, wider);
    planner.report(coverage, plan.viewpoint.id, true);
    const std::vector<std::uint8_t>& charged = *unmoved.layers()[2];
    ASSERT_TRUE(std::ranges::any_of(charged, [](std::uint8_t f) { return f != 0; }));
    EXPECT_EQ(*coverage.layers()[2], remapLayer<std::uint8_t>(charged, world.geometry, wider, 0));
}

TEST(ViewpointPlanner, StandsOnlyWhereTheWalkableCellsAllowWhileTargetsStayTheMaps)
{
    // A keep-out mask over both rooms: open floor to the camera, no place to stand.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    cv::Mat walkable = world.cells.clone();
    walkable.rowRange(cellsOf(1.75), walkable.rows).setTo(kOccupied);
    ViewpointPlanner planner({}, camera.model);

    const Plan plan = planner.nextCoverage(coverage, {}, { 1.0, 0.9, 0.0 }, walkable);
    ASSERT_EQ(plan.status, PlanStatus::kViewpoint);
    EXPECT_LT(plan.viewpoint.y, 1.7);
}

TEST(ViewpointPlanner, AvoidsAViewpointNavigationCouldNotReach)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    ViewpointPlanner planner({}, camera.model);

    const Plan first = planner.nextCoverage(coverage, {}, { 1.0, 0.9, 0.0 });
    ASSERT_EQ(first.status, PlanStatus::kViewpoint);
    planner.report(coverage, first.viewpoint.id, false);
    const Plan second = planner.nextCoverage(coverage, {}, { 1.0, 0.9, 0.0 });
    planner.report(coverage, second.viewpoint.id, false);
    const Plan third = planner.nextCoverage(coverage, {}, { 1.0, 0.9, 0.0 });
    ASSERT_EQ(third.status, PlanStatus::kViewpoint);
    // Failed once it costs three times as much; failed twice it is off the list.
    const auto moved = [&first](const Plan& plan) {
        return std::hypot(
                   plan.viewpoint.x - first.viewpoint.x,
                   plan.viewpoint.y - first.viewpoint.y) > 0.3;
    };
    EXPECT_TRUE(moved(second) || moved(third));
}

TEST(ViewpointPlanner, GivesUpOnARoomNavigationCannotEnter)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    ViewpointPlanner   planner({}, camera.model);

    // Nav2 refuses every goal in the right-hand room, as it would behind a shut door.
    const auto shut = [](const Viewpoint& viewpoint) {
        return viewpoint.x > 5.1 && viewpoint.y > 1.8;
    };
    Pose2D robot{ 1.0, 0.9, 0.0 };
    Plan   plan;
    int    refused = 0;
    for (int step = 0; step < 60; ++step)
    {
        plan = planner.nextCoverage(coverage, rooms.labels, robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        const bool reached = !shut(plan.viewpoint);
        if (reached)
        {
            robot = look(world, camera, coverage, plan.viewpoint);
        }
        refused += static_cast<int>(!reached);
        planner.report(coverage, plan.viewpoint.id, reached);
    }

    // Given up, then tried once more when nothing else was left, and given up for good.
    EXPECT_EQ(plan.status, PlanStatus::kDone);
    EXPECT_EQ(refused, 2 * planner.params().max_room_failures);
}

TEST(ViewpointPlanner, TriesAGivenUpRoomOnceMoreWhenNothingElseIsLeft)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    ViewpointPlanner   planner({}, camera.model);

    // Nav2 refuses the right-hand room's first walks only, as a controller starved at its door.
    const auto in_right = [](const Viewpoint& viewpoint) {
        return viewpoint.x > 5.1 && viewpoint.y > 1.8;
    };
    int    refusals_left = planner.params().max_room_failures;
    bool   entered_right = false;
    Pose2D robot{ 1.0, 0.9, 0.0 };
    Plan   plan;
    for (int step = 0; step < 80; ++step)
    {
        plan = planner.nextCoverage(coverage, rooms.labels, robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        const bool reached = !in_right(plan.viewpoint) || refusals_left-- <= 0;
        if (reached)
        {
            robot         = look(world, camera, coverage, plan.viewpoint);
            entered_right = entered_right || in_right(plan.viewpoint);
        }
        planner.report(coverage, plan.viewpoint.id, reached);
    }

    EXPECT_EQ(plan.status, PlanStatus::kDone);
    EXPECT_TRUE(entered_right);
}

TEST(ViewpointPlanner, KeepsARoomItHasBeenInsideDespiteFailures)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    ViewpointPlanner   planner({}, camera.model);

    // Once inside the right-hand room, its next three viewpoints fail: furniture, not the door.
    const auto in_right = [](const Viewpoint& viewpoint) {
        return viewpoint.x > 5.1 && viewpoint.y > 1.8;
    };
    Pose2D robot{ 1.0, 0.9, 0.0 };
    Plan   plan;
    bool   entered   = false;
    int    to_refuse = 3;
    for (int step = 0; step < 80; ++step)
    {
        plan = planner.nextCoverage(coverage, rooms.labels, robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        if (entered && in_right(plan.viewpoint) && to_refuse > 0)
        {
            --to_refuse;
            planner.report(coverage, plan.viewpoint.id, false);
            continue;
        }
        entered = entered || in_right(plan.viewpoint);
        robot   = look(world, camera, coverage, plan.viewpoint);
        planner.report(coverage, plan.viewpoint.id, true);
    }

    ASSERT_EQ(plan.status, PlanStatus::kDone);
    EXPECT_EQ(to_refuse, 0);
    EXPECT_GE(totals(coverage).floor_share, 0.95);
}

TEST(ViewpointPlanner, WaitsOutAStuckRobotInsteadOfGivingUpEveryRoom)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    ViewpointPlanner   planner({}, camera.model);

    // Wedged in the corridor: Nav2 refuses every goal, wherever it is.
    const Pose2D wedged{ 4.0, 0.9, 0.0 };
    Plan         plan;
    int          refused = 0;
    for (; refused < 20; ++refused)
    {
        plan = planner.nextCoverage(coverage, rooms.labels, wedged);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        planner.report(coverage, plan.viewpoint.id, false);
    }
    EXPECT_EQ(plan.status, PlanStatus::kStuck);
    EXPECT_EQ(refused, planner.params().max_failures_in_a_row);
    EXPECT_EQ(totals(coverage).unobservable, 0);

    // Freed and carried a metre on: planning resumes, and no room was given up on the way.
    plan = planner.nextCoverage(coverage, rooms.labels, { 5.0, 0.9, 0.0 });
    EXPECT_EQ(plan.status, PlanStatus::kViewpoint);

    // Never freed: after max_stuck_answers it plans from where it stands anyway.
    ViewpointPlanner immobile({}, camera.model);
    for (int i = 0; i < immobile.params().max_failures_in_a_row; ++i)
    {
        immobile.report(
            coverage,
            immobile.nextCoverage(coverage, rooms.labels, wedged).viewpoint.id,
            false);
    }
    for (int i = 0; i < immobile.params().max_stuck_answers; ++i)
    {
        EXPECT_EQ(immobile.nextCoverage(coverage, rooms.labels, wedged).status, PlanStatus::kStuck);
    }
    EXPECT_EQ(immobile.nextCoverage(coverage, rooms.labels, wedged).status, PlanStatus::kViewpoint);
}

TEST(ViewpointPlanner, ScoresAHeadingByWhatEveryCameraSees)
{
    // A second camera looking back sees what the front one turns its back on, from the same stop.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    const Pose2D       robot{ 2.5, 3.0, 0.0 };
    CameraModel        back = camera.model;
    back.yaw                = std::numbers::pi;
    PlannerParams params;
    params.max_headings = 1;

    ViewpointPlanner front(params, camera.model);
    ViewpointPlanner both(params, std::vector<CameraModel>{ camera.model, back });
    const Plan       one = front.nextCoverage(coverage, rooms.labels, robot);
    const Plan       two = both.nextCoverage(coverage, rooms.labels, robot);
    ASSERT_EQ(one.status, PlanStatus::kViewpoint);
    ASSERT_EQ(two.status, PlanStatus::kViewpoint);
    EXPECT_GT(two.viewpoint.gain, 1.5 * one.viewpoint.gain);

    ViewpointPlanner blind(params, std::vector<CameraModel>{});
    EXPECT_EQ(blind.nextCoverage(coverage, rooms.labels, robot).status, PlanStatus::kUnavailable);
}

TEST(ViewpointPlanner, EndsOnTheRateOnlyOnceEveryRoomHasItsShare)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    PlannerParams      impatient;
    impatient.min_viewpoint_rate = 1e9;  // No viewpoint ever pays for itself.

    // Nothing seen yet: every room is short, so the pass goes on regardless.
    ViewpointPlanner early(impatient, camera.model);
    ASSERT_EQ(
        early.nextCoverage(coverage, rooms.labels, { 1.0, 0.9, 0.0 }).status,
        PlanStatus::kViewpoint);

    ViewpointPlanner planner({}, camera.model);
    Pose2D           robot{ 1.0, 0.9, 0.0 };
    for (int visit = 0; visit < 60; ++visit)
    {
        const Plan plan = planner.nextCoverage(coverage, rooms.labels, robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        robot = look(world, camera, coverage, plan.viewpoint);
        planner.report(coverage, plan.viewpoint.id, true);
    }
    const PlannerParams              goals;
    const std::vector<CoverageTally> tallies =
        coverage.tally(rooms.labels, static_cast<int>(rooms.regions.size()));
    for (std::size_t room = 1; room < tallies.size(); ++room)
    {
        EXPECT_GE(tallies[room].floor_seen, goals.room_floor_goal * tallies[room].floor) << room;
        EXPECT_GE(tallies[room].face_seen, goals.room_face_goal * tallies[room].face) << room;
    }
    // Every room has its share: the rate ends it.
    ViewpointPlanner late(impatient, camera.model);
    EXPECT_EQ(late.nextCoverage(coverage, rooms.labels, robot).status, PlanStatus::kDone);
}

TEST(ViewpointPlanner, StaysDoneOnceTheCameraPassEnds)
{
    // Everything seen but a patch of floor in the right room: too little for the walk from the
    // corridor's far end, worth a stop from beside it.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const std::size_t         count = world.geometry.cellCount();
    std::vector<std::uint8_t> quality(count, 255);
    const CellIndex           patch = world.geometry.toCell(8.3, 4.3);
    for (int y = patch.y; y < patch.y + 8; ++y)
    {
        for (int x = patch.x; x < patch.x + 8; ++x)
        {
            quality[static_cast<std::size_t>(world.geometry.index(x, y))] = 0;
        }
    }
    const std::vector<std::uint8_t> none(count, 0);
    ASSERT_TRUE(coverage.restoreLayers(quality, none, none));
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    PlannerParams      params;
    params.min_viewpoint_rate = 3.0;
    const Pose2D far{ 1.0, 0.9, 0.0 };
    const Pose2D beside{ 8.0, 3.2, 0.0 };

    ViewpointPlanner fresh(params, camera.model);
    ASSERT_EQ(fresh.nextCoverage(coverage, rooms.labels, beside).status, PlanStatus::kViewpoint);

    ViewpointPlanner planner(params, camera.model);
    ASSERT_EQ(planner.nextCoverage(coverage, rooms.labels, far).status, PlanStatus::kDone);
    EXPECT_EQ(planner.nextCoverage(coverage, rooms.labels, beside).status, PlanStatus::kDone);
}

TEST(ViewpointPlanner, FinishesTheRoomItStandsInBeforeLeaving)
{
    // A glance round the left room leaves it short of its share; the right one, unseen, pays
    // far more. Leaving now means walking back for the rest later.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    Viewpoint          glance;
    glance.x              = 2.5;
    glance.y              = 3.0;
    glance.headings       = { 0.0, std::numbers::pi / 2.0 };
    const Pose2D    robot = look(world, camera, coverage, glance);
    const CellIndex here  = world.geometry.toCell(robot.x, robot.y);
    const int       room  = rooms.labels.at<int>(here.y, here.x);
    PlannerParams   params;
    params.room_switch_factor = 1.0;  // Nothing but the rule itself holds the robot here.
    ViewpointPlanner planner(params, camera.model);

    const Plan plan = planner.nextCoverage(coverage, rooms.labels, robot);
    ASSERT_EQ(plan.status, PlanStatus::kViewpoint);
    EXPECT_EQ(plan.viewpoint.room, room);
}

TEST(ViewpointPlanner, FinishesARoomPastItsShareWhileAViewThereStillPays)
{
    // No room is short, yet the left one holds views worth the rate: a tour of the two that see
    // the most, both in the unseen right room, would leave them for a walk back.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    Viewpoint          glance;
    glance.x              = 2.5;
    glance.y              = 3.0;
    glance.headings       = { 0.0, std::numbers::pi / 2.0 };
    const Pose2D    robot = look(world, camera, coverage, glance);
    const CellIndex here  = world.geometry.toCell(robot.x, robot.y);
    PlannerParams   params;
    params.room_switch_factor = 1.0;
    params.room_floor_goal    = 0.0;
    params.room_face_goal     = 0.0;
    params.tour_size          = 2;
    ViewpointPlanner planner(params, camera.model);

    const Plan plan = planner.nextCoverage(coverage, rooms.labels, robot);
    ASSERT_EQ(plan.status, PlanStatus::kViewpoint);
    EXPECT_EQ(plan.viewpoint.room, rooms.labels.at<int>(here.y, here.x));
    EXPECT_GE(plan.viewpoint.gain / plan.viewpoint.cost, params.min_viewpoint_rate);
}

TEST(ViewpointPlanner, StaysInItsRoomWhenCandidatesAreCapped)
{
    // Most of the left room seen already, the right one not at all. Cut by work alone, the kept
    // poses are all in the right room and the robot leaves this one half done, to come back on
    // another lap.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    Viewpoint          glance;
    glance.x        = 2.5;
    glance.y        = 3.0;
    glance.headings = { 0.0, std::numbers::pi / 2.0, std::numbers::pi, -std::numbers::pi / 2.0 };
    const Pose2D  robot = look(world, camera, coverage, glance);
    PlannerParams params;
    params.max_candidates = 20;
    ViewpointPlanner planner(params, camera.model);

    const Plan plan = planner.nextCoverage(coverage, rooms.labels, robot);
    ASSERT_EQ(plan.status, PlanStatus::kViewpoint);
    const CellIndex here = world.geometry.toCell(robot.x, robot.y);
    EXPECT_EQ(plan.viewpoint.room, rooms.labels.at<int>(here.y, here.x));
}

TEST(ViewpointPlanner, WritesOffWhatNoPoseCanSeeWhenCandidatesAreCapped)
{
    // A wardrobe 0.15 m off the right room's back wall: the floor behind it is out of sight.
    World world = twoRoomsAndACorridor();
    world.box(7.0, 6.2, 9.0, 6.75, kWallHeight);
    world.finish();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    PlannerParams      params;
    params.max_candidates = 40;  // Far fewer than the rooms hold, so the ranked list is cut.
    ViewpointPlanner planner(params, camera.model);

    Pose2D robot{ 1.0, 0.9, 0.0 };
    Plan   plan;
    for (int step = 0; step < 80; ++step)
    {
        plan = planner.nextCoverage(coverage, rooms.labels, robot);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        robot = look(world, camera, coverage, plan.viewpoint);
        planner.report(coverage, plan.viewpoint.id, true);
    }

    ASSERT_EQ(plan.status, PlanStatus::kDone);
    const CellIndex behind = world.geometry.toCell(8.0, 6.82);
    EXPECT_TRUE(coverage.unobservable(world.geometry.index(behind)));
}

TEST(ViewpointPlanner, WritesOffWhatNoPoseCanSeeInARoomThatIsDone)
{
    // Behind a wardrobe in each room, 0.15 m off its back wall.
    World world = twoRoomsAndACorridor();
    world.box(1.0, 6.2, 3.0, 6.75, kWallHeight);
    world.box(7.0, 6.2, 9.0, 6.75, kWallHeight);
    world.finish();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Segmentation rooms = segmentRooms(world.cells, world.geometry, {});
    const CellIndex    here  = world.geometry.toCell(2.5, 5.5);
    const int          room  = rooms.labels.at<int>(here.y, here.x);
    ViewpointPlanner   planner({}, camera.model);

    Pose2D robot{ 2.5, 3.0, 0.0 };
    Plan   plan;
    for (int step = 0; step < 80; ++step)
    {
        plan = planner.nextCoverageInRoom(coverage, rooms.labels, robot, room);
        if (plan.status != PlanStatus::kViewpoint)
        {
            break;
        }
        robot = look(world, camera, coverage, plan.viewpoint);
        planner.report(coverage, plan.viewpoint.id, true);
    }

    ASSERT_EQ(plan.status, PlanStatus::kDone);
    const auto written_off = [&](double x) {
        return coverage.unobservable(world.geometry.index(world.geometry.toCell(x, 6.82)));
    };
    EXPECT_TRUE(written_off(2.0));
    EXPECT_FALSE(written_off(8.0)) << "the other room is still to be seen";
}

TEST(CameraMount, ReadsHeightPitchHeadingAndFieldOfViewFromTheMount)
{
    // An optical frame (z ahead, x right, y down) 1.2 m up, pitched 30 degrees down and turned
    // 90 degrees left of the base's heading.
    Eigen::Matrix3d optical;
    optical << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0;
    const double      pitch            = std::numbers::pi / 6.0;
    const double      yaw              = std::numbers::pi / 2.0;
    Eigen::Isometry3d base_from_camera = Eigen::Isometry3d::Identity();
    base_from_camera.linear()          = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                                 Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()))
                                    .toRotationMatrix() *
                                optical;
    base_from_camera.translation() = Eigen::Vector3d(0.3, -0.1, 1.2);
    const Intrinsics k{ 600.0, 600.0, 320.0, 240.0, 640, 480 };

    const CameraModel model = cameraModelOf(base_from_camera, k);
    EXPECT_NEAR(model.height, 1.2, 1e-9);   // m
    EXPECT_NEAR(model.pitch, pitch, 1e-9);  // rad
    EXPECT_NEAR(model.yaw, yaw, 1e-9);      // rad
    EXPECT_NEAR(model.horizontal_fov, 2.0 * std::atan(320.0 / 600.0), 1e-9);
    EXPECT_NEAR(model.vertical_fov, 2.0 * std::atan(240.0 / 600.0), 1e-9);
}

TEST(CameraMount, TakesAHeldPoseAgainAsTheSameMountButNotAMovedOne)
{
    const CameraModel held{ .height = 1.2, .pitch = 0.5, .yaw = std::numbers::pi - 0.01 };
    CameraModel       again = held;
    again.height += 0.02;
    again.pitch += 0.03;
    again.yaw = -std::numbers::pi + 0.01;  // The same heading, across the wrap.
    EXPECT_TRUE(sameMount(held, again));

    CameraModel lowered = held;
    lowered.height -= 0.06;
    EXPECT_FALSE(sameMount(held, lowered));
    CameraModel tilted = held;
    tilted.pitch += 0.1;
    EXPECT_FALSE(sameMount(held, tilted));
    CameraModel turned = held;
    turned.yaw         = 0.0;
    EXPECT_FALSE(sameMount(held, turned));
}

TEST(ViewpointPlanner, SeveralGiveNoNumberTwice)
{
    std::set<std::uint32_t> numbers;
    for (const std::uint32_t robot : { 1U, 2U, 3U })
    {
        ViewpointPlanner planner;
        planner.numberFrom(robot, 3);
        for (int look = 0; look < 5; ++look)
        {
            numbers.insert(planner.glance(0.0, 0.0, 0.0).id);
        }
    }
    EXPECT_EQ(numbers.size(), 15U);
    EXPECT_EQ(*numbers.begin(), 1U);
    EXPECT_EQ(*numbers.rbegin(), 15U);
}

}  // namespace
}  // namespace canopy
