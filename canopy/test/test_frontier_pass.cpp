/**
 * @file test_frontier_pass.cpp
 * @brief The frontier pass: walking to the edges of the known map until it closes.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "canopy/planning/viewpoint_planner.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

TEST(ViewpointPlanner, SendsTheRobotToTheFrontierThenStops)
{
    World world = twoRoomsAndACorridor();
    // Everything past the left room's wall is still unknown: only the corridor leads on.
    cv::Mat cells = world.cells.clone();
    cells(cv::Rect(cellsOf(5.1), 0, cells.cols - cellsOf(5.1), cells.rows)).setTo(kUnknown);

    ViewpointPlanner planner;
    const Plan       first = planner.nextFrontier(cells, world.geometry, { 1.0, 0.9, 0.0 });
    ASSERT_EQ(first.status, PlanStatus::kViewpoint);
    EXPECT_NEAR(first.viewpoint.x, 4.5, 0.6);
    EXPECT_NEAR(first.viewpoint.y, 0.9, 0.6);
    ASSERT_EQ(first.viewpoint.headings.size(), 1U);
    EXPECT_NEAR(first.viewpoint.headings[0], 0.0, 0.5);  // Facing the unknown.

    const Plan done = planner.nextFrontier(world.cells, world.geometry, { 4.5, 0.9, 0.0 });
    EXPECT_EQ(done.status, PlanStatus::kDone);
}

TEST(ViewpointPlanner, ReachesAFrontierBeforeTheMapHasWalls)
{
    // SLAM's first map: 3 x 2 m of free floor around the robot, unknown all round, no walls yet.
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cellsOf(10.0), cellsOf(10.0) };
    cv::Mat            cells(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kUnknown));
    cells(cv::Rect(cellsOf(3.5), cellsOf(4.0), cellsOf(3.0), cellsOf(2.0))) = kFree;

    ViewpointPlanner planner;
    const Plan       plan = planner.nextFrontier(cells, geometry, { 5.0, 5.0, 0.0 });
    ASSERT_EQ(plan.status, PlanStatus::kViewpoint) << plan.reason;
    const CellIndex goal = geometry.toCell(plan.viewpoint.x, plan.viewpoint.y);
    EXPECT_EQ(cells.at<std::uint8_t>(goal.y, goal.x), kFree);
}

TEST(ViewpointPlanner, LooksAllRoundWhereTheMapHasNotTakenInTheLastVisit)
{
    // SLAM's first map, which it grows only once the robot has moved or turned far enough.
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cellsOf(10.0), cellsOf(10.0) };
    cv::Mat            cells(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kUnknown));
    cells(cv::Rect(cellsOf(3.5), cellsOf(4.0), cellsOf(3.0), cellsOf(2.0))) = kFree;
    CoverageMap coverage;
    coverage.setMap(cells, geometry);
    const Pose2D        robot{ 5.0, 5.0, 0.0 };
    const PlannerParams params;

    ViewpointPlanner planner(params);
    EXPECT_FALSE(planner.awaitingMap());
    const Plan first = planner.nextFrontier(cells, geometry, robot);
    ASSERT_EQ(first.status, PlanStatus::kViewpoint) << first.reason;
    EXPECT_EQ(first.viewpoint.headings.size(), 1U);
    planner.report(coverage, first.viewpoint.id, true);
    EXPECT_TRUE(planner.awaitingMap());

    // The map unchanged, the same spot again: this time facing all round from it.
    const Plan again = planner.nextFrontier(cells, geometry, robot);
    ASSERT_EQ(again.status, PlanStatus::kViewpoint) << again.reason;
    EXPECT_NEAR(again.viewpoint.x, first.viewpoint.x, 0.1);
    EXPECT_NEAR(again.viewpoint.y, first.viewpoint.y, 0.1);
    EXPECT_EQ(again.viewpoint.headings.size(), static_cast<std::size_t>(params.max_headings));
    planner.report(coverage, again.viewpoint.id, true);

    // Two visits, one judged: the first waits for a map that has taken it in, so the frontier is
    // still offered.
    const Plan third = planner.nextFrontier(cells, geometry, robot);
    ASSERT_EQ(third.status, PlanStatus::kViewpoint) << third.reason;
    EXPECT_NEAR(third.viewpoint.x, first.viewpoint.x, 0.1);
    EXPECT_NEAR(third.viewpoint.y, first.viewpoint.y, 0.1);

    // Judged once the map has changed: that spot is not offered again.
    planner.mapUpdated();
    EXPECT_FALSE(planner.awaitingMap());
    const Plan after = planner.nextFrontier(cells, geometry, robot);
    if (after.status == PlanStatus::kViewpoint)
    {
        EXPECT_GT(
            std::hypot(after.viewpoint.x - first.viewpoint.x, after.viewpoint.y - first.viewpoint.y),
            0.75);
    }
}

TEST(ViewpointPlanner, LooksPastTheGapsBetweenBeamsInAYoungMap)
{
    // SLAM after one sweep: known all round the robot to 1.5 m, then only along beams 5 deg apart
    // out to 4.5 m, a wall at 4.6 m ahead; unknown between the beams.
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cellsOf(12.0), cellsOf(12.0) };
    cv::Mat            cells(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kUnknown));
    const cv::Point    robot(cellsOf(6.0), cellsOf(6.0));
    cv::circle(cells, robot, cellsOf(1.5), cv::Scalar(kFree), cv::FILLED);
    for (int degrees = 0; degrees < 360; degrees += 5)
    {
        const double angle = degrees * std::numbers::pi / 180.0;
        cv::line(
            cells,
            robot,
            robot + cv::Point(
                        static_cast<int>(std::lround(cellsOf(4.5) * std::cos(angle))),
                        static_cast<int>(std::lround(cellsOf(4.5) * std::sin(angle)))),
            cv::Scalar(kFree));
    }
    cv::line(
        cells,
        { cellsOf(10.6), cellsOf(4.0) },
        { cellsOf(10.6), cellsOf(8.0) },
        cv::Scalar(kOccupied),
        2);

    ViewpointPlanner planner;
    const Plan       plan = planner.nextFrontier(cells, geometry, { 6.0, 6.0, 0.0 });
    ASSERT_EQ(plan.status, PlanStatus::kViewpoint) << plan.reason;
    // Out towards the edge of what is known, not a step from where the robot already stands.
    EXPECT_GT(std::hypot(plan.viewpoint.x - 6.0, plan.viewpoint.y - 6.0), 2.0);
}

TEST(ViewpointPlanner, LeavesThePocketBehindASofaToTheCamera)
{
    // Everything mapped but a 1 x 1 m shadow behind a sofa: a frontier, and nothing beyond it.
    World world = twoRoomsAndACorridor();
    world.box(2.0, 5.2, 4.0, 5.8, 0.8F);  // The sofa, its back 1 m off the wall.
    world.finish();
    cv::Mat cells                                                           = world.cells.clone();
    cells(cv::Rect(cellsOf(2.5), cellsOf(5.8), cellsOf(1.0), cellsOf(1.0))) = kUnknown;

    ViewpointPlanner planner;
    const Plan       plan = planner.nextFrontier(cells, world.geometry, { 1.0, 0.9, 0.0 });
    EXPECT_EQ(plan.status, PlanStatus::kDone) << plan.reason;
}

TEST(ViewpointPlanner, LeavesAShadowItHasLookedIntoFromNearby)
{
    // An armchair and a tall cabinet box in a corner the LiDAR cannot see into.
    World world;
    world.heights = cv::Mat(cellsOf(5.7), cellsOf(6.2), CV_32F, cv::Scalar(kWallHeight));
    world.box(0.1, 0.1, 6.1, 5.6, 0.0F);
    world.box(2.0, 3.0, 4.0, 3.6, 0.8F);  // The armchair.
    world.box(4.0, 3.0, 4.6, 5.6, 2.0F);  // The cabinet.
    world.finish();
    cv::Mat cells                                                           = world.cells.clone();
    cells(cv::Rect(cellsOf(2.0), cellsOf(3.6), cellsOf(2.0), cellsOf(2.0))) = kUnknown;
    CoverageMap coverage;
    coverage.setMap(cells, world.geometry);
    PlannerParams params;
    params.min_frontier_unknown = 1.0;  // As when the shadow joins the unknown outside the walls.
    const Pose2D robot{ 1.0, 1.0, 0.0 };

    ViewpointPlanner planner(params);
    const Plan       first = planner.nextFrontier(cells, world.geometry, robot);
    ASSERT_EQ(first.status, PlanStatus::kViewpoint);
    planner.report(coverage, first.viewpoint.id, true);
    // Until SLAM has folded in what the robot saw from there, the frontier still counts.
    EXPECT_EQ(planner.nextFrontier(cells, world.geometry, robot).status, PlanStatus::kViewpoint);
    planner.mapUpdated();
    const Plan after = planner.nextFrontier(cells, world.geometry, robot);
    EXPECT_EQ(after.status, PlanStatus::kDone) << after.reason;

    // Near, but only across the armchair: still worth the walk.
    ViewpointPlanner across(params);
    across.recordPose({ 2.5, 2.7, 0.0 });
    across.mapUpdated();
    EXPECT_EQ(across.nextFrontier(cells, world.geometry, robot).status, PlanStatus::kViewpoint);
}

TEST(ViewpointPlanner, EndsTheFrontierPassWhenVisitsStopGrowingTheMap)
{
    // One room with eight unknown pockets, each a frontier worth a walk.
    World world;
    world.heights = cv::Mat(cellsOf(12.0), cellsOf(12.0), CV_32F, cv::Scalar(kWallHeight));
    world.box(0.1, 0.1, 11.9, 11.9, 0.0F);
    world.finish();
    std::vector<cv::Point2d> pockets;
    for (const double x : { 0.8, 3.8, 6.8, 9.4 })
    {
        for (const double y : { 1.0, 5.0 })
        {
            pockets.emplace_back(x, y);
        }
    }
    const auto pocket = [](const cv::Point2d& corner) {
        return cv::Rect(cellsOf(corner.x), cellsOf(corner.y), cellsOf(2.2), cellsOf(2.2));
    };
    cv::Mat cells = world.cells.clone();
    for (const cv::Point2d& corner : pockets)
    {
        cells(pocket(corner)) = kUnknown;
    }
    CoverageMap coverage;
    coverage.setMap(cells, world.geometry);
    const Pose2D robot{ 6.0, 10.5, 0.0 };

    PlannerParams params;
    params.frontier_stall_visits = 5;
    params.min_frontier_growth   = 2.0;

    // Five visits that reveal nothing, and the pass is over.
    ViewpointPlanner stalled(params);
    for (int visit = 0; visit < 5; ++visit)
    {
        const Plan plan = stalled.nextFrontier(cells, world.geometry, robot);
        ASSERT_EQ(plan.status, PlanStatus::kViewpoint) << visit;
        stalled.report(coverage, plan.viewpoint.id, true);
    }
    const Plan last = stalled.nextFrontier(cells, world.geometry, robot);
    EXPECT_EQ(last.status, PlanStatus::kDone) << last.reason;

    // Each visit revealing the pocket it went to keeps it going.
    ViewpointPlanner growing(params);
    cv::Mat          revealed = cells.clone();
    for (int visit = 0; visit < 5; ++visit)
    {
        const Plan plan = growing.nextFrontier(revealed, world.geometry, robot);
        ASSERT_EQ(plan.status, PlanStatus::kViewpoint) << visit;
        growing.report(coverage, plan.viewpoint.id, true);
        const auto nearest = std::ranges::min_element(pockets, {}, [&](const cv::Point2d& c) {
            return std::hypot(c.x + 1.1 - plan.viewpoint.x, c.y + 1.1 - plan.viewpoint.y);
        });
        revealed(pocket(*nearest)) = kFree;
    }
    EXPECT_EQ(growing.nextFrontier(revealed, world.geometry, robot).status, PlanStatus::kViewpoint);

    // Walks navigation could not finish are not visits: four of them and one that revealed
    // nothing leave the pass going.
    ViewpointPlanner refused(params);
    for (int visit = 0; visit < 5; ++visit)
    {
        const Plan plan = refused.nextFrontier(cells, world.geometry, robot);
        ASSERT_EQ(plan.status, PlanStatus::kViewpoint) << visit;
        refused.report(coverage, plan.viewpoint.id, visit == 4);
    }
    EXPECT_EQ(refused.nextFrontier(cells, world.geometry, robot).status, PlanStatus::kViewpoint);
}

TEST(ViewpointPlanner, KeepsGoingWhereTheMapLeadsOnAfterVisitsStall)
{
    // Four visits to one room's corners add next to nothing while a corridor, never walked, leads
    // on to the unexplored half.
    World world;
    world.heights = cv::Mat(cellsOf(8.2), cellsOf(16.2), CV_32F, cv::Scalar(kWallHeight));
    world.box(0.1, 0.1, 6.0, 8.1, 0.0F);
    world.box(6.0, 3.0, 16.1, 5.0, 0.0F);   // The corridor.
    world.box(10.0, 0.1, 16.1, 8.1, 0.0F);  // The room at its end.
    world.finish();
    cv::Mat cells                                                           = world.cells.clone();
    cells(cv::Rect(cellsOf(8.0), 0, cells.cols - cellsOf(8.0), cells.rows)) = kUnknown;
    for (const double y : { 0.1, 3.0, 5.9 })  // Pockets behind furniture along the west wall.
    {
        cells(cv::Rect(cellsOf(0.1), cellsOf(y), cellsOf(2.2), cellsOf(2.2))) = kUnknown;
    }
    CoverageMap coverage;
    coverage.setMap(cells, world.geometry);
    const Pose2D robot{ 2.5, 4.0, 0.0 };

    PlannerParams params;
    params.frontier_seen_radius = 0.0;  // Only the way-on rule may take the corridor off the list.
    ViewpointPlanner planner(params);
    for (int visit = 0; visit < 4; ++visit)
    {
        const Plan plan = planner.nextFrontier(cells, world.geometry, robot);
        ASSERT_EQ(plan.status, PlanStatus::kViewpoint) << visit;
        EXPECT_LT(plan.viewpoint.x, 6.0) << visit;  // The pockets, near and cheap, come first.
        planner.report(coverage, plan.viewpoint.id, true);
    }
    const Plan corridor = planner.nextFrontier(cells, world.geometry, robot);
    ASSERT_EQ(corridor.status, PlanStatus::kViewpoint) << corridor.reason;
    EXPECT_GT(corridor.viewpoint.x, 6.0);

    // Stood at: until SLAM has caught up with what the robot saw there, it waits rather than
    // ending the pass; then, with still nothing new, that was the last way on.
    planner.report(coverage, corridor.viewpoint.id, true);
    EXPECT_EQ(planner.nextFrontier(cells, world.geometry, robot).status, PlanStatus::kUnavailable);
    planner.mapUpdated();
    EXPECT_EQ(planner.nextFrontier(cells, world.geometry, robot).status, PlanStatus::kDone);
}

}  // namespace
}  // namespace canopy
