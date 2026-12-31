/**
 * @file test_coverage_map.cpp
 * @brief Camera coverage: what a depth frame credits, faces, surfaces and room tallies.
 */

#include <gmock/gmock.h>

#include "canopy/map/coverage_map.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

TEST(CoverageMap, CreditsWhatTheCameraSees)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);

    // Standing in the right room facing +y, towards its far wall.
    const Eigen::Isometry3d  pose  = camera.pose(7.5, 3.0, std::numbers::pi / 2.0);
    const std::vector<float> depth = camera.render(world, pose);
    const DepthImage         image{ depth.data(),
                            camera.intrinsics.width,
                            camera.intrinsics.height,
                            static_cast<std::size_t>(camera.intrinsics.width) };
    EXPECT_GT(coverage.integrate(image, camera.intrinsics, pose), 500U);

    const auto at = [&](double x, double y) {
        return world.geometry.index(world.geometry.toCell(x, y));
    };
    EXPECT_TRUE(coverage.wellSeen(at(7.5, 4.5)));   // 1.5 m ahead: plainly in view.
    EXPECT_FALSE(coverage.wellSeen(at(7.5, 2.5)));  // Behind the camera.
    EXPECT_FALSE(coverage.wellSeen(at(7.5, 3.1)));  // Under the image: the pitch hides it.
    EXPECT_FALSE(coverage.wellSeen(at(5.5, 4.5)));  // Beyond the horizontal field of view.
}

TEST(CoverageMap, WhatWasSeenLongAgoIsUnsearchedToASearch)
{
    const World    world = twoRoomsAndACorridor();
    const Camera   camera;
    CoverageParams params;
    params.max_age_s = 60.0;
    CoverageMap coverage(params);
    coverage.setMap(world.cells, world.geometry);
    const Eigen::Isometry3d  pose  = camera.pose(7.5, 3.0, std::numbers::pi / 2.0);
    const std::vector<float> depth = camera.render(world, pose);
    const DepthImage         image{ depth.data(),
                            camera.intrinsics.width,
                            camera.intrinsics.height,
                            static_cast<std::size_t>(camera.intrinsics.width) };
    coverage.integrate(image, camera.intrinsics, pose, 1000.0);
    const cv::Mat labels(world.cells.size(), CV_32S, cv::Scalar(1));
    const auto    floor_seen = [&](double now_s) {
        return coverage.tally(labels, 1, coverage.freshSince(now_s))[1].floor_seen;
    };
    const int seen = coverage.tally(labels, 1)[1].floor_seen;
    ASSERT_GT(seen, 100);
    EXPECT_EQ(floor_seen(1030.0), seen);
    EXPECT_EQ(floor_seen(1100.0), 0);
    const auto at = [&](double x, double y) {
        return world.geometry.index(world.geometry.toCell(x, y));
    };
    EXPECT_DOUBLE_EQ(coverage.seenAt(at(7.5, 4.5)), 1000.0);
    // Seen again, it is fresh again; a grid SLAM grew keeps the times.
    coverage.integrate(image, camera.intrinsics, pose, 1090.0);
    EXPECT_EQ(floor_seen(1100.0), seen);
    GridGeometry grown = world.geometry;
    grown.width += 20;
    cv::Mat cells(grown.height, grown.width, CV_8UC1, cv::Scalar(kUnknown));
    world.cells.copyTo(cells(cv::Rect(0, 0, world.geometry.width, world.geometry.height)));
    coverage.setMap(cells, grown);
    EXPECT_DOUBLE_EQ(coverage.seenAt(grown.index(grown.toCell(7.5, 4.5))), 1090.0);
}

TEST(CoverageMap, ForgetsATopThatTurnsOutHigherThanItWasSeenAt)
{
    // The table first mapped from its front face alone, 0.2 m short of its real top.
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    Surface table;
    table.id        = 1;
    table.height    = 0.55;
    table.footprint = { { 2.0, 4.0 }, { 3.2, 4.0 }, { 3.2, 4.8 }, { 2.0, 4.8 } };
    coverage.setSurfaces({ table });

    const Eigen::Isometry3d  pose  = camera.pose(2.6, 2.9, std::numbers::pi / 2.0);
    const std::vector<float> depth = camera.render(world, pose);
    coverage.integrate(
        { depth.data(),
          camera.intrinsics.width,
          camera.intrinsics.height,
          static_cast<std::size_t>(camera.intrinsics.width) },
        camera.intrinsics,
        pose);
    const int front = world.geometry.index(world.geometry.toCell(2.6, 4.02));
    ASSERT_TRUE(coverage.surfaceWellSeen(front));  // Its front face, at the height believed.

    table.height = 0.75;
    coverage.setSurfaces({ table });
    EXPECT_FALSE(coverage.surfaceWellSeen(front));
}

TEST(CoverageMap, TellsWhatThePlanWillSeeFromWhatNoPoseCan)
{
    const World world = twoRoomsAndACorridor();
    CoverageMap coverage;
    coverage.setMap(world.cells, world.geometry);
    const std::size_t count = world.geometry.cellCount();
    const auto        planned =
        static_cast<std::size_t>(world.geometry.index(world.geometry.toCell(7.5, 4.5)));
    const auto blind =
        static_cast<std::size_t>(world.geometry.index(world.geometry.toCell(2.5, 3.0)));
    EXPECT_EQ(coverage.statusGrid()[blind], 90);  // Before any plan, all still to see.

    std::vector<std::uint8_t> predicted(2 * count, 0);
    predicted[planned] = 1;
    coverage.setPlanned(predicted);
    const std::vector<std::int8_t> grid = coverage.statusGrid();
    EXPECT_EQ(grid[planned], 90);
    EXPECT_EQ(grid[blind], 99);
}

TEST(CoverageMap, CreditsWallsDespiteLocalisationError)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);

    // Rendered where the robot is; integrated where AMCL believes it is, 0.15 m off.
    const Eigen::Isometry3d  truth    = camera.pose(7.5, 5.0, std::numbers::pi / 2.0);
    const std::vector<float> depth    = camera.render(world, truth);
    Eigen::Isometry3d        believed = truth;
    believed.translation() += Eigen::Vector3d(0.0, -0.15, 0.0);
    coverage.integrate(
        { depth.data(),
          camera.intrinsics.width,
          camera.intrinsics.height,
          static_cast<std::size_t>(camera.intrinsics.width) },
        camera.intrinsics,
        believed);

    // The far wall of the right room, 1.8 m ahead.
    int seen = 0;
    for (int step = 0; step <= 20; ++step)
    {
        const CellIndex cell = world.geometry.toCell(7.0 + (0.05 * step), 6.92);
        seen += static_cast<int>(coverage.wellSeen(world.geometry.index(cell)));
    }
    EXPECT_GE(seen, 15);
}

TEST(CoverageMap, KeepsAWallsCreditWhenSlamRedrawsItACellBack)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Eigen::Isometry3d  pose  = camera.pose(7.5, 5.0, std::numbers::pi / 2.0);
    const std::vector<float> depth = camera.render(world, pose);
    coverage.integrate(
        { depth.data(),
          camera.intrinsics.width,
          camera.intrinsics.height,
          static_cast<std::size_t>(camera.intrinsics.width) },
        camera.intrinsics,
        pose);
    const auto seen_along = [&](double y) {
        int seen = 0;
        for (int step = 0; step <= 20; ++step)
        {
            const CellIndex cell = world.geometry.toCell(7.0 + (0.05 * step), y);
            seen += static_cast<int>(coverage.wellSeen(world.geometry.index(cell)));
        }
        return seen;
    };
    ASSERT_GE(seen_along(6.92), 15);

    // A loop closure redraws the right room's far wall a cell further back, and puts a box in the
    // room behind the camera: the wall keeps its credit, and the box, never seen, earns none.
    cv::Mat         redrawn = world.cells.clone();
    const CellIndex face    = world.geometry.toCell(5.1, 6.92);
    redrawn.row(face.y).colRange(face.x, world.geometry.toCell(10.1, 6.92).x).setTo(kFree);
    const CellIndex box = world.geometry.toCell(8.5, 3.5);
    redrawn(cv::Rect(box.x, box.y, 6, 6)).setTo(kOccupied);
    coverage.setMap(redrawn, world.geometry);
    EXPECT_GE(seen_along(6.97), 15);
    int box_seen = 0;
    for (int y = box.y; y < box.y + 6; ++y)
    {
        for (int x = box.x; x < box.x + 6; ++x)
        {
            box_seen += static_cast<int>(coverage.wellSeen(world.geometry.index(x, y)));
        }
    }
    EXPECT_EQ(box_seen, 0);
    // A box set down on floor the camera saw: its sides were never seen as sides.
    const CellIndex set = world.geometry.toCell(7.4, 5.9);
    ASSERT_TRUE(coverage.wellSeen(world.geometry.index(set)));
    cv::Mat moved = redrawn.clone();
    moved(cv::Rect(set.x, set.y, 6, 6)).setTo(kOccupied);
    coverage.setMap(moved, world.geometry);
    int sides_seen = 0;
    for (int y = set.y; y < set.y + 6; ++y)
    {
        for (int x = set.x; x < set.x + 6; ++x)
        {
            sides_seen += static_cast<int>(coverage.wellSeen(world.geometry.index(x, y)));
        }
    }
    EXPECT_EQ(sides_seen, 0);
}

TEST(CoverageMap, CreditsTheNearSideOfAThinWall)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);

    // In the right room facing the 0.1 m wall to the left room; AMCL believes the robot is
    // 0.15 m closer to it, so every sample lands past the wall's middle.
    const Eigen::Isometry3d  truth    = camera.pose(6.6, 4.5, std::numbers::pi);
    const std::vector<float> depth    = camera.render(world, truth);
    Eigen::Isometry3d        believed = truth;
    believed.translation() += Eigen::Vector3d(-0.15, 0.0, 0.0);
    coverage.integrate(
        { depth.data(),
          camera.intrinsics.width,
          camera.intrinsics.height,
          static_cast<std::size_t>(camera.intrinsics.width) },
        camera.intrinsics,
        believed);

    // The right room's face of the wall is the column at x = 5.05..5.10.
    int near_side = 0;
    int far_side  = 0;
    for (int step = 0; step <= 20; ++step)
    {
        const double y = 4.0 + (0.05 * step);
        near_side += static_cast<int>(
            coverage.wellSeen(world.geometry.index(world.geometry.toCell(5.07, y))));
        far_side += static_cast<int>(
            coverage.wellSeen(world.geometry.index(world.geometry.toCell(5.02, y))));
    }
    EXPECT_GE(near_side, 15);
    EXPECT_EQ(far_side, 0);
}

TEST(CoverageMap, KeepsWhatWasSeenWhenTheMapGrows)
{
    const World  world = twoRoomsAndACorridor();
    const Camera camera;
    CoverageMap  coverage;
    coverage.setMap(world.cells, world.geometry);
    const Eigen::Isometry3d  pose  = camera.pose(2.5, 3.5, std::numbers::pi / 2.0);
    const std::vector<float> depth = camera.render(world, pose);
    coverage.integrate(
        { depth.data(),
          camera.intrinsics.width,
          camera.intrinsics.height,
          static_cast<std::size_t>(camera.intrinsics.width) },
        camera.intrinsics,
        pose);
    const Totals before = totals(coverage);
    int          seen   = -1;
    for (int index = 0; index < static_cast<int>(world.geometry.cellCount()) && seen < 0; ++index)
    {
        if (coverage.kind(index) == TargetKind::kFloor && coverage.wellSeen(index))
        {
            seen = index;
        }
    }
    ASSERT_GE(seen, 0);
    const double seen_x = world.geometry.centreX(seen % world.geometry.width);
    const double seen_y = world.geometry.centreY(seen / world.geometry.width);

    // SLAM adds a metre of unknown on every side: the same cells, 20 further in.
    const int margin = 20;
    cv::Mat   grown(
        world.cells.rows + (2 * margin),
        world.cells.cols + (2 * margin),
        CV_8UC1,
        cv::Scalar(kUnknown));
    world.cells.copyTo(grown(cv::Rect(margin, margin, world.cells.cols, world.cells.rows)));
    const GridGeometry geometry{ kResolution, -1.0, -1.0, grown.cols, grown.rows };
    coverage.setMap(grown, geometry);

    EXPECT_TRUE(coverage.wellSeen(geometry.index(geometry.toCell(seen_x, seen_y))));
    EXPECT_NEAR(totals(coverage).floor_share, before.floor_share, 1e-9);
}

TEST(CoverageMap, SharesLeaveOutWhatWasWrittenOffUnseen)
{
    const World world = twoRoomsAndACorridor();
    CoverageMap coverage;
    coverage.setMap(world.cells, world.geometry);
    const cv::Mat       labels(world.cells.size(), CV_32S, cv::Scalar(1));
    const CoverageTally before = coverage.tally(labels, 1)[1];
    coverage.markUnobservable(world.geometry.index(world.geometry.toCell(1.0, 0.9)));
    const CoverageTally after = coverage.tally(labels, 1)[1];
    EXPECT_EQ(after.floor, before.floor - 1);
    EXPECT_EQ(after.unobservable, before.unobservable + 1);
}

TEST(CoverageMap, CountsASurfacesAttemptsApartFromItsCells)
{
    const World world = twoRoomsAndACorridor();
    CoverageMap coverage;
    coverage.setMap(world.cells, world.geometry);
    const int cell = world.geometry.index(world.geometry.toCell(2.5, 4.4));
    EXPECT_EQ(coverage.countAttempt(cell), 1);
    EXPECT_EQ(coverage.countSurfaceAttempt(cell), 1);
    EXPECT_EQ(coverage.countAttempt(cell), 2);
}

TEST(CoverageMap, ReplaysAPlannersWritesOnTheMapItCopied)
{
    const World world = twoRoomsAndACorridor();
    CoverageMap coverage;
    coverage.setMap(world.cells, world.geometry);
    const int written_off = world.geometry.index(world.geometry.toCell(1.0, 0.9));
    const int visited     = world.geometry.index(world.geometry.toCell(2.5, 4.4));

    CoverageMap planners = coverage;
    planners.startJournal();
    planners.markUnobservable(written_off);
    planners.countAttempt(visited);
    planners.countAttempt(visited);
    planners.setPlanned(std::vector<std::uint8_t>(world.geometry.cellCount(), 1));
    const CoverageJournal journal = planners.takeJournal();
    EXPECT_EQ(journal.marks.size(), 3U);

    EXPECT_FALSE(coverage.unobservable(written_off));
    coverage.replay(journal);
    EXPECT_TRUE(coverage.unobservable(written_off));
    EXPECT_EQ(coverage.statusGrid(), planners.statusGrid());
    // Two visits replayed, so the next is the third: counts are kept, not overwritten.
    EXPECT_EQ(coverage.countAttempt(visited), 3);
}

TEST(CoverageMap, CarriesAJournalOntoAGridThatMoved)
{
    const World world = twoRoomsAndACorridor();
    CoverageMap coverage;
    coverage.setMap(world.cells, world.geometry);
    CoverageMap planners = coverage;
    planners.startJournal();
    // Inside a cell, clear of its edges, where rounding could pick a neighbour.
    planners.markUnobservable(world.geometry.index(world.geometry.toCell(1.01, 0.91)));
    planners.setPlanned(std::vector<std::uint8_t>(world.geometry.cellCount(), 1));
    const CoverageJournal journal    = planners.takeJournal();
    CoverageJournal       marks_only = journal;
    marks_only.planned.reset();

    // The grid grows a metre on every side, so every index now names another cell.
    cv::Mat grown(world.cells.rows + 40, world.cells.cols + 40, CV_8UC1, cv::Scalar(kUnknown));
    world.cells.copyTo(grown(cv::Rect(20, 20, world.cells.cols, world.cells.rows)));
    const GridGeometry wider{ kResolution, -1.0, -1.0, grown.cols, grown.rows };
    coverage.setMap(grown, wider);
    CoverageMap unplanned = coverage;

    coverage.replay(journal);
    unplanned.replay(marks_only);
    EXPECT_TRUE(coverage.unobservable(wider.index(wider.toCell(1.01, 0.91))));
    EXPECT_EQ(
        std::ranges::count_if(*coverage.layers()[2], [](std::uint8_t f) { return f != 0; }),
        1);
    // The planned cells were the old grid's: the next plan sets them.
    EXPECT_EQ(coverage.statusGrid(), unplanned.statusGrid());
}

}  // namespace
}  // namespace canopy
