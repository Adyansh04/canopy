/**
 * @file test_travel_field.cpp
 * @brief Walking distances and where a robot may stand.
 */

#include <gmock/gmock.h>

#include <cmath>
#include <cstddef>
#include <opencv2/imgproc.hpp>
#include <span>
#include <vector>

#include "canopy/planning/travel_field.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

TEST(TravelField, WalksNoPathThroughAWallItStandsBeside)
{
    // Two rooms sealed from each other by a 0.1 m wall; the robot stands 0.4 m from it, where the
    // odometry drift leaves it.
    cv::Mat            cells(cellsOf(4.0), cellsOf(8.0), CV_8UC1, cv::Scalar(kFree));
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cells.cols, cells.rows };
    cv::rectangle(cells, cv::Rect(0, 0, cells.cols, cells.rows), cv::Scalar(kOccupied), 2);
    cells.colRange(cellsOf(4.0), cellsOf(4.1)).setTo(kOccupied);
    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 3.6, 2.0);
    const std::vector<float>& travel = field.travel();
    EXPECT_TRUE(
        std::isfinite(travel[static_cast<std::size_t>(geometry.index(geometry.toCell(2.0, 2.0)))]));
    EXPECT_FALSE(
        std::isfinite(travel[static_cast<std::size_t>(geometry.index(geometry.toCell(6.0, 2.0)))]));
}

TEST(TravelField, AWalkToAFewCellsIsAsLongAsOneToThemAll)
{
    // A wall with a gap at one end, which the walks to the far side go round.
    cv::Mat            cells(cellsOf(6.0), cellsOf(8.0), CV_8UC1, cv::Scalar(kFree));
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cells.cols, cells.rows };
    cells(cv::Rect(cellsOf(4.0), 0, cellsOf(0.1), cellsOf(4.5))).setTo(kOccupied);
    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 1.0, 1.0);
    std::vector<float> all;
    field.walksFrom(3.0, 1.0, all);

    const auto cell = [&geometry](double x, double y) {
        return geometry.index(geometry.toCell(x, y));
    };
    // Where it starts, near, beyond the wall, one twice, and one in the wall, never reached.
    const std::vector<int> asked = { cell(3.0, 1.0),
                                     cell(2.0, 3.0),
                                     cell(5.5, 1.0),
                                     cell(2.0, 3.0),
                                     cell(4.05, 1.0) };
    for (std::size_t count = 1; count <= asked.size(); ++count)
    {
        std::vector<float> some;
        field.walksFrom(3.0, 1.0, some, std::span(asked).first(count));
        for (const int index : std::span(asked).first(count))
        {
            EXPECT_EQ(some[static_cast<std::size_t>(index)], all[static_cast<std::size_t>(index)]);
        }
    }
    std::vector<float> near;
    field.walksFrom(3.0, 1.0, near, std::span(asked).first(2));
    EXPECT_FALSE(std::isfinite(near[static_cast<std::size_t>(cell(7.5, 0.5))])) << "it ended early";
}

TEST(TravelField, StandsNearestTheMiddleAStepBackFromIt)
{
    cv::Mat            cells(cellsOf(4.0), cellsOf(4.0), CV_8UC1, cv::Scalar(kFree));
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cells.cols, cells.rows };
    cv::rectangle(cells, cv::Rect(0, 0, cells.cols, cells.rows), cv::Scalar(kOccupied), 2);
    TravelField field;
    field.compute(cells, geometry, 0.5, 2.0, 2.0);
    const CellIndex centre = geometry.toCell(2.0, 2.0);
    const int       goal   = field.nearestStandable(centre, 10, 4, 0.5);
    ASSERT_GE(goal, 0);
    EXPECT_EQ(goal % geometry.width, centre.x);
    EXPECT_EQ(goal / geometry.width, centre.y - 4);
    EXPECT_TRUE(field.standable(2.0, 2.0, 0.5));
    // Nothing near a corner has the clearance.
    EXPECT_EQ(field.nearestStandable(geometry.toCell(0.1, 0.1), 2, 0, 0.5), -1);
    EXPECT_FALSE(field.standable(0.1, 0.1, 0.5));
}

TEST(TravelField, StandsInAnAisleNarrowerThanItsLattice)
{
    // A room, and off it a dead-end aisle 1.5 m wide: with 0.7 m to either side its middle 0.1 m
    // is left, between two columns of the lattice's middles.
    constexpr int      kStep = 8;
    cv::Mat            cells(cellsOf(6.0), cellsOf(6.0), CV_8UC1, cv::Scalar(kOccupied));
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cells.cols, cells.rows };
    cells(cv::Rect(cellsOf(0.2), cellsOf(0.2), cellsOf(5.6), cellsOf(2.8))).setTo(kFree);
    cells(cv::Rect(cellsOf(0.4), cellsOf(3.0), cellsOf(1.5), cellsOf(2.8))).setTo(kFree);
    TravelField field;
    field.compute(cells, geometry, 0.5, 3.0, 1.6);
    int in_aisle = 0;
    for (const CellIndex& spot : field.standsOnLattice(kStep, 0.7))
    {
        EXPECT_GE(field.clearance().at<float>(spot.y, spot.x), 0.7F);
        const bool middle = spot.x % kStep == kStep / 2 && spot.y % kStep == kStep / 2;
        in_aisle += static_cast<int>(!middle && spot.y > cellsOf(3.7));
    }
    EXPECT_GE(in_aisle, 3) << "one for every 0.4 m of it";
}

TEST(TravelField, FindsARoomsMostOpenSpotOnlyWhereItCanWalk)
{
    // One 4 x 4 m room labelled 1 with a pillar in its middle, and a sealed room labelled 2.
    cv::Mat            cells(cellsOf(4.0), cellsOf(8.0), CV_8UC1, cv::Scalar(kFree));
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cells.cols, cells.rows };
    cv::rectangle(cells, cv::Rect(0, 0, cells.cols, cells.rows), cv::Scalar(kOccupied), 2);
    cells.colRange(cellsOf(4.0), cellsOf(4.1)).setTo(kOccupied);
    cells(cv::Rect(cellsOf(1.8), cellsOf(1.8), cellsOf(0.4), cellsOf(0.4))).setTo(kOccupied);
    cv::Mat labels(cells.size(), CV_32S, cv::Scalar(1));
    labels.colRange(cellsOf(4.0), cells.cols).setTo(2);
    TravelField field;
    field.compute(cells, geometry, 0.3, 1.0, 1.0);

    const auto spot = field.mostOpenSpot(labels, 1);
    ASSERT_TRUE(spot.has_value());
    // On a diagonal, as far from the walls as from the pillar's corner: t = sqrt(2) (1.8 - t).
    EXPECT_NEAR(spot->clearance_m, 1.05, 0.1);
    EXPECT_FALSE(field.mostOpenSpot(labels, 2).has_value());  // Walled off.
    EXPECT_FALSE(field.mostOpenSpot(labels, 3).has_value());  // No such room.
}

TEST(TravelField, ARoomTooNarrowToStandInIsLookedIntoFromItsOpenSide)
{
    // A 4 x 4 m room labelled 1. Off its right side opens an alcove 0.6 m wide, labelled 2; behind
    // the alcove's far wall lies a room labelled 3, nearer to its end than the first room is.
    cv::Mat            cells(cellsOf(4.0), cellsOf(8.0), CV_8UC1, cv::Scalar(kOccupied));
    const GridGeometry geometry{ kResolution, 0.0, 0.0, cells.cols, cells.rows };
    cv::Mat            labels(cells.size(), CV_32S, cv::Scalar(0));
    const auto         room = [&](double x, double y, double wide, double deep, int label) {
        const cv::Rect floor(cellsOf(x), cellsOf(y), cellsOf(wide), cellsOf(deep));
        cells(floor).setTo(kFree);
        labels(floor).setTo(label);
    };
    room(0.2, 0.2, 3.6, 3.6, 1);
    room(3.8, 1.7, 1.2, 0.6, 2);
    room(5.1, 0.2, 2.7, 3.6, 3);
    TravelField field;
    field.compute(cells, geometry, 0.3, 1.0, 1.0);

    ASSERT_LT(field.mostOpenSpot(labels, 2).value_or(OpenSpot{}).clearance_m, 0.45);
    const auto spot = field.spotBefore(labels, 2, 0.45, 2.0);
    ASSERT_TRUE(spot.has_value());
    EXPECT_EQ(labels.at<int>(spot->y, spot->x), 1);
    // As near as a robot 0.45 m wide to a side fits, its front in the opening.
    EXPECT_NEAR(geometry.centreX(spot->x), 3.8 - std::sqrt((0.45 * 0.45) - (0.3 * 0.3)), 0.06);
    EXPECT_NEAR(geometry.centreY(spot->y), 2.0, 0.35);
    EXPECT_FALSE(field.spotBefore(labels, 2, 0.45, 0.2).has_value());  // None that near.
    EXPECT_FALSE(field.spotBefore(labels, 4, 0.45, 2.0).has_value());  // No such room.
}

TEST(TravelField, KeepsOutOfADoorwayNav2WouldNotPlanThrough)
{
    // The left room's door, 1.2 m, narrowed to 0.9 m: twice the robot radius.
    World narrow = twoRoomsAndACorridor();
    narrow.box(1.9, 1.7, 3.1, 1.8, kWallHeight);
    narrow.box(2.05, 1.7, 2.95, 1.8, 0.0F);
    narrow.finish();
    const World wide = twoRoomsAndACorridor();

    const auto reaches_the_room = [](const World& world) {
        TravelField field;
        field.compute(world.cells, world.geometry, PlannerParams{}.walkClearance(), 1.0, 0.9);
        const CellIndex inside = world.geometry.toCell(1.0, 3.0);
        return std::isfinite(
            field.travel()[static_cast<std::size_t>(world.geometry.index(inside.x, inside.y))]);
    };
    EXPECT_FALSE(reaches_the_room(narrow));
    EXPECT_TRUE(reaches_the_room(wide));
}

}  // namespace
}  // namespace canopy
