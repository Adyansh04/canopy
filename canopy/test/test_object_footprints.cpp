/**
 * @file test_object_footprints.cpp
 * @brief Fitting each floor object's box to the map's outline of it.
 */

#include <gmock/gmock.h>

#include <tuple>

#include "canopy/objects/object_map.hpp"

namespace canopy
{
namespace
{

TEST(MapFit, TakesTheOutlineTheMapShowsUnderEachObject)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 80 };
    cv::Mat            furniture(geometry.height, geometry.width, CV_8UC1, cv::Scalar(0));
    const auto         blob = [&](double x0, double y0, double x1, double y1) {
        furniture(cv::Rect(
            geometry.toCell(x0, y0).x,
            geometry.toCell(x0, y0).y,
            geometry.toCell(x1, y1).x - geometry.toCell(x0, y0).x,
            geometry.toCell(x1, y1).y - geometry.toCell(x0, y0).y)) = 255;
    };
    blob(2.0, 1.0, 4.0, 2.0);  // A table.
    blob(2.5, 2.3, 3.0, 2.8);  // A chair.
    blob(0.5, 0.5, 1.5, 1.5);  // Two nightstands side by side, one blob in the map.
    blob(0.3, 2.5, 2.0, 3.8);  // A bed, under something much smaller.

    const auto object = [](int id, double x, double y, double sx, double sy, int support = 0) {
        MappedObject out;
        out.id         = id;
        out.box_centre = { x, y };
        out.box_size   = { sx, sy };
        out.support    = support;
        return out;
    };
    const std::vector<MappedObject> objects{
        object(1, 3.2, 1.6, 1.6, 0.7),     // The table, fused from its near half.
        object(2, 2.75, 2.55, 0.3, 0.3),   // The chair.
        object(3, 3.0, 1.5, 0.1, 0.1, 1),  // A mug on the table.
        object(4, 0.8, 1.0, 0.4, 0.8),     // The nightstands, each taking its half.
        object(5, 1.2, 1.0, 0.4, 0.8),
        object(6, 1.2, 3.1, 0.3, 0.3),  // A bin on a far bigger blob.
    };
    const std::map<int, Footprint> fitted = fitToMap(objects, furniture, geometry);

    ASSERT_TRUE(fitted.contains(1));
    EXPECT_NEAR(fitted.at(1).centre.x(), 3.0, 0.05);
    EXPECT_NEAR(fitted.at(1).centre.y(), 1.5, 0.05);
    EXPECT_NEAR(fitted.at(1).size.x(), 2.0, 0.06);
    EXPECT_NEAR(fitted.at(1).size.y(), 1.0, 0.06);
    ASSERT_TRUE(fitted.contains(2));
    EXPECT_NEAR(fitted.at(2).size.x(), 0.5, 0.06);
    EXPECT_FALSE(fitted.contains(3));
    ASSERT_TRUE(fitted.contains(4));
    ASSERT_TRUE(fitted.contains(5));
    EXPECT_NEAR(fitted.at(4).centre.x(), 0.75, 0.05);
    EXPECT_NEAR(fitted.at(5).centre.x(), 1.25, 0.05);
    EXPECT_NEAR(fitted.at(4).size.x(), 0.5, 0.06);
    EXPECT_FALSE(fitted.contains(6));
}

TEST(MapFit, SplitsATableFromTheChairsPushedUnderIt)
{
    // The scan band sees a table and the chairs against it as one blob.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 80 };
    cv::Mat            furniture(geometry.height, geometry.width, CV_8UC1, cv::Scalar(0));
    const auto         blob = [&](double x0, double y0, double x1, double y1) {
        const CellIndex low  = geometry.toCell(x0, y0);
        const CellIndex high = geometry.toCell(x1, y1);
        furniture(cv::Rect(low.x, low.y, high.x - low.x, high.y - low.y)) = 255;
    };
    blob(2.0, 1.0, 4.0, 2.0);  // The table.
    blob(2.5, 2.0, 3.0, 2.5);  // A chair on one side...
    blob(3.2, 0.5, 3.7, 1.0);  // ...and one on the other.
    const auto object = [](int id, double x, double y, double sx, double sy) {
        MappedObject out;
        out.id         = id;
        out.box_centre = { x, y };
        out.box_size   = { sx, sy };
        return out;
    };
    // The table fused from its near end only; the chairs about right.
    const std::map<int, Footprint> fitted = fitToMap(
        { object(1, 3.4, 1.5, 1.2, 0.8),
          object(2, 2.75, 2.25, 0.4, 0.4),
          object(3, 3.45, 0.75, 0.4, 0.4) },
        furniture,
        geometry);

    ASSERT_TRUE(fitted.contains(1));
    EXPECT_NEAR(fitted.at(1).centre.x(), 3.0, 0.05);
    EXPECT_NEAR(fitted.at(1).size.x(), 2.0, 0.06);
    EXPECT_NEAR(fitted.at(1).size.y(), 1.0, 0.06);
    // A chair may take a sliver of table edge nearer its box than the table's: still a chair.
    ASSERT_TRUE(fitted.contains(2));
    EXPECT_NEAR(fitted.at(2).centre.y(), 2.25, 0.05);
    EXPECT_LT(fitted.at(2).size.x(), 0.7);
    ASSERT_TRUE(fitted.contains(3));
    EXPECT_NEAR(fitted.at(3).centre.y(), 0.75, 0.05);
    EXPECT_LT(fitted.at(3).size.x(), 0.7);
}

TEST(MapFit, GivesNobodyThePlacesSomethingHasLeft)
{
    // A saved map shows a table and two chairs as one blob, as they stood when it was made.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 80 };
    cv::Mat            furniture(geometry.height, geometry.width, CV_8UC1, cv::Scalar(0));
    const auto         blob = [&](double x0, double y0, double x1, double y1) {
        const CellIndex low  = geometry.toCell(x0, y0);
        const CellIndex high = geometry.toCell(x1, y1);
        furniture(cv::Rect(low.x, low.y, high.x - low.x, high.y - low.y)) = 255;
    };
    blob(2.0, 1.0, 4.0, 2.0);  // The table.
    blob(2.5, 2.0, 3.0, 2.5);  // A chair on one side...
    blob(3.2, 0.5, 3.7, 1.0);  // ...and one on the other.
    const auto object = [](int id, double x, double y, double sx, double sy) {
        MappedObject out;
        out.id         = id;
        out.box_centre = { x, y };
        out.box_size   = { sx, sy };
        return out;
    };
    const MappedObject table = object(1, 3.0, 1.5, 1.9, 0.9);
    MappedObject       gone  = object(2, 2.75, 2.25, 0.5, 0.5);
    gone.state               = ObjectState::kRemoved;
    // The other one was found again across the room.
    MappedObject  moved = object(3, 5.0, 3.0, 0.4, 0.4);
    ExpectedPlace left;
    left.why = ExpectedPlace::Why::kStoodHere;
    left.box = { { 3.45, 0.75 }, { 0.5, 0.5 }, 0.0 };
    moved.expected.push_back(left);

    std::map<int, Footprint> fitted = fitToMap({ table, gone, moved }, furniture, geometry);
    ASSERT_TRUE(fitted.contains(1));
    EXPECT_NEAR(fitted.at(1).centre.y(), 1.5, 0.05);
    EXPECT_NEAR(fitted.at(1).size.y(), 1.0, 0.06);
    EXPECT_FALSE(fitted.contains(2));
    EXPECT_FALSE(fitted.contains(3));

    // A stool put where the first chair stood has the cells there.
    const MappedObject stool = object(4, 2.8, 2.2, 0.35, 0.35);
    fitted                   = fitToMap({ table, gone, moved, stool }, furniture, geometry);
    ASSERT_TRUE(fitted.contains(4));
    EXPECT_NEAR(fitted.at(4).centre.y(), 2.25, 0.08);
    EXPECT_NEAR(fitted.at(1).size.y(), 1.0, 0.06);

    // With the table gone as well, what is left of it does not go to the stool.
    MappedObject carried = table;
    carried.state        = ObjectState::kRemoved;
    fitted               = fitToMap({ carried, gone, moved, stool }, furniture, geometry);
    ASSERT_TRUE(fitted.contains(4));
    EXPECT_LT(fitted.at(4).size.y(), 0.6);
}

TEST(MapFit, LeavesATableSetByHandItsCellsAndTheChairItsOwn)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 80 };
    cv::Mat            furniture(geometry.height, geometry.width, CV_8UC1, cv::Scalar(0));
    const auto         blob = [&](double x0, double y0, double x1, double y1) {
        const CellIndex low  = geometry.toCell(x0, y0);
        const CellIndex high = geometry.toCell(x1, y1);
        furniture(cv::Rect(low.x, low.y, high.x - low.x, high.y - low.y)) = 255;
    };
    blob(2.0, 1.0, 4.0, 2.0);  // The table...
    blob(2.5, 2.0, 3.0, 2.5);  // ...and the chair against it, one blob.
    MappedObject table;
    table.id         = 1;
    table.box_centre = { 3.0, 1.5 };
    table.box_size   = { 2.0, 1.0 };
    table.box_pinned = true;
    MappedObject chair;
    chair.id                              = 2;
    chair.box_centre                      = { 2.75, 2.25 };
    chair.box_size                        = { 0.4, 0.4 };
    const std::map<int, Footprint> fitted = fitToMap({ table, chair }, furniture, geometry);

    EXPECT_FALSE(fitted.contains(1));
    ASSERT_TRUE(fitted.contains(2));
    EXPECT_NEAR(fitted.at(2).centre.y(), 2.25, 0.05);
    EXPECT_LT(fitted.at(2).size.x(), 0.7);
}

TEST(MapFit, GivesACounterItsBackRatherThanTheStoveBesideIt)
{
    // A counter and the stove at its end, one blob; the counter fused from its front 0.3 m only.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 60 };
    cv::Mat            furniture(geometry.height, geometry.width, CV_8UC1, cv::Scalar(0));
    furniture(cv::Rect(20, 20, 52, 13)) = 255;
    furniture(cv::Rect(72, 20, 15, 14)) = 255;
    const auto object                   = [](int id, double x, double y, double sx, double sy) {
        MappedObject out;
        out.id         = id;
        out.box_centre = { x, y };
        out.box_size   = { sx, sy };
        return out;
    };
    const std::map<int, Footprint> fitted = fitToMap(
        { object(1, 2.3, 1.15, 2.6, 0.3), object(2, 3.97, 1.34, 0.74, 0.68) },
        furniture,
        geometry);

    ASSERT_TRUE(fitted.contains(1));
    EXPECT_NEAR(fitted.at(1).size.y(), 0.65, 0.06);
    ASSERT_TRUE(fitted.contains(2));
    EXPECT_NEAR(fitted.at(2).centre.x(), 3.97, 0.06);
    EXPECT_NEAR(fitted.at(2).size.x(), 0.75, 0.12);
}

TEST(MapFit, TakesTheMapsOutlineForABoxThatDriftedOverFreeFloor)
{
    // A crate against a wall whose voxels SLAM smeared 2.3 m along the floor beside it.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 80, 60 };
    cv::Mat            plan(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kFree));
    cv::Mat            furniture(plan.size(), CV_8UC1, cv::Scalar(0));
    plan(cv::Rect(60, 10, 11, 22)).setTo(kOccupied);
    furniture(cv::Rect(60, 10, 11, 22)).setTo(255);
    MappedObject crate;
    crate.id         = 1;
    crate.box_centre = { 3.0, 1.1 };
    crate.box_size   = { 1.2, 2.3 };

    EXPECT_FALSE(fitToMap({ crate }, furniture, geometry).contains(1));
    const std::map<int, Footprint> fitted = fitToMap({ crate }, furniture, geometry, {}, plan);
    ASSERT_TRUE(fitted.contains(1));
    EXPECT_NEAR(fitted.at(1).size.x(), 0.55, 0.06);
    EXPECT_NEAR(fitted.at(1).size.y(), 1.1, 0.06);
}

TEST(MapFit, KeepsAPlantsBoxOverTheFloorItsLeavesCover)
{
    // The scan sees a plant's pot, the camera its leaves out over the floor round it.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 60, 60 };
    cv::Mat            plan(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kFree));
    cv::Mat            furniture(plan.size(), CV_8UC1, cv::Scalar(0));
    plan(cv::Rect(28, 28, 3, 3)).setTo(kOccupied);
    furniture(cv::Rect(28, 28, 3, 3)).setTo(255);
    MappedObject plant;
    plant.id         = 1;
    plant.box_centre = { 1.475, 1.475 };
    plant.box_size   = { 0.7, 0.66 };
    EXPECT_FALSE(fitToMap({ plant }, furniture, geometry, {}, plan).contains(1));
}

TEST(MapFit, MovesEachSideToWhereTheObjectEnds)
{
    // A chair out on the floor whose blob the scan blurred a cell wider all round, and a counter
    // the wall's band cut 0.15 m short of its wall; both fitted to exactly what the blobs gave.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 80, 60 };
    cv::Mat            plan(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kFree));
    cv::Mat            walls(plan.size(), CV_8UC1, cv::Scalar(0));
    plan.rowRange(50, 53).setTo(kOccupied);
    walls.rowRange(50, 53).setTo(255);
    plan(cv::Rect(19, 36, 34, 14)).setTo(kOccupied);  // The counter, y 1.80-2.50.
    plan(cv::Rect(59, 9, 12, 12)).setTo(kOccupied);   // The chair, x 2.95-3.55.
    std::map<int, Footprint> fitted{
        { 1, { { 1.8, 2.075 }, { 1.7, 0.55 }, 0.0 } },
        { 2, { { 3.25, 0.75 }, { 0.6, 0.6 }, 0.0 } },
    };
    settleSides(fitted, plan, walls, geometry);

    EXPECT_NEAR(fitted.at(1).size.y(), 0.65, 1e-6);  // In at the front, back to the wall.
    EXPECT_NEAR(fitted.at(1).centre.y(), 2.175, 1e-6);
    EXPECT_NEAR(fitted.at(2).size.x(), 0.5, 1e-6);
    EXPECT_NEAR(fitted.at(2).size.y(), 0.5, 1e-6);
}

TEST(MapFit, LeavesTheWallAWardrobeStandsAgainst)
{
    // The floor plan fuses a wardrobe to a thick stretch of wall that runs on 3 m past it.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 80 };
    cv::Mat            furniture(geometry.height, geometry.width, CV_8UC1, cv::Scalar(0));
    furniture(cv::Rect(20, 10, 34, 22)) = 255;  // The wardrobe, 1.7 x 1.1 m.
    furniture(cv::Rect(20, 32, 94, 7))  = 255;  // The wall behind it, 4.7 m.
    MappedObject wardrobe;
    wardrobe.id         = 1;
    wardrobe.box_centre = { 1.9, 1.05 };  // Its front half only, as the camera saw it.
    wardrobe.box_size   = { 1.6, 0.5 };

    // The wall adds to its share: let the area through to see where the box stops.
    MapFitParams params;
    params.max_growth                     = 5.0;
    const std::map<int, Footprint> fitted = fitToMap({ wardrobe }, furniture, geometry, params);
    ASSERT_TRUE(fitted.contains(1));
    EXPECT_LT(fitted.at(1).size.x(), 1.6 + 2.0 + 0.06);  // At most a metre either side...
    EXPECT_GT(fitted.at(1).size.y(), 1.0);               // ...and back to the wall.
}

}  // namespace
}  // namespace canopy
