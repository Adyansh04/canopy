/**
 * @file test_grid.cpp
 * @brief The grid helpers: the walls' axis, carrying layers onto a new grid, keep-out masks and boxes.
 */

#include <gmock/gmock.h>

#include <cstdint>
#include <numbers>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{
namespace
{

/// Folded difference of two wall axes, rad: 89 deg and 1 deg are 2 deg apart.
double axisError(double a, double b)
{
    const double d = std::abs(std::remainder(a - b, std::numbers::pi / 2.0));
    return d;
}

/// A 6 x 4 m room's walls, 0.1 m thick, turned by @p yaw about the grid's middle.
cv::Mat turnedRoom(double yaw)
{
    cv::Mat           cells(200, 200, CV_8UC1, cv::Scalar(kFree));
    const cv::Point2f centre(100.0F, 100.0F);
    const auto        corners = [&](double half_x, double half_y) {
        std::vector<cv::Point> out;
        for (const auto& [sx, sy] : { std::pair{ -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } })
        {
            const double x = sx * half_x;
            const double y = sy * half_y;
            out.emplace_back(
                static_cast<int>(std::lround(centre.x + (x * std::cos(yaw)) - (y * std::sin(yaw)))),
                static_cast<int>(std::lround(centre.y + (x * std::sin(yaw)) + (y * std::cos(yaw)))));
        }
        return out;
    };
    cv::fillConvexPoly(cells, corners(62.0, 42.0), cv::Scalar(kOccupied));
    cv::fillConvexPoly(cells, corners(60.0, 40.0), cv::Scalar(kFree));
    return cells;
}

TEST(Grid, FindsTheWallsAxis)
{
    for (const double degrees : { 0.0, 12.0, 30.0, 45.0, 80.0 })
    {
        const double yaw = degrees * std::numbers::pi / 180.0;
        EXPECT_LT(axisError(dominantAxis(turnedRoom(yaw)), yaw), 2.0 * std::numbers::pi / 180.0)
            << degrees << " deg";
    }
}

TEST(Grid, CarriesALayerOntoAGrownAndShiftedGrid)
{
    const GridGeometry from{ 0.05, 0.0, 0.0, 4, 3 };
    std::vector<int>   layer(from.cellCount());
    for (std::size_t i = 0; i < layer.size(); ++i)
    {
        layer[i] = static_cast<int>(i) + 1;
    }
    // Two cells more on the left and one below: the old cell (0, 0) is now (2, 1).
    const GridGeometry     to{ 0.05, -0.10, -0.05, 7, 5 };
    const std::vector<int> out = remapLayer(layer, from, to, 0);
    EXPECT_EQ(out[static_cast<std::size_t>(to.index(2, 1))], layer[0]);
    EXPECT_EQ(
        out[static_cast<std::size_t>(to.index(5, 3))],
        layer[static_cast<std::size_t>(from.index(3, 2))]);
    EXPECT_EQ(out[static_cast<std::size_t>(to.index(0, 0))], 0);
    EXPECT_EQ(out[static_cast<std::size_t>(to.index(6, 4))], 0);
}

TEST(Grid, FindsACellOnAGrownShiftedAndShrunkGrid)
{
    const GridGeometry from{ 0.05, 0.0, 0.0, 4, 3 };
    // Two cells more on the left and one below: the old cell (0, 0) is now (2, 1).
    const GridGeometry to{ 0.05, -0.10, -0.05, 7, 5 };
    EXPECT_EQ(remapIndex(from.index(0, 0), from, to), to.index(2, 1));
    EXPECT_EQ(remapIndex(from.index(3, 2), from, to), to.index(5, 3));
    // A grid that lost its first column no longer has that column's cells.
    const GridGeometry shrunk{ 0.05, 0.05, 0.0, 3, 3 };
    EXPECT_EQ(remapIndex(from.index(0, 1), from, shrunk), -1);
    EXPECT_EQ(remapIndex(from.index(1, 1), from, shrunk), shrunk.index(0, 1));
    EXPECT_EQ(remapIndex(-1, from, to), -1);
    EXPECT_EQ(remapIndex(static_cast<int>(from.cellCount()), from, to), -1);
    EXPECT_EQ(remapIndex(0, GridGeometry{}, to), -1);  // No map yet.
}

TEST(Grid, MasksOutWhatAKeepOutMaskHoldsOnItsOwnGrid)
{
    const GridGeometry geometry{ 1.0, 0.0, 0.0, 4, 2 };
    cv::Mat            cells(2, 4, CV_8UC1, cv::Scalar(kFree));
    cells.at<std::uint8_t>(1, 3) = kUnknown;
    // One row of 1 m cells, its right half kept out; the cells' second row lies off it.
    const GridGeometry             mask_geometry{ 1.0, 0.0, 0.0, 4, 1 };
    const std::vector<std::int8_t> mask{ 0, -1, 100, 100 };
    const cv::Mat                  out = maskedOut(cells, geometry, mask, mask_geometry, 100);
    EXPECT_EQ(out.at<std::uint8_t>(0, 1), kFree);
    EXPECT_EQ(out.at<std::uint8_t>(0, 2), kOccupied);
    EXPECT_EQ(out.at<std::uint8_t>(0, 3), kOccupied);
    EXPECT_EQ(out.at<std::uint8_t>(1, 2), kFree);
    EXPECT_EQ(out.at<std::uint8_t>(1, 3), kUnknown);
    EXPECT_EQ(cells.at<std::uint8_t>(0, 2), kFree);  // The input is left as it was.
    // A mask that does not fill its own grid is no mask.
    const std::vector<std::int8_t> short_mask{ 100 };
    EXPECT_EQ(
        cv::countNonZero(maskedOut(cells, geometry, short_mask, mask_geometry, 100) != cells),
        0);
}

TEST(Grid, FillsAGrownTurnedBox)
{
    // 2 x 1 m at (1, 2) turned a quarter, grown 0.5 m: 2 m along x, 3 m along y.
    const Footprint box{ { 1.0, 2.0 }, { 2.0, 1.0 }, std::numbers::pi / 2.0 };
    const auto      ring = corners(box, 0.5);
    EXPECT_NEAR(ring[0].x(), 0.0, 1e-9);
    EXPECT_NEAR(ring[0].y(), 3.5, 1e-9);
    EXPECT_NEAR(ring[2].x(), 2.0, 1e-9);
    EXPECT_NEAR(ring[2].y(), 0.5, 1e-9);

    const GridGeometry geometry{ 0.1, 0.0, 0.0, 40, 50 };
    cv::Mat            mask(geometry.height, geometry.width, CV_8UC1, cv::Scalar(0));
    fillFootprint(mask, geometry, box, 0.5);
    EXPECT_EQ(mask.at<std::uint8_t>(20, 10), 255);  // The centre.
    EXPECT_EQ(mask.at<std::uint8_t>(34, 10), 255);  // 1.4 m up, inside the 1.5.
    EXPECT_EQ(mask.at<std::uint8_t>(20, 24), 0);    // 1.4 m right, past the 1.0.
}

TEST(Grid, SettlesThePocketsTheMapEncloses)
{
    cv::Mat cells(40, 60, CV_8UC1, cv::Scalar(kUnknown));
    cv::rectangle(cells, cv::Point(5, 5), cv::Point(54, 34), cv::Scalar(kOccupied), cv::FILLED);
    cv::rectangle(cells, cv::Point(6, 6), cv::Point(53, 33), cv::Scalar(kFree), cv::FILLED);
    // A sofa whose inside no beam reached.
    cv::rectangle(cells, cv::Point(20, 15), cv::Point(30, 20), cv::Scalar(kOccupied), cv::FILLED);
    cv::rectangle(cells, cv::Point(21, 16), cv::Point(29, 19), cv::Scalar(kUnknown), cv::FILLED);
    // A partition with a stretch no beam hit, and a gap between beams out on the floor.
    cv::line(cells, cv::Point(40, 6), cv::Point(40, 33), cv::Scalar(kOccupied));
    cv::line(cells, cv::Point(40, 20), cv::Point(40, 22), cv::Scalar(kUnknown));
    cells.at<std::uint8_t>(10, 12) = kUnknown;

    const cv::Mat settled = settleEnclosedUnknown(cells);
    EXPECT_EQ(settled.at<std::uint8_t>(0, 0), kUnknown);     // The outside.
    EXPECT_EQ(settled.at<std::uint8_t>(17, 25), kOccupied);  // Inside the sofa.
    EXPECT_EQ(settled.at<std::uint8_t>(21, 40), kOccupied);  // The partition, closed.
    EXPECT_EQ(settled.at<std::uint8_t>(10, 12), kFree);      // The floor, filled.
}

TEST(Grid, ClosesTheWallBehindACounterButNotADoorway)
{
    // A room whose right wall the scan band only sees above a doorway's height, and a counter
    // standing on its top wall, its back and the wall behind it never seen.
    cv::Mat cells(40, 60, CV_8UC1, cv::Scalar(kUnknown));
    cv::rectangle(cells, cv::Point(5, 5), cv::Point(54, 34), cv::Scalar(kOccupied), cv::FILLED);
    cv::rectangle(cells, cv::Point(6, 6), cv::Point(53, 33), cv::Scalar(kFree), cv::FILLED);
    cv::rectangle(cells, cv::Point(20, 3), cv::Point(40, 8), cv::Scalar(kUnknown), cv::FILLED);
    cv::line(cells, cv::Point(20, 9), cv::Point(40, 9), cv::Scalar(kOccupied));
    cv::rectangle(cells, cv::Point(54, 15), cv::Point(59, 20), cv::Scalar(kFree), cv::FILLED);
    // Wall-height hits: the whole outline, the lintel over the doorway included.
    cv::Mat walls(cells.size(), CV_8UC1, cv::Scalar(0));
    cv::rectangle(walls, cv::Point(5, 5), cv::Point(54, 34), cv::Scalar(255));

    // A wardrobe on the bottom wall hides it at every height: no hits there either.
    cv::rectangle(cells, cv::Point(20, 30), cv::Point(35, 37), cv::Scalar(kUnknown), cv::FILLED);
    cv::line(cells, cv::Point(20, 30), cv::Point(35, 30), cv::Scalar(kOccupied));
    cv::line(walls, cv::Point(20, 34), cv::Point(35, 34), cv::Scalar(0));

    const cv::Mat plan = completeMap(cells, walls, 0.0, { 20, 12, 3 });
    EXPECT_EQ(plan.at<std::uint8_t>(5, 30), kOccupied);   // The wall behind the counter.
    EXPECT_EQ(plan.at<std::uint8_t>(7, 30), kOccupied);   // The counter, solid to the wall.
    EXPECT_EQ(plan.at<std::uint8_t>(34, 27), kOccupied);  // The wall behind the wardrobe.
    EXPECT_EQ(plan.at<std::uint8_t>(32, 27), kOccupied);  // The wardrobe, solid.
    EXPECT_EQ(plan.at<std::uint8_t>(17, 54), kFree);      // The doorway, lintel or not.
    EXPECT_EQ(plan.at<std::uint8_t>(3, 30), kUnknown);    // Outside, open to the edge.
    EXPECT_EQ(plan.at<std::uint8_t>(37, 27), kUnknown);   // And below the room.
}

TEST(Grid, ClosesACrackTheBeamsCutInAWallButNotADoorway)
{
    // A room whose top wall the scan marked free for three cells, and a doorway six wide.
    cv::Mat cells(40, 60, CV_8UC1, cv::Scalar(kUnknown));
    cv::rectangle(cells, cv::Point(5, 5), cv::Point(54, 34), cv::Scalar(kOccupied), cv::FILLED);
    cv::rectangle(cells, cv::Point(6, 6), cv::Point(53, 33), cv::Scalar(kFree), cv::FILLED);
    cv::line(cells, cv::Point(30, 5), cv::Point(32, 5), cv::Scalar(kFree));
    cv::rectangle(cells, cv::Point(54, 15), cv::Point(59, 20), cv::Scalar(kFree), cv::FILLED);
    const cv::Mat walls(cells.size(), CV_8UC1, cv::Scalar(0));

    const cv::Mat plan = completeMap(cells, walls, 0.0, { 20, 12, 3, 4 });
    EXPECT_EQ(plan.at<std::uint8_t>(5, 31), kOccupied);  // The crack.
    EXPECT_EQ(plan.at<std::uint8_t>(17, 54), kFree);     // The doorway.
    EXPECT_EQ(plan.at<std::uint8_t>(10, 31), kFree);     // The room.
}

TEST(Grid, ClosesFurnitureAtTheMapsEdgeWhateverTheWallsYaw)
{
    // A fridge in a room's corner, its back at the grid's edge: the wall behind it is off the map,
    // so only the run between the wall and the fridge's side closes it.
    cv::Mat cells(40, 60, CV_8UC1, cv::Scalar(kFree));
    cv::line(cells, cv::Point(1, 0), cv::Point(1, 39), cv::Scalar(kOccupied));
    cv::rectangle(cells, cv::Point(2, 0), cv::Point(9, 7), cv::Scalar(kUnknown), cv::FILLED);
    cv::line(cells, cv::Point(2, 8), cv::Point(10, 8), cv::Scalar(kOccupied));
    cv::line(cells, cv::Point(10, 0), cv::Point(10, 8), cv::Scalar(kOccupied));
    const cv::Mat walls(cells.size(), CV_8UC1, cv::Scalar(0));
    for (const double yaw : { 0.0, 1.45 })
    {
        EXPECT_EQ(completeMap(cells, walls, yaw, { 20, 12, 3 }).at<std::uint8_t>(3, 5), kOccupied)
            << yaw;
    }
}

TEST(Grid, KeepsTheFloorBehindAWardrobeFreeButFillsWhatTheCameraMapped)
{
    // A room with a wardrobe in its top right corner: the scan saw its west and south faces, and
    // past its corner some of the floor between it and the top wall; the rest of that floor never.
    cv::Mat cells(40, 60, CV_8UC1, cv::Scalar(kUnknown));
    cv::rectangle(cells, cv::Point(5, 5), cv::Point(54, 34), cv::Scalar(kOccupied), cv::FILLED);
    cv::rectangle(cells, cv::Point(6, 6), cv::Point(53, 33), cv::Scalar(kFree), cv::FILLED);
    cv::rectangle(cells, cv::Point(45, 6), cv::Point(53, 21), cv::Scalar(kUnknown), cv::FILLED);
    cv::line(cells, cv::Point(44, 12), cv::Point(44, 22), cv::Scalar(kOccupied));
    cv::line(cells, cv::Point(44, 22), cv::Point(53, 22), cv::Scalar(kOccupied));
    // An armchair out on the floor, seen from the north and east only: floor all round the rest.
    cv::rectangle(cells, cv::Point(20, 20), cv::Point(26, 25), cv::Scalar(kUnknown), cv::FILLED);
    cv::line(cells, cv::Point(20, 19), cv::Point(27, 19), cv::Scalar(kOccupied));
    cv::line(cells, cv::Point(27, 19), cv::Point(27, 25), cv::Scalar(kOccupied));
    cv::Mat walls(cells.size(), CV_8UC1, cv::Scalar(0));
    cv::rectangle(walls, cv::Point(5, 5), cv::Point(54, 34), cv::Scalar(255));
    // The camera mapped the armchair, and the wardrobe from its faces.
    cv::Mat mapped(cells.size(), CV_8UC1, cv::Scalar(0));
    cv::rectangle(mapped, cv::Point(19, 18), cv::Point(28, 26), cv::Scalar(255), cv::FILLED);
    cv::rectangle(mapped, cv::Point(43, 11), cv::Point(54, 23), cv::Scalar(255), cv::FILLED);

    const cv::Mat plan = completeMap(cells, walls, 0.0, { 20, 12, 3 }, mapped);
    EXPECT_EQ(plan.at<std::uint8_t>(17, 49), kOccupied);  // The wardrobe, solid to the wall.
    EXPECT_EQ(plan.at<std::uint8_t>(8, 49), kFree);       // The floor behind it: floor.
    EXPECT_EQ(plan.at<std::uint8_t>(22, 23), kOccupied);  // The armchair's underside.
    EXPECT_EQ(completeMap(cells, walls, 0.0, { 20, 12, 3 }).at<std::uint8_t>(22, 23), kFree);
}

TEST(SurfacesOnly, LeavesWhatLiesBehindThemUnknown)
{
    // A 5 x 5 cupboard and a wall one cell thick in a free room.
    cv::Mat cells(12, 12, CV_8UC1, cv::Scalar(kFree));
    cells(cv::Rect(2, 2, 5, 5)).setTo(kOccupied);
    cells.row(10).setTo(kOccupied);
    const cv::Mat surfaces = surfacesOnly(cells);
    EXPECT_EQ(cv::countNonZero(surfaces == kUnknown), 9);
    EXPECT_EQ(surfaces.at<std::uint8_t>(4, 4), kUnknown);
    EXPECT_EQ(surfaces.at<std::uint8_t>(2, 2), kOccupied);
    EXPECT_EQ(cv::countNonZero(surfaces.row(10) == kOccupied), 12);
    EXPECT_EQ(cv::countNonZero(surfaces == kFree), cv::countNonZero(cells == kFree));
    // A map that is so already stays as it is.
    EXPECT_EQ(cv::countNonZero(surfacesOnly(surfaces) != surfaces), 0);
}

}  // namespace
}  // namespace canopy
