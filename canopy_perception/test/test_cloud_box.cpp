/**
 * @file test_cloud_box.cpp
 * @brief The points of a cloud that lie in a box: margins, the floor under it, its orientation.
 */

#include <gmock/gmock.h>

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include "canopy_perception/cloud_box.hpp"

namespace
{

using canopy_perception::countPointsInBox;
using canopy_perception::OrientedBox;

using Points = std::vector<std::array<float, 3>>;

/// A 2 x 1 x 0.8 m table standing on the floor at the origin, turned by @p yaw_rad.
OrientedBox table(double yaw_rad)
{
    return OrientedBox{
        .centre   = { 0.0, 0.0, 0.4 },
        .rotation = { std::cos(0.5 * yaw_rad), 0.0, 0.0, std::sin(0.5 * yaw_rad) },
        .size     = { 2.0, 1.0, 0.8 },
    };
}

TEST(CountPointsInBox, CountsWhatLiesInsideAndOnItsSurface)
{
    const Points points{
        { 0.0F, 0.0F, 0.79F },  // Just under the top.
        { 0.99F, 0.0F, 0.5F },  // Just inside an end.
        { 1.03F, 0.0F, 0.5F },  // 3 cm past an end, within the margin.
        { 1.2F, 0.0F, 0.5F },   // Well past it.
        { 0.0F, 0.0F, 0.86F },  // 6 cm above the top, past the margin.
    };
    EXPECT_EQ(countPointsInBox(points, table(0.0), 0.05, 0.05), 3);
    EXPECT_EQ(countPointsInBox(points, table(0.0), 0.0, 0.05), 2);
}

TEST(CountPointsInBox, LeavesOutTheFloorUnderIt)
{
    const Points floor{ { 0.5F, 0.2F, 0.0F }, { -0.5F, -0.2F, 0.02F }, { 0.0F, 0.0F, 0.04F } };
    EXPECT_EQ(countPointsInBox(floor, table(0.0), 0.05, 0.05), 0);
    EXPECT_EQ(countPointsInBox(floor, table(0.0), 0.05, 0.0), 3);
}

TEST(CountPointsInBox, FollowsItsOrientation)
{
    // Turned a quarter, the table's long side runs along y.
    const Points along_y{ { 0.0F, 0.9F, 0.5F } };
    const Points along_x{ { 0.9F, 0.0F, 0.5F } };
    EXPECT_EQ(countPointsInBox(along_y, table(0.5 * std::numbers::pi), 0.0, 0.05), 1);
    EXPECT_EQ(countPointsInBox(along_x, table(0.5 * std::numbers::pi), 0.0, 0.05), 0);
}

TEST(CountPointsInBox, CountsNothingInAnEmptyCloud)
{
    EXPECT_EQ(countPointsInBox(Points{}, table(0.0), 0.05, 0.05), 0);
}

}  // namespace
