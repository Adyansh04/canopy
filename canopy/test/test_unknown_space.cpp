/**
 * @file test_unknown_space.cpp
 * @brief Frontiers and pockets: where the known map ends, and what a spot sees of it.
 */

#include <gmock/gmock.h>

#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

#include "canopy/map/grid.hpp"
#include "canopy/planning/unknown_space.hpp"

namespace canopy
{
namespace
{

GridGeometry geometryOf(const cv::Mat& cells) { return { 0.05, 0.0, 0.0, cells.cols, cells.rows }; }

/// A walled room, x 11 to 38 and y 11 to 48 inside, with a 10-cell doorway east onto the unknown.
cv::Mat roomWithADoorway()
{
    cv::Mat cells(60, 80, CV_8UC1, cv::Scalar(kUnknown));
    cells(cv::Rect(10, 10, 30, 40)).setTo(kOccupied);
    cells(cv::Rect(11, 11, 28, 38)).setTo(kFree);
    cells(cv::Rect(38, 20, 2, 10)).setTo(kFree);
    return cells;
}

TEST(UnknownSpace, ClosesTheGapsBetweenBeamsButNotOpenSpace)
{
    cv::Mat cells(60, 60, CV_8UC1, cv::Scalar(kFree));
    cells.col(10).setTo(kUnknown);                    // Between two beams.
    cells(cv::Rect(30, 20, 20, 20)).setTo(kUnknown);  // Space nothing has seen.
    cells.row(5).setTo(kOccupied);
    const cv::Mat known = closeBeamGaps(cells, geometryOf(cells), 0.15);
    EXPECT_EQ(known.at<std::uint8_t>(30, 10), kFree);
    EXPECT_EQ(known.at<std::uint8_t>(30, 40), kUnknown);
    EXPECT_EQ(known.at<std::uint8_t>(5, 20), kOccupied);
}

TEST(UnknownSpace, MeasuresADoorwaysFrontierAndTheUnknownBeyondIt)
{
    const cv::Mat               cells     = roomWithADoorway();
    const std::vector<Frontier> frontiers = findFrontiers(frontierCells(cells), cells);
    ASSERT_EQ(frontiers.size(), 1U);
    EXPECT_EQ(frontiers[0].size, 10);
    EXPECT_EQ(frontiers[0].opens_onto, (60 * 80) - (30 * 40));
    // Two cells are equally near the middle: the first in row order.
    EXPECT_EQ(frontiers[0].anchor.x, 39);
    EXPECT_EQ(frontiers[0].anchor.y, 24);
}

TEST(UnknownSpace, DropsFrontierInPlainViewOfWhereTheRobotLooked)
{
    const cv::Mat      cells    = roomWithADoorway();
    const GridGeometry geometry = geometryOf(cells);
    cv::Mat            seen     = frontierCells(cells);
    dropSeenFrontier(seen, cells, geometry, { { geometry.centreX(35), geometry.centreY(24) } }, 1.5);
    EXPECT_EQ(cv::countNonZero(seen), 0);
    // From farther than it sees, nothing is dropped.
    cv::Mat far = frontierCells(cells);
    dropSeenFrontier(far, cells, geometry, { { geometry.centreX(12), geometry.centreY(24) } }, 0.5);
    EXPECT_EQ(cv::countNonZero(far), 10);
}

TEST(UnknownSpace, SeesAPocketsEdgeButNotAPocketBehindIt)
{
    cv::Mat cells(40, 40, CV_8UC1, cv::Scalar(kFree));
    cells(cv::Rect(20, 10, 4, 4)).setTo(kUnknown);
    cells(cv::Rect(30, 10, 4, 4)).setTo(kUnknown);
    const cv::Mat      inside(cells.size(), CV_8UC1, cv::Scalar(255));
    const GridGeometry geometry = geometryOf(cells);

    const Pockets pockets = findPockets(cells, inside, geometry, 0.01);
    EXPECT_EQ(pockets.edge.size(), 24U);  // Each 4 x 4 pocket's outer ring.
    EXPECT_TRUE(findPockets(cells, inside, geometry, 0.05).edge.empty());

    const std::vector<int> seen = edgeInView(cells, pockets, { 10, 11 }, 20);
    EXPECT_EQ(seen.size(), 12U);
    for (const int i : seen)
    {
        EXPECT_LT(pockets.edge[static_cast<std::size_t>(i)].x, 24) << "the far pocket is hidden";
    }
    EXPECT_TRUE(edgeInView(cells, pockets, { 10, 11 }, 5).empty());
}

}  // namespace
}  // namespace canopy
