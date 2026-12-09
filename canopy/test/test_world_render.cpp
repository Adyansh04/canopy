/**
 * @file test_world_render.cpp
 * @brief The picture of the semantic map saved beside a world.
 */

#include <gmock/gmock.h>

#include <cstdint>
#include <vector>

#include "canopy/store/world_render.hpp"

namespace canopy
{
namespace
{

TEST(WorldRender, KeepsLabelsApart)
{
    // A mug and a bowl on a table: all three labels would sit on the table's middle.
    const std::vector<cv::Rect>  boxes{ { 40, 40, 80, 40 }, { 70, 55, 8, 8 }, { 84, 55, 8, 8 } };
    const std::vector<cv::Size>  sizes{ { 50, 10 }, { 24, 10 }, { 26, 10 } };
    const std::vector<cv::Point> corners = placeLabels(boxes, sizes, {});
    ASSERT_EQ(corners.size(), 3U);
    EXPECT_EQ(corners[0], cv::Point(55, 55));  // The table keeps its middle.
    for (std::size_t i = 0; i < corners.size(); ++i)
    {
        for (std::size_t j = i + 1; j < corners.size(); ++j)
        {
            EXPECT_EQ((cv::Rect(corners[i], sizes[i]) & cv::Rect(corners[j], sizes[j])).area(), 0)
                << i << " and " << j;
        }
    }
}

TEST(WorldRender, TintsRoomsAndOutlinesObjects)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 40, 20 };
    cv::Mat            cells(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kFree));
    cv::Mat            labels(geometry.height, geometry.width, CV_32S, cv::Scalar(1));
    labels(cv::Rect(20, 0, 20, 20)) = 2;
    const cv::Mat image             = renderWorld(
        cells,
        geometry,
        labels,
        { { "R1 office", 0.5, 0.5 }, { "R2 bedroom", 1.5, 0.5 } },
        { { { { 1.0, 0.5 }, { 0.6, 0.4 }, 0.0 }, "desk" } },
        4);
    ASSERT_EQ(image.cols, 160);
    ASSERT_EQ(image.rows, 80);
    // Two rooms, two tints; neither is the free-space white.
    const auto& left  = image.at<cv::Vec3b>(75, 5);
    const auto& right = image.at<cv::Vec3b>(75, 155);
    EXPECT_NE(left, right);
    EXPECT_NE(left, cv::Vec3b(255, 255, 255));
    // The desk's outline crosses its box's left edge, 0.7 m in: pixel column 56.
    bool outlined = false;
    for (int x = 54; x <= 58; ++x)
    {
        const auto& pixel = image.at<cv::Vec3b>(40, x);
        outlined          = outlined || (pixel[2] > pixel[0] + 60);
    }
    EXPECT_TRUE(outlined);
}

}  // namespace
}  // namespace canopy
