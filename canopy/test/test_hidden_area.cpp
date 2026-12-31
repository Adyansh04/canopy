/**
 * @file test_hidden_area.cpp
 * @brief Somebody passing is blurred past recognition in a picture, and leaves a hole in its depth.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "canopy/observations/hidden_area.hpp"

namespace canopy
{
namespace
{

constexpr int kWidth  = 64;
constexpr int kHeight = 48;

/// A mask @p width by @p height at (@p x, @p y), all of it set but its first column.
struct Mask
{
    std::vector<std::uint8_t> bytes;
    MaskInput                 input;

    Mask(int x, int y, int width, int height)
      : bytes(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 255)
    {
        for (int row = 0; row < height; ++row)
        {
            bytes[static_cast<std::size_t>(row) * static_cast<std::size_t>(width)] = 0;
        }
        input.label  = "person";
        input.x      = x;
        input.y      = y;
        input.width  = width;
        input.height = height;
        input.mask   = bytes.data();
    }
};

TEST(HiddenArea, CoversTheMaskAndARimWithinThePicture)
{
    const Mask       mask(20, 10, 11, 20);
    const HiddenArea hidden = hiddenArea(mask.input, { kWidth, kHeight });
    EXPECT_EQ(hidden.area, cv::Rect(16, 6, 19, 28));
    // The mask starts one column in; its rim reaches over that column and three more.
    EXPECT_EQ(hidden.mask.at<std::uint8_t>(10, 0), 0);
    EXPECT_EQ(hidden.mask.at<std::uint8_t>(10, 1), 255);
    EXPECT_EQ(hidden.mask.at<std::uint8_t>(0, 18), 255);
}

TEST(HiddenArea, OneCutOffByThePictureStaysInIt)
{
    const Mask       mask(-5, 40, 20, 20);
    const HiddenArea hidden = hiddenArea(mask.input, { kWidth, kHeight });
    EXPECT_EQ(hidden.area, cv::Rect(0, 36, 19, 12));
    EXPECT_EQ(cv::countNonZero(hidden.mask), 19 * 12);
}

TEST(HiddenArea, WhatItBlursIsGoneAndTheRestIsAsItWas)
{
    cv::Mat picture(kHeight, kWidth, CV_8UC3);
    cv::randu(picture, 0, 255);
    const cv::Mat                 before = picture.clone();
    const Mask                    mask(20, 10, 12, 24);
    const std::vector<HiddenArea> hidden{ hiddenArea(mask.input, picture.size()) };
    blur(picture, hidden);

    cv::Mat outside(picture.size(), CV_8U, cv::Scalar(255));
    cv::Mat(outside, hidden[0].area).setTo(0, hidden[0].mask);
    EXPECT_EQ(cv::norm(picture, before, cv::NORM_INF, outside), 0.0);
    // Noise that is blurred hardly varies from one pixel to the next.
    const cv::Rect inside(24, 14, 6, 14);
    cv::Mat        steps;
    cv::absdiff(picture(inside), picture(inside + cv::Point(1, 0)), steps);
    EXPECT_LT(cv::mean(steps)[0], 25.0);
    cv::absdiff(before(inside), before(inside + cv::Point(1, 0)), steps);
    EXPECT_GT(cv::mean(steps)[0], 50.0);
}

TEST(HiddenArea, NothingIsMeasuredWhereSomebodyStands)
{
    // Rows a little longer than the picture, as a message's may be.
    constexpr std::size_t         kStride = kWidth + 3;
    std::vector<float>            metres(kStride * kHeight, 2.0F);
    const DepthImage              depth{ .data       = metres.data(),
                                         .width      = kWidth,
                                         .height     = kHeight,
                                         .row_stride = kStride };
    const Mask                    mask(20, 10, 12, 24);
    const std::vector<HiddenArea> hidden{ hiddenArea(mask.input, { kWidth, kHeight }) };
    std::vector<float>            kept;
    const DepthImage              left = without(depth, hidden, kept);
    EXPECT_TRUE(std::isnan(left.at(25, 20)));
    EXPECT_FLOAT_EQ(left.at(5, 20), 2.0F);
    EXPECT_FLOAT_EQ(left.at(kWidth - 1, kHeight - 1), 2.0F);
    EXPECT_FLOAT_EQ(depth.at(25, 20), 2.0F) << "the message itself is left alone";
    int holes = 0;
    for (int v = 0; v < kHeight; ++v)
    {
        for (int u = 0; u < kWidth; ++u)
        {
            holes += std::isnan(left.at(u, v)) ? 1 : 0;
        }
    }
    EXPECT_EQ(holes, cv::countNonZero(hidden[0].mask));
}

}  // namespace
}  // namespace canopy
