/**
 * @file test_mask_overlay.cpp
 * @brief Masks drawn over the image they were cut from.
 */

#include <gmock/gmock.h>

#include <opencv2/core.hpp>

#include "canopy_perception/mask_overlay.hpp"

namespace canopy_perception
{
namespace
{

TEST(MaskOverlay, GivesALabelOneColourAndTwoLabelsTwo)
{
    EXPECT_EQ(labelColour("chair"), labelColour("chair"));
    EXPECT_NE(labelColour("chair"), labelColour("sofa"));
}

TEST(MaskOverlay, TintsTheMaskAndLeavesTheRestOfTheBox)
{
    cv::Mat                             rgb(60, 80, CV_8UC3, cv::Scalar(0, 0, 0));
    canopy_msgs::msg::InstanceMaskArray masks;
    canopy_msgs::msg::InstanceMask      chair;
    chair.label        = "chair";
    chair.score        = 0.9F;
    chair.roi.x_offset = 20;
    chair.roi.y_offset = 30;
    chair.roi.width    = 20;
    chair.roi.height   = 20;
    chair.data.assign(400, 0);
    for (std::size_t i = 0; i < 200; ++i)  // The top half of the box.
    {
        chair.data[i] = 255;
    }
    masks.instances.push_back(chair);
    // One whose data does not fit its box is skipped, not read past.
    canopy_msgs::msg::InstanceMask broken = chair;
    broken.data.resize(10);
    masks.instances.push_back(broken);

    drawMasks(rgb, masks);
    const auto      colour  = labelColour("chair");
    const cv::Vec3b inside  = rgb.at<cv::Vec3b>(35, 30);
    const cv::Vec3b outside = rgb.at<cv::Vec3b>(45, 30);  // In the box, below the mask.
    EXPECT_NEAR(inside[0], 0.55 * colour[0], 1.0);
    EXPECT_NEAR(inside[1], 0.55 * colour[1], 1.0);
    EXPECT_NEAR(inside[2], 0.55 * colour[2], 1.0);
    EXPECT_EQ(outside, cv::Vec3b(0, 0, 0));
    EXPECT_EQ(rgb.at<cv::Vec3b>(5, 75), cv::Vec3b(0, 0, 0));  // Far from it.
}

TEST(MaskOverlay, ClipsAMaskOffTheImage)
{
    cv::Mat                             rgb(20, 20, CV_8UC3, cv::Scalar(10, 10, 10));
    canopy_msgs::msg::InstanceMaskArray masks;
    canopy_msgs::msg::InstanceMask      edge;
    edge.label        = "table";
    edge.roi.x_offset = 15;
    edge.roi.y_offset = 15;
    edge.roi.width    = 10;
    edge.roi.height   = 10;
    edge.data.assign(100, 255);
    masks.instances.push_back(edge);
    drawMasks(rgb, masks);
    EXPECT_NE(rgb.at<cv::Vec3b>(19, 19), cv::Vec3b(10, 10, 10));
}

}  // namespace
}  // namespace canopy_perception
