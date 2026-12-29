#ifndef CANOPY__OBSERVATIONS__HIDDEN_AREA_HPP_
#define CANOPY__OBSERVATIONS__HIDDEN_AREA_HPP_

/**
 * @file hidden_area.hpp
 * @brief The part of a frame that shows somebody passing: blurred in its picture, and nothing
 * measured in its depth.
 */

#include <opencv2/core.hpp>
#include <span>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/observations/camera_lift.hpp"

namespace canopy
{

/// Pixels of a frame that nobody may see and nothing may be read from.
struct HiddenArea
{
    cv::Rect area;  ///< In the image, px.
    cv::Mat  mask;  ///< CV_8U of the area's size, 255 where hidden.
};

/// The pixels of @p mask in an image of @p size, and a rim around them: a mask's edge leaves some out.
[[nodiscard]] HiddenArea hiddenArea(const MaskInput& mask, cv::Size size);

/// Blurs @p areas in @p picture past recognition: a few colours are left of each.
void blur(cv::Mat& picture, std::span<const HiddenArea> areas);

/**
 * @brief @p depth with nothing measured in @p areas.
 * @param depth The frame's depth.
 * @param areas What to leave out.
 * @param[out] into Holds the copy that the returned image reads.
 */
[[nodiscard]] DepthImage
without(const DepthImage& depth, std::span<const HiddenArea> areas, std::vector<float>& into);

}  // namespace canopy

#endif  // CANOPY__OBSERVATIONS__HIDDEN_AREA_HPP_
