#ifndef CANOPY_PERCEPTION__MASK_OVERLAY_HPP_
#define CANOPY_PERCEPTION__MASK_OVERLAY_HPP_

/**
 * @file mask_overlay.hpp
 * @brief Instance masks drawn over the image they were cut from, for a person to watch.
 */

#include <array>
#include <canopy_msgs/msg/instance_mask_array.hpp>
#include <cstdint>
#include <opencv2/core.hpp>
#include <string_view>

namespace canopy_perception
{

/**
 * @brief The colour a label is drawn in: one label, one colour, in every frame.
 *
 * @param[in] label The instance's label.
 * @return Red, green and blue, 0 to 255.
 */
[[nodiscard]] std::array<std::uint8_t, 3> labelColour(std::string_view label);

/**
 * @brief Tints each instance's mask over @p rgb, outlines its box and writes its label and score
 *        above it.
 *
 * @param[in,out] rgb   An 8-bit, 3-channel RGB image the size the masks were cut on.
 * @param[in]     masks The instances; any outside @p rgb are clipped to it.
 */
void drawMasks(cv::Mat& rgb, const canopy_msgs::msg::InstanceMaskArray& masks);

}  // namespace canopy_perception

#endif  // CANOPY_PERCEPTION__MASK_OVERLAY_HPP_
