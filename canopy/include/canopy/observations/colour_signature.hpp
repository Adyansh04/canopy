#ifndef CANOPY__OBSERVATIONS__COLOUR_SIGNATURE_HPP_
#define CANOPY__OBSERVATIONS__COLOUR_SIGNATURE_HPP_

/**
 * @file colour_signature.hpp
 * @brief What colours a thing has, to tell a red mug from a blue one that is as large.
 *
 * Shares of its pixels by hue, pale and deep apart, and by brightness where there is no hue. Shade
 * and lamps change how bright a thing looks far more than its hue, so hue counts without it.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "canopy/observations/camera_lift.hpp"

namespace canopy
{

inline constexpr std::size_t kHueBins  = 12;
inline constexpr std::size_t kGreyBins = 4;

/// The pale hues, the deep ones, then black to white; shares that sum to 1.
using ColourSignature = std::array<float, (2 * kHueBins) + kGreyBins>;

/// An image of three bytes a pixel, held elsewhere.
struct ColourImage
{
    const std::uint8_t* data       = nullptr;
    int                 width      = 0;
    int                 height     = 0;
    std::size_t         step       = 0;  ///< Bytes from one row to the next.
    bool                blue_first = false;
};

/**
 * @brief The colours under @p mask.
 * @return Nothing when the mask shows too few pixels to tell.
 */
[[nodiscard]] std::optional<ColourSignature>
colourSignature(const ColourImage& image, const MaskInput& mask);

/// How alike two things' colours are, from 0 for none in common to 1 for the same shares of the
/// same ones (their Bhattacharyya coefficient).
[[nodiscard]] double colourLikeness(const ColourSignature& a, const ColourSignature& b);

}  // namespace canopy

#endif  // CANOPY__OBSERVATIONS__COLOUR_SIGNATURE_HPP_
