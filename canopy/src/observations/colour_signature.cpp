/**
 * @file colour_signature.cpp
 * @brief Counting a mask's pixels by hue and brightness.
 */

#include "canopy/observations/colour_signature.hpp"

#include <algorithm>
#include <cmath>

#include "canopy/observations/camera_lift.hpp"

namespace canopy
{
namespace
{

/// Pixels read, evenly spread over the mask: shares need no more.
constexpr int kPixels = 4000;

/// Fewer than this say more about the mask's rim than about the thing.
constexpr int kFewest = 60;

/// Below this share of its brightness, a pixel's hue is noise.
constexpr float kGreyBelow = 0.12F;

/// And above this, its hue is deep.
constexpr float kDeepAbove = 0.45F;

/// Darker than this of full brightness, whatever the hue.
constexpr float kBlackBelow = 0.12F;

/// Adds a pixel of the given red, green and blue, 0 to 1.
void count(ColourSignature& shares, float red, float green, float blue)
{
    const float most  = std::max({ red, green, blue });
    const float range = most - std::min({ red, green, blue });
    if (most < kBlackBelow || range < kGreyBelow * most)
    {
        const auto level = static_cast<std::size_t>(most * static_cast<float>(kGreyBins));
        shares[(2 * kHueBins) + std::min(level, kGreyBins - 1)] += 1.0F;
        return;
    }
    float sixth = 0.0F;  // Of the way round the hues, from red.
    if (most == red)
    {
        sixth = (green - blue) / range;
    }
    else
    {
        sixth = most == green ? 2.0F + ((blue - red) / range) : 4.0F + ((red - green) / range);
    }
    // Shared between the two nearest hues, or one on the border of two would jump between them.
    constexpr auto    kBins = static_cast<float>(kHueBins);
    const float       at    = std::fmod((sixth / 6.0F * kBins) + kBins, kBins);
    const auto        lower = static_cast<std::size_t>(at) % kHueBins;
    const float       past  = at - std::floor(at);
    const std::size_t deep  = range > kDeepAbove * most ? kHueBins : 0;
    shares[deep + lower] += 1.0F - past;
    shares[deep + ((lower + 1) % kHueBins)] += past;
}

}  // namespace

std::optional<ColourSignature> colourSignature(const ColourImage& image, const MaskInput& mask)
{
    if (image.data == nullptr || mask.mask == nullptr || mask.width <= 0 || mask.height <= 0)
    {
        return std::nullopt;
    }
    const auto in_mask = [&mask](int u, int v) {
        return u >= 0 && v >= 0 && u < mask.width && v < mask.height &&
               mask.mask
                       [(static_cast<std::size_t>(v) * static_cast<std::size_t>(mask.width)) +
                        static_cast<std::size_t>(u)] != 0;
    };
    // Two pixels in from the rim, where the background shines through, unless there is little else.
    const int rim  = mask.width * mask.height > 400 ? 2 : 0;
    const int step = std::max(
        1,
        static_cast<int>(std::sqrt(static_cast<double>(mask.width) * mask.height / kPixels)));
    ColourSignature shares{};
    int             pixels = 0;
    for (int v = std::max(0, -mask.y); v < std::min(mask.height, image.height - mask.y); v += step)
    {
        const std::uint8_t* const row =
            image.data + (static_cast<std::size_t>(mask.y + v) * image.step);
        for (int u = std::max(0, -mask.x); u < std::min(mask.width, image.width - mask.x); u += step)
        {
            if (!in_mask(u, v) || !in_mask(u - rim, v) || !in_mask(u + rim, v) ||
                !in_mask(u, v - rim) || !in_mask(u, v + rim))
            {
                continue;
            }
            const std::uint8_t* const pixel =
                row + (std::size_t{ 3 } * static_cast<std::size_t>(mask.x + u));
            constexpr float kFull = 1.0F / 255.0F;
            const float     first = kFull * static_cast<float>(pixel[0]);
            const float     last  = kFull * static_cast<float>(pixel[2]);
            count(
                shares,
                image.blue_first ? last : first,
                kFull * static_cast<float>(pixel[1]),
                image.blue_first ? first : last);
            ++pixels;
        }
    }
    if (pixels < kFewest)
    {
        return std::nullopt;
    }
    for (float& share : shares)
    {
        share /= static_cast<float>(pixels);
    }
    return shares;
}

double colourLikeness(const ColourSignature& a, const ColourSignature& b)
{
    double alike = 0.0;
    for (std::size_t bin = 0; bin < a.size(); ++bin)
    {
        alike += std::sqrt(static_cast<double>(a[bin]) * b[bin]);
    }
    return std::min(alike, 1.0);
}

}  // namespace canopy
