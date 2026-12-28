/**
 * @file test_colour_signature.cpp
 * @brief Colours told apart whatever the light, and the pixels that count.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

#include "canopy/observations/camera_lift.hpp"
#include "canopy/observations/colour_signature.hpp"

namespace canopy
{
namespace
{

using Rgb = std::array<std::uint8_t, 3>;

/// A 60 x 40 picture of one colour, and a mask over a part of it.
struct Picture
{
    static constexpr int      kWidth  = 60;
    static constexpr int      kHeight = 40;
    std::vector<std::uint8_t> pixels;
    std::vector<std::uint8_t> mask;
    int                       size;
    bool                      blue_first;

    explicit Picture(Rgb colour, int side = 30, bool bgr = false)
      : mask(static_cast<std::size_t>(side) * side, 255)
      , size(side)
      , blue_first(bgr)
    {
        if (bgr)
        {
            std::swap(colour[0], colour[2]);
        }
        for (int pixel = 0; pixel < kWidth * kHeight; ++pixel)
        {
            pixels.insert(pixels.end(), colour.begin(), colour.end());
        }
    }

    void paint(int u, int v, Rgb colour)
    {
        std::ranges::copy(colour, pixels.begin() + (std::ptrdiff_t{ 3 } * ((v * kWidth) + u)));
    }

    [[nodiscard]] std::optional<ColourSignature> signature(int x = 5, int y = 5) const
    {
        MaskInput input;
        input.x      = x;
        input.y      = y;
        input.width  = size;
        input.height = size;
        input.mask   = mask.data();
        return colourSignature(
            { pixels.data(), kWidth, kHeight, std::size_t{ 3 } * kWidth, blue_first },
            input);
    }
};

double alike(Rgb a, Rgb b)
{
    return colourLikeness(*Picture(a).signature(), *Picture(b).signature());
}

TEST(ColourSignature, SharesSumToOne)
{
    const auto shares = Picture({ 200, 40, 30 }).signature();
    ASSERT_TRUE(shares);
    EXPECT_NEAR(std::accumulate(shares->begin(), shares->end(), 0.0), 1.0, 1e-4);
}

TEST(ColourSignature, TellsHuesApartButNotTheirLight)
{
    const Rgb red{ 200, 40, 30 };
    EXPECT_GT(alike(red, { 100, 20, 15 }), 0.95) << "the same red in the shade";
    EXPECT_LT(alike(red, { 30, 60, 200 }), 0.05) << "blue";
    EXPECT_LT(alike(red, { 40, 170, 60 }), 0.05) << "green";
    EXPECT_LT(alike(red, { 235, 235, 235 }), 0.05) << "white";
    EXPECT_LT(alike({ 235, 235, 235 }, { 20, 20, 20 }), 0.05) << "white and black";
    EXPECT_GT(alike({ 200, 40, 30 }, { 200, 50, 30 }), 0.85) << "a hue hardly off";
}

TEST(ColourSignature, ReadsEitherByteOrder)
{
    const auto rgb = Picture({ 30, 60, 200 }).signature();
    const auto bgr = Picture({ 30, 60, 200 }, 30, true).signature();
    EXPECT_NEAR(colourLikeness(*rgb, *bgr), 1.0, 1e-6);
}

TEST(ColourSignature, LeavesOutTheRimAndWhatIsNotInTheMask)
{
    Picture picture({ 200, 40, 30 });
    // The mask's rim shows the blue table behind, and so does a hole in it.
    for (int n = 5; n < 35; ++n)
    {
        for (const int edge : { 5, 6, 33, 34 })
        {
            picture.paint(n, edge, { 30, 60, 200 });
            picture.paint(edge, n, { 30, 60, 200 });
        }
    }
    EXPECT_GT(colourLikeness(*picture.signature(), *Picture({ 200, 40, 30 }).signature()), 0.999);
}

TEST(ColourSignature, SaysNothingFromTooFewPixelsOrOutsideThePicture)
{
    EXPECT_FALSE(Picture({ 200, 40, 30 }, 6).signature());
    EXPECT_FALSE(Picture({ 200, 40, 30 }).signature(100, 5));
    // Half out of the picture, the half inside counts.
    EXPECT_TRUE(Picture({ 200, 40, 30 }).signature(45, 25));
    EXPECT_TRUE(Picture({ 200, 40, 30 }).signature(-15, -10));
}

}  // namespace
}  // namespace canopy
