/**
 * @file hidden_area.cpp
 * @brief Hides somebody passing from a frame's picture and depth.
 */

#include "canopy/observations/hidden_area.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <opencv2/imgproc.hpp>

namespace canopy
{
namespace
{

/// How wide the rim around a mask is, as a share of its longer side, and at least, px.
constexpr double kRimShare = 0.05;
constexpr int    kLeastRim = 4;

/// How many pixels of its longer side a blurred area is left with.
constexpr double kPixelsLeft = 6.0;

}  // namespace

HiddenArea hiddenArea(const MaskInput& mask, cv::Size size)
{
    const int rim = std::max(
        kLeastRim,
        static_cast<int>(std::lround(kRimShare * std::max(mask.width, mask.height))));
    const cv::Rect whole({ 0, 0 }, size);
    const cv::Rect shown = cv::Rect(mask.x, mask.y, mask.width, mask.height) & whole;
    HiddenArea     out;
    out.area =
        cv::Rect(mask.x - rim, mask.y - rim, mask.width + (2 * rim), mask.height + (2 * rim)) &
        whole;
    out.mask = cv::Mat::zeros(out.area.size(), CV_8U);
    for (int v = shown.y; v < shown.y + shown.height; ++v)
    {
        const std::uint8_t* const from =
            mask.mask + (static_cast<std::ptrdiff_t>(v - mask.y) * mask.width) + (shown.x - mask.x);
        std::transform(
            from,
            from + shown.width,
            out.mask.ptr<std::uint8_t>(v - out.area.y) + (shown.x - out.area.x),
            [](std::uint8_t in) { return static_cast<std::uint8_t>(in != 0 ? 255 : 0); });
    }
    const int across = (2 * rim) + 1;
    cv::dilate(
        out.mask,
        out.mask,
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(across, across)));
    return out;
}

void blur(cv::Mat& picture, std::span<const HiddenArea> areas)
{
    for (const HiddenArea& hidden : areas)
    {
        if (hidden.area.empty())
        {
            continue;
        }
        cv::Mat      shown  = picture(hidden.area);
        const double longer = std::max(hidden.area.width, hidden.area.height);
        const auto   left   = [&](int side) {
            return std::max(
                1,
                static_cast<int>(std::lround(side * std::min(1.0, kPixelsLeft / longer))));
        };
        cv::Mat few;
        cv::Mat smooth;
        cv::resize(shown, few, cv::Size(left(shown.cols), left(shown.rows)), 0.0, 0.0, cv::INTER_AREA);
        cv::resize(few, smooth, shown.size(), 0.0, 0.0, cv::INTER_LINEAR);
        smooth.copyTo(shown, hidden.mask);
    }
}

DepthImage
without(const DepthImage& depth, std::span<const HiddenArea> areas, std::vector<float>& into)
{
    const auto width = static_cast<std::size_t>(depth.width);
    into.resize(width * static_cast<std::size_t>(depth.height));
    for (int v = 0; v < depth.height; ++v)
    {
        std::memcpy(
            into.data() + (static_cast<std::size_t>(v) * width),
            depth.data + (static_cast<std::size_t>(v) * depth.row_stride),
            width * sizeof(float));
    }
    for (const HiddenArea& hidden : areas)
    {
        for (int row = 0; row < hidden.area.height; ++row)
        {
            const auto* const mask = hidden.mask.ptr<std::uint8_t>(row);
            float* const      to   = into.data() +
                              (static_cast<std::size_t>(hidden.area.y + row) * width) +
                              hidden.area.x;
            std::transform(mask, mask + hidden.area.width, to, to, [](std::uint8_t in, float metres) {
                return in != 0 ? std::numeric_limits<float>::quiet_NaN() : metres;
            });
        }
    }
    return { .data       = into.data(),
             .width      = depth.width,
             .height     = depth.height,
             .row_stride = width };
}

}  // namespace canopy
