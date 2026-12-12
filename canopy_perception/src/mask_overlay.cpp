/**
 * @file mask_overlay.cpp
 * @brief Instance masks drawn over the image they were cut from.
 */

#include "canopy_perception/mask_overlay.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <opencv2/imgproc.hpp>

namespace canopy_perception
{

std::array<std::uint8_t, 3> labelColour(std::string_view label)
{
    // FNV-1a: a hash that is the same in every process, so a label keeps its colour.
    std::uint32_t hash = 2166136261U;
    for (const char c : label)
    {
        hash = (hash ^ static_cast<std::uint8_t>(c)) * 16777619U;
    }
    const auto hue = static_cast<double>(hash % 360U);
    // Saturation 0.75 and value 1, as the SAM 3.1 detector's overlay draws them.
    constexpr double      kSaturation = 0.75;
    const double          chroma      = kSaturation;
    const double          x           = chroma * (1.0 - std::abs(std::fmod(hue / 60.0, 2.0) - 1.0));
    const double          m           = 1.0 - chroma;
    std::array<double, 3> rgb{};
    switch (static_cast<int>(hue / 60.0))
    {
        case 0:
            rgb = { chroma, x, 0.0 };
            break;
        case 1:
            rgb = { x, chroma, 0.0 };
            break;
        case 2:
            rgb = { 0.0, chroma, x };
            break;
        case 3:
            rgb = { 0.0, x, chroma };
            break;
        case 4:
            rgb = { x, 0.0, chroma };
            break;
        default:
            rgb = { chroma, 0.0, x };
            break;
    }
    std::array<std::uint8_t, 3> out{};
    for (std::size_t i = 0; i < 3; ++i)
    {
        out.at(i) = static_cast<std::uint8_t>(std::lround((rgb.at(i) + m) * 255.0));
    }
    return out;
}

void drawMasks(cv::Mat& rgb, const canopy_msgs::msg::InstanceMaskArray& masks)
{
    // Of the drawn pixel, what the image keeps; the rest is the label's colour.
    constexpr double kKeep = 0.45;
    const cv::Rect   image(0, 0, rgb.cols, rgb.rows);
    for (const canopy_msgs::msg::InstanceMask& instance : masks.instances)
    {
        const cv::Rect roi(
            static_cast<int>(instance.roi.x_offset),
            static_cast<int>(instance.roi.y_offset),
            static_cast<int>(instance.roi.width),
            static_cast<int>(instance.roi.height));
        if (instance.data.size() != static_cast<std::size_t>(roi.area()))
        {
            continue;
        }
        const cv::Rect                    shown  = roi & image;
        const std::array<std::uint8_t, 3> colour = labelColour(instance.label);
        for (int v = shown.y; v < shown.y + shown.height; ++v)
        {
            auto* row = rgb.ptr<cv::Vec3b>(v);
            for (int u = shown.x; u < shown.x + shown.width; ++u)
            {
                const auto at =
                    (static_cast<std::size_t>(v - roi.y) * static_cast<std::size_t>(roi.width)) +
                    static_cast<std::size_t>(u - roi.x);
                if (instance.data[at] == 0)
                {
                    continue;
                }
                for (int c = 0; c < 3; ++c)
                {
                    row[u][c] = cv::saturate_cast<std::uint8_t>(
                        (row[u][c] * kKeep) +
                        (colour.at(static_cast<std::size_t>(c)) * (1.0 - kKeep)));
                }
            }
        }
        const cv::Scalar line(colour[0], colour[1], colour[2]);
        cv::rectangle(rgb, roi, line, 2);
        cv::putText(
            rgb,
            std::format("{} {:.2f}", instance.label, instance.score),
            { roi.x + 3, std::max(10, roi.y - 4) },
            cv::FONT_HERSHEY_SIMPLEX,
            0.4,
            line,
            1,
            cv::LINE_AA);
    }
}

}  // namespace canopy_perception
