#ifndef CANOPY__OBJECTS__DETAIL__OBJECT_SUPPORT_HPP_
#define CANOPY__OBJECTS__DETAIL__OBJECT_SUPPORT_HPP_

/**
 * @file object_support.hpp
 * @brief Voxel keys, depth reads and footprint tests the object map's sources share. Not part of
 *        the public API.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "canopy/objects/object_map.hpp"

namespace canopy::detail
{

/// A voxel key packs x, y and z in 21 bits each, offset so negative cells fit.
inline constexpr std::int64_t  kKeyOffset = std::int64_t{ 1 } << 20;
inline constexpr std::uint64_t kKeyMask   = (std::uint64_t{ 1 } << 21) - 1;

/// The key of the voxel @p dx, @p dy, @p dz voxels from @p key's.
inline std::uint64_t shiftedKey(std::uint64_t key, int dx, int dy, int dz)
{
    const auto step = [](std::uint64_t bits, int delta) {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(bits & kKeyMask) + delta) &
               kKeyMask;
    };
    return (step(key >> 42U, dx) << 42U) | (step(key >> 21U, dy) << 21U) | step(key, dz);
}

/// The value of @p depth at pixel (@p u, @p v).
inline float depthAt(const DepthImage& depth, int u, int v)
{
    float value = 0.0F;
    std::memcpy(
        &value,
        depth.data + (static_cast<std::size_t>(v) * depth.row_stride) + u,
        sizeof(float));
    return value;
}

/// Every n-th element, keeping at most @p limit.
template <typename T>
std::vector<T> thinned(const std::vector<T>& values, std::size_t limit)
{
    if (values.size() <= limit)
    {
        return values;
    }
    const std::size_t step = (values.size() + limit - 1) / limit;
    std::vector<T>    out;
    out.reserve(limit);
    for (std::size_t i = 0; i < values.size(); i += step)
    {
        out.push_back(values[i]);
    }
    return out;
}

/// Whether two footprints, grown by @p gap between them, overlap and their heights meet.
inline bool touching(const MappedObject& a, const MappedObject& b, double gap)
{
    if (a.z_min > b.z_max + gap || b.z_min > a.z_max + gap)
    {
        return false;
    }
    const std::array<Eigen::Vector2d, 2> along_a{
        Eigen::Vector2d(std::cos(a.box_yaw), std::sin(a.box_yaw)),
        Eigen::Vector2d(-std::sin(a.box_yaw), std::cos(a.box_yaw))
    };
    const std::array<Eigen::Vector2d, 2> along_b{
        Eigen::Vector2d(std::cos(b.box_yaw), std::sin(b.box_yaw)),
        Eigen::Vector2d(-std::sin(b.box_yaw), std::cos(b.box_yaw))
    };
    const Eigen::Vector2d offset = b.box_centre - a.box_centre;
    const auto            meet   = [&](const Eigen::Vector2d& axis) {
        const double reach_a = 0.5 * ((a.box_size.x() * std::abs(axis.dot(along_a[0]))) +
                                      (a.box_size.y() * std::abs(axis.dot(along_a[1]))));
        const double reach_b = 0.5 * ((b.box_size.x() * std::abs(axis.dot(along_b[0]))) +
                                      (b.box_size.y() * std::abs(axis.dot(along_b[1]))));
        return std::abs(axis.dot(offset)) <= reach_a + reach_b + gap;
    };
    // Separating axes: two rectangles are apart iff one of their four edge directions parts them.
    return std::ranges::all_of(std::array{ along_a[0], along_a[1], along_b[0], along_b[1] }, meet);
}

/// The lowest and highest values once @p trim are dropped from each end.
inline std::pair<double, double> trimmedRange(std::vector<double>& values, std::size_t trim)
{
    trim            = std::min(trim, (values.size() - 1) / 2);
    const auto low  = values.begin() + static_cast<std::ptrdiff_t>(trim);
    const auto high = values.end() - 1 - static_cast<std::ptrdiff_t>(trim);
    std::nth_element(values.begin(), low, values.end());
    const double lowest = *low;
    std::nth_element(values.begin(), high, values.end());
    return { lowest, *high };
}

}  // namespace canopy::detail

#endif  // CANOPY__OBJECTS__DETAIL__OBJECT_SUPPORT_HPP_
