#ifndef CANOPY__OBSERVATIONS__VOXEL_KEYS_HPP_
#define CANOPY__OBSERVATIONS__VOXEL_KEYS_HPP_

/**
 * @file voxel_keys.hpp
 * @brief Voxels of one size, keyed so a sorted list of keys is a set of voxels.
 */

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace canopy
{

/// A voxel key packs x, y and z in 21 bits each, offset so negative cells fit.
inline constexpr std::int64_t  kVoxelKeyOffset = std::int64_t{ 1 } << 20;
inline constexpr std::uint64_t kVoxelKeyMask   = (std::uint64_t{ 1 } << 21) - 1;

/// Voxels of one edge length, about the map frame's origin.
class VoxelGrid
{
public:
    /// @param voxel The voxels' edge, m.
    explicit VoxelGrid(double voxel)
      : voxel_(voxel)
    {}

    /// The key of the voxel @p point lies in; points past 2^20 voxels from the origin clamp.
    [[nodiscard]] std::uint64_t key(const Eigen::Vector3d& point) const
    {
        const auto axis = [this](double value) {
            const auto cell =
                static_cast<std::int64_t>(std::floor(value / voxel_)) + kVoxelKeyOffset;
            return static_cast<std::uint64_t>(
                std::clamp<std::int64_t>(cell, 0, static_cast<std::int64_t>(kVoxelKeyMask)));
        };
        return (axis(point.x()) << 42U) | (axis(point.y()) << 21U) | axis(point.z());
    }

    /// The centre of voxel @p key, m.
    [[nodiscard]] Eigen::Vector3d centre(std::uint64_t key) const
    {
        const auto axis = [this](std::uint64_t bits) {
            return (static_cast<double>(
                        static_cast<std::int64_t>(bits & kVoxelKeyMask) - kVoxelKeyOffset) +
                    0.5) *
                   voxel_;
        };
        return { axis(key >> 42U), axis(key >> 21U), axis(key) };
    }

    /// What added to a voxel's key gives that of the voxel @p dx and @p dy beside it, as high up;
    /// the ones below and above any voxel have the keys next to its own.
    [[nodiscard]] static constexpr std::uint64_t beside(int dx, int dy)
    {
        return (static_cast<std::uint64_t>(dx) << 42U) + (static_cast<std::uint64_t>(dy) << 21U);
    }

    /// The voxels' edge, m.
    [[nodiscard]] double size() const { return voxel_; }

private:
    double voxel_;
};

/**
 * @brief The index of the first of @p keys that is not below @p target.
 * @details For targets in rising order, each search goes on from where the last one ended.
 *
 * @param keys   Sorted.
 * @param from   No key before this index is as high as @p target.
 * @return The index; the number of keys when all are below.
 */
[[nodiscard]] inline std::size_t
boundFrom(std::span<const std::uint64_t> keys, std::size_t from, std::uint64_t target)
{
    std::size_t step = 1;
    while (from + step < keys.size() && keys[from + step] < target)
    {
        from += step;
        step *= 2;
    }
    const auto within = keys.subspan(from, std::min(step + 1, keys.size() - from));
    return from +
           static_cast<std::size_t>(std::ranges::lower_bound(within, target) - within.begin());
}

}  // namespace canopy

#endif  // CANOPY__OBSERVATIONS__VOXEL_KEYS_HPP_
