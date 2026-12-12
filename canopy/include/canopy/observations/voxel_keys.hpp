#ifndef CANOPY__OBSERVATIONS__VOXEL_KEYS_HPP_
#define CANOPY__OBSERVATIONS__VOXEL_KEYS_HPP_

/**
 * @file voxel_keys.hpp
 * @brief Voxels of one size, keyed so a sorted list of keys is a set of voxels.
 */

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>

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

    /// The key of the voxel @p dx, @p dy, @p dz voxels from @p key's.
    [[nodiscard]] static std::uint64_t shifted(std::uint64_t key, int dx, int dy, int dz)
    {
        const auto step = [](std::uint64_t bits, int delta) {
            return static_cast<std::uint64_t>(
                       static_cast<std::int64_t>(bits & kVoxelKeyMask) + delta) &
                   kVoxelKeyMask;
        };
        return (step(key >> 42U, dx) << 42U) | (step(key >> 21U, dy) << 21U) | step(key, dz);
    }

    /// The voxels' edge, m.
    [[nodiscard]] double size() const { return voxel_; }

private:
    double voxel_;
};

}  // namespace canopy

#endif  // CANOPY__OBSERVATIONS__VOXEL_KEYS_HPP_
