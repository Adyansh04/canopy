#ifndef CANOPY__STORE__DETAIL__WORLD_FORMAT_HPP_
#define CANOPY__STORE__DETAIL__WORLD_FORMAT_HPP_

/**
 * @file world_format.hpp
 * @brief The saved world's file magic and version numbers, shared by its reader and writer. Not
 *        part of the public API.
 */

#include <cstdint>

namespace canopy::detail
{

inline constexpr std::uint32_t kMagic = 0x59504E43U;  // ASCII "CNPY".
// Worlds saved before canopy was robot-neutral; scripts/upgrade_world.py rewrites them.
inline constexpr std::uint32_t kRetiredMagic = 0x4D573147U;  // ASCII "G1WM".
inline constexpr std::uint32_t kVersion      = 1;            // world.yaml and objects.bin.

// coverage.bin: 2 adds the floor plan and the wall layers, and drops the unread view directions.
inline constexpr std::uint32_t kCoverageVersion = 2;

}  // namespace canopy::detail

#endif  // CANOPY__STORE__DETAIL__WORLD_FORMAT_HPP_
