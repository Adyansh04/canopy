#ifndef CANOPY__ROOMS__ROOM_USES_HPP_
#define CANOPY__ROOMS__ROOM_USES_HPP_

/**
 * @file room_uses.hpp
 * @brief Where one open room is two: a kitchen on one side and a living room on the other.
 *
 * No wall says so, but the furniture does. A straight line along the walls parts the room when what
 * stands on its two sides fits two types of room far better than all of it fits one.
 */

#include <Eigen/Core>
#include <optional>
#include <string>
#include <vector>

#include "canopy/map/grid.hpp"
#include "canopy/rooms/room_segmentation.hpp"
#include "canopy/rooms/room_typing.hpp"

namespace canopy
{

struct RoomUseParams
{
    bool enabled = true;
    /// How much likelier two rooms must be than one, as the logarithm of the ratio.
    double min_gain = 3.0;
    /// Kinds of thing on each side that say something about a room.
    int    min_kinds = 2;
    double min_area  = 4.0;  ///< Of each side, m^2.
};

/// Something that stands in a room, in the detector's word for it.
struct Furnishing
{
    std::string label;
    Footprint   box;
};

/**
 * @brief The line that best parts one room by its uses.
 * @details Only between two types of `table.open_plan`: a desk in a bedroom makes no office. It
 * runs along or across the walls, midway between what stands on either side.
 *
 * @param things What stands in the room.
 * @param yaw    The walls' yaw, rad.
 * @param table  Room types and their objects.
 * @return Nothing when all of it fits one room about as well.
 */
[[nodiscard]] std::optional<RoomCut> cutByUse(
    const std::vector<Furnishing>& things, double yaw, const RoomTypeTable& table,
    const RoomUseParams& params);

}  // namespace canopy

#endif  // CANOPY__ROOMS__ROOM_USES_HPP_
