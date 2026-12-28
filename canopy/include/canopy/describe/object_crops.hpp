#ifndef CANOPY__DESCRIBE__OBJECT_CROPS_HPP_
#define CANOPY__DESCRIBE__OBJECT_CROPS_HPP_

/**
 * @file object_crops.hpp
 * @brief The pictures a describer names an object from: its best view, and its other sides.
 */

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <numbers>
#include <ranges>
#include <span>
#include <vector>

#include "canopy/store/world_store.hpp"

namespace canopy
{

/// An object cut out of a camera image.
struct ObjectCrop
{
    Jpeg   jpeg;
    double score = 0.0;  ///< How well it shows the object, as ObservationOutcome::view_score.
    /// From the object to the camera, map frame, rad; NaN when nobody knows, as after a restart.
    double bearing = 0.0;
};

/**
 * @class ObjectCrops
 * @brief The best crop of each side of each object, a few sides each.
 * @details The front of a printer says what it is and its back is a box: one view, however good,
 * may be the wrong one.
 */
class ObjectCrops
{
public:
    /// Views from bearings at least this far apart show different sides, rad.
    static constexpr double kOtherSide = std::numbers::pi / 3.0;
    /// Sides kept of an object: with the best view, what a describer is shown at once.
    static constexpr std::size_t kMostSides = 3;

    /// Whether a crop of object @p id scoring @p score from @p bearing shows more than those kept.
    [[nodiscard]] bool wants(int id, double score, double bearing) const;

    /**
     * @brief Keeps @p crop of object @p id, in place of a lesser one of the same side.
     * @return Whether it shows a side no other crop shows, or is the best view so far.
     */
    bool keep(int id, ObjectCrop crop);

    /// The crops of object @p id, best first; empty when there is none.
    [[nodiscard]] std::span<const ObjectCrop> of(int id) const;
    [[nodiscard]] bool                        contains(int id) const { return crops_.contains(id); }

    /// The objects that have crops, by id, ascending.
    [[nodiscard]] auto ids() const { return std::views::keys(crops_); }

    /// Gives the crops of object @p from to object @p to, which has none.
    void move(int from, int to);
    void erase(int id) { crops_.erase(id); }
    void clear() { crops_.clear(); }

    /// Drops the crops of the objects @p keep does not hold for.
    template <typename Keep>
    void prune(const Keep& keep)
    {
        std::erase_if(crops_, [&keep](const auto& entry) { return !keep(entry.first); });
    }

    /// The best crop of each object, as a world is saved with.
    [[nodiscard]] Crops best() const;

private:
    std::map<int, std::vector<ObjectCrop>> crops_;  // Best first.
};

}  // namespace canopy

#endif  // CANOPY__DESCRIBE__OBJECT_CROPS_HPP_
