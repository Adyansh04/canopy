#ifndef CANOPY__WORLD__WORLD_SNAPSHOT_HPP_
#define CANOPY__WORLD__WORLD_SNAPSHOT_HPP_

/**
 * @file world_snapshot.hpp
 * @brief The world model at one moment, immutable, for the threads that only read it.
 *
 * The thread that fuses observations owns every layer. After each change it builds a snapshot
 * and publishes it; queries, the planner and the saver read the latest snapshot and never the
 * layers. A snapshot shares with the one before it every layer and object that did not change
 * (C++ Core Guidelines CP.3: share only immutable data between threads).
 */

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/map/grid.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/objects/passers.hpp"
#include "canopy/rooms/room_model.hpp"

namespace canopy
{

/// Object boxes taken from the map's furniture, by object id.
using FittedBoxes = std::map<int, Footprint>;

/**
 * @brief The world model at one moment: what queries, plans and saves read.
 * @details Nothing in a snapshot changes once it is published. The grids are OpenCV headers
 * that share their buffers with the fusing thread's, which replaces a grid and never writes
 * into one it has shared.
 */
struct WorldSnapshot
{
    /// Counts the snapshots of one builder, from 1.
    std::uint64_t sequence = 0;
    /// The map's grid; no cells before the first map.
    GridGeometry geometry;
    /// The map's cells, classified as kFree, kOccupied or kUnknown, CV_8U.
    cv::Mat cells;
    /// cells with the keep-out mask's cells occupied: what plans and approaches walk on.
    cv::Mat plan;
    /// What the cameras have seen of each target.
    std::shared_ptr<const CoverageMap> coverage;
    /// The rooms and their labels on the grid.
    std::shared_ptr<const RoomModel> rooms;
    /// Object boxes taken from the map, which win over an object's own.
    std::shared_ptr<const FittedBoxes> fitted;
    /// Every object, in the object map's order, then those in a robot's hand (held_by), which
    /// stand nowhere: nothing to walk to or look for.
    std::vector<std::shared_ptr<const MappedObject>> objects;
    /// What happened to confirmed objects, oldest first.
    std::shared_ptr<const std::deque<ObjectEvent>> events;
    /// Where people said things are that no object on the map is.
    std::shared_ptr<const std::vector<ToldThing>> told;
    /// Who passed lately, and stands on no map.
    std::shared_ptr<const std::vector<Passer>> passers;
    /// Sightings that confirm an object.
    int min_observations = 1;

    /// Seen often enough to be real rather than a glimpse still waiting to be confirmed.
    [[nodiscard]] bool confirmed(const MappedObject& object) const
    {
        return object.observations >= min_observations && object.still_seen;
    }

    /// Confirmed and not removed: what queries and the published objects list.
    [[nodiscard]] bool shown(const MappedObject& object) const
    {
        return object.state != ObjectState::kRemoved && confirmed(object);
    }

    /// The box an object shows: the one taken from the map if there is one, else its own.
    [[nodiscard]] Footprint footprintOf(const MappedObject& object) const;

    /// The room a point of the map frame lies in, or nullptr outside every room.
    [[nodiscard]] const Room* roomAt(double x, double y) const;

    /// The objects as plain pointers, valid while this snapshot is.
    [[nodiscard]] std::vector<const MappedObject*> objectPointers() const;
};

/// What a snapshot is made of: the fusing thread's layers, none null, which do not change while
/// it builds.
struct WorldLayers
{
    const GridGeometry*                       geometry = nullptr;
    const cv::Mat*                            cells    = nullptr;
    const cv::Mat*                            plan     = nullptr;
    const CoverageMap*                        coverage = nullptr;
    const RoomModel*                          rooms    = nullptr;
    const std::shared_ptr<const FittedBoxes>* fitted   = nullptr;
    const ObjectMap*                          objects  = nullptr;
    /// Replaced, never written into, when somebody moves.
    const std::shared_ptr<const std::vector<Passer>>* passers = nullptr;
};

/**
 * @class SnapshotBuilder
 * @brief Builds snapshots that share with the previous one what did not change.
 * @details Belongs to the thread that changes the layers. A layer is copied when its version,
 * grid buffer or pointer moved; an object is copied when it differs from its copy in the last
 * snapshot, and shared otherwise.
 */
class SnapshotBuilder
{
public:
    /**
     * @brief The snapshot of @p layers.
     *
     * @param[in] layers The layers, unchanged while this runs.
     * @return The last snapshot itself when nothing moved since it was built, else a new one
     *         sharing what did not change.
     */
    [[nodiscard]] std::shared_ptr<const WorldSnapshot> build(const WorldLayers& layers);

    /// The last snapshot built, nullptr before the first.
    [[nodiscard]] const std::shared_ptr<const WorldSnapshot>& last() const { return last_; }

    /// Forgets the last snapshot, so the next one is built whole.
    void reset();

private:
    /// What moves when a layer changes.
    struct Versions
    {
        GridGeometry       geometry;
        const void*        cells    = nullptr;
        const void*        plan     = nullptr;
        std::uint64_t      coverage = 0;
        std::uint64_t      rooms    = 0;
        std::uint64_t      objects  = 0;
        const FittedBoxes* fitted   = nullptr;
        const void*        passers  = nullptr;

        friend bool operator==(const Versions&, const Versions&) = default;
    };

    /// The last snapshot's copy of object @p id, or nullptr.
    [[nodiscard]] const std::shared_ptr<const MappedObject>* lastCopy(int id) const;

    std::shared_ptr<const WorldSnapshot> last_;
    Versions                             versions_;
    // last_'s objects as (id, index), sorted by id.
    std::vector<std::pair<int, std::uint32_t>> by_id_;
};

}  // namespace canopy

#endif  // CANOPY__WORLD__WORLD_SNAPSHOT_HPP_
