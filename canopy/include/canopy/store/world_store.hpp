#ifndef CANOPY__STORE__WORLD_STORE_HPP_
#define CANOPY__STORE__WORLD_STORE_HPP_

/**
 * @file world_store.hpp
 * @brief Saving and loading the world model next to the map it was built on.
 *
 * world.yaml holds what people read (rooms, object labels, names, poses), objects.bin the voxels
 * and embeddings, coverage.bin the camera coverage layers and the occupancy classes they were
 * built on. A world is only reloaded onto the grid it was built on (worldFits()), so a
 * re-mapped building starts clean instead of wearing someone else's objects.
 */

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "canopy/objects/object_map.hpp"
#include "canopy/rooms/room_model.hpp"

namespace canopy
{

/// Everything a saved world holds, as saveWorld() writes it and loadWorld() reads it.
struct SavedWorld
{
    GridGeometry                  geometry;
    std::vector<std::uint8_t>     cells;  ///< Cell classes of the map it was built on.
    std::vector<std::uint8_t>     plan;  ///< Its floor plan (floor_plan.pgm); empty from old saves.
    int                           next_room   = 1;
    int                           next_object = 1;    ///< Ids are never reused, nor their crops.
    double                        voxel       = 0.0;  ///< Objects' voxel edge, m; 0 from old saves.
    std::vector<RoomRecord>       rooms;
    std::vector<RoomCut>          room_cuts;  ///< Lines that part rooms by their use.
    std::vector<MappedObject>     objects;
    std::vector<ObjectEvent>      events;  ///< What happened to the objects; empty from old saves.
    std::vector<ToldThing>        told;  ///< Where people said things are that are not on the map.
    std::set<std::pair<int, int>> told_apart;  ///< Objects a person said are not one.
    /// Tables and shelves seen to be two; empty from old saves.
    std::set<std::pair<int, int>> open_between;
    std::vector<std::string>   words;  ///< What tasks had detectors look for; empty from old saves.
    std::vector<std::uint8_t>  quality;
    std::vector<std::uint8_t>  surface_quality;
    std::vector<std::uint8_t>  flags;
    std::vector<std::uint16_t> structure_hits;  ///< Wall-height LiDAR returns per cell.
    std::vector<std::uint16_t> band_clear;      ///< Rays that crossed the wall band per cell.
    /// When each target and surface was last seen well, s after seen_origin_s; empty from old
    /// saves.
    std::vector<float> seen_at;
    std::vector<float> surface_seen_at;
    double             seen_origin_s = 0.0;  ///< s.
    double saved_stamp_s = 0.0;  ///< The saving node's clock at the save, s; 0 from old saves.
    double saved_wall_s  = 0.0;  ///< Wall-clock time of the save, s since the epoch; 0 from old.
};

/**
 * @brief How far a saved world's stamps move to sit in the loading node's clock.
 * @details The save lies the wall-clock time since it before @p now_stamp_s: a clock that starts
 * again with each run, as simulated time does, then still sees how long ago things were. On a
 * clock that is the wall clock the shift is zero.
 *
 * @param world       The saved world.
 * @param now_stamp_s The loading node's clock, s.
 * @param now_wall_s  Wall-clock time, s since the epoch.
 * @return The shift, s; zero for a world saved without its times.
 */
[[nodiscard]] double sessionShift(const SavedWorld& world, double now_stamp_s, double now_wall_s);

/// Moves every stamp of @p world by @p shift_s: objects, their sightings and beliefs, and events.
void shiftTimes(SavedWorld& world, double shift_s);

/**
 * @brief Writes @p world into @p directory, creating it; each file is replaced atomically.
 * @return An empty string on success, else what failed.
 */
std::string saveWorld(const std::string& directory, const SavedWorld& world);

/**
 * @brief Whether a saved world belongs on this map: same grid within a centimetre, and nearly
 * every cell classed alike, as the map it was built on or as its floor plan, which worlds from
 * before floor_plan.pgm have in map.pgm. What lies behind a surface counts for nothing
 * (surfacesOnly()). A new map does not fit.
 *
 * @param world      The saved world.
 * @param cells         Cell classes of the current map on @p geometry, CV_8UC1.
 * @param geometry      The current map's grid.
 * @param min_agreement Share of cells, 0 to 1, that must be classed alike.
 */
bool worldFits(
    const SavedWorld& world, const cv::Mat& cells, const GridGeometry& geometry,
    double min_agreement = 0.97);

/**
 * @brief Writes a map as <name>.pgm and <name>.yaml, as map_saver would and map_server reads them.
 *
 * @param name  `map` for the map a robot localises on when the world is resumed, `floor_plan` for
 * the closed plan people and the map editor look at.
 * @param cells Cell classes on @p geometry, CV_8UC1.
 * @return An empty string on success, else what failed.
 */
std::string saveOccupancy(
    const std::string& directory, const std::string& name, const cv::Mat& cells,
    const GridGeometry& geometry);

/// Which write of world.yaml is on disk: every save renames a new file into place.
struct WorldStamp
{
    std::uint64_t inode                               = 0;
    std::int64_t  mtime_ns                            = 0;
    bool          operator==(const WorldStamp&) const = default;
};

/// world.yaml's stamp in @p directory, if there is one: whether someone else wrote it since.
[[nodiscard]] std::optional<WorldStamp> worldStamp(const std::string& directory);

/**
 * @brief Holds @p directory's `.lock` while a world is read or written, so a map editor saving the
 * same world never interleaves its files with this process's.
 *
 * The lock is taken on construction, waiting for any other holder, and released on destruction.
 */
class WorldLock
{
public:
    /**
     * @param directory The world's directory, created if missing.
     * @param exclusive True to write, which excludes everyone else; false to read, which shares
     *                  the lock with other readers.
     */
    WorldLock(const std::string& directory, bool exclusive);
    ~WorldLock();
    WorldLock(const WorldLock&)            = delete;
    WorldLock& operator=(const WorldLock&) = delete;
    WorldLock(WorldLock&&)                 = delete;
    WorldLock& operator=(WorldLock&&)      = delete;

private:
    int fd_ = -1;
};

/// An encoded picture, shared with the threads that write and send it.
using Jpeg = std::shared_ptr<const std::vector<std::uint8_t>>;

/// Each object's best crop, by object id.
using Crops = std::map<int, Jpeg>;

/**
 * @brief Writes @p crops as crops/O<id>.jpg under @p directory, and removes the crop files of
 *        objects no longer in it.
 * @return Empty on success, else what failed.
 */
std::string saveCrops(const std::string& directory, const Crops& crops);

/// Deletes the crop files of the objects in @p ids under @p directory.
void forgetCrops(const std::string& directory, const std::vector<int>& ids);

/// The crops saved under @p directory for the objects in @p ids; missing files are skipped.
[[nodiscard]] Crops loadCrops(const std::string& directory, const std::vector<int>& ids);

/**
 * @brief Reads a world saveWorld() wrote.
 * @details Does not throw: a missing, damaged or impossible file is reported through @p error.
 * @param directory The world's directory.
 * @param error     Set to what failed when nothing is returned.
 * @return The world, or std::nullopt when it cannot be read.
 */
std::optional<SavedWorld> loadWorld(const std::string& directory, std::string& error);

/**
 * @brief Moves a saved world out of @p directory into a new subdirectory, @p aside, so a world
 * that does not fit this map is kept rather than saved over.
 * @return An empty string on success, else what failed.
 */
std::string setAsideWorld(const std::string& directory, std::string& aside, bool with_views = true);

}  // namespace canopy

#endif  // CANOPY__STORE__WORLD_STORE_HPP_
