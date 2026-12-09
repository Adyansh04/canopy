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
#include <optional>
#include <string>
#include <vector>

#include "canopy/objects/object_map.hpp"
#include "canopy/rooms/room_model.hpp"

namespace canopy
{

/// Everything a saved world holds, as saveWorld() writes it and loadWorld() reads it.
struct WorldSnapshot
{
    GridGeometry               geometry;
    std::vector<std::uint8_t>  cells;  ///< Cell classes of the map it was built on.
    std::vector<std::uint8_t>  plan;   ///< The floor plan saved as map.pgm; empty from old saves.
    int                        next_room   = 1;
    int                        next_object = 1;    ///< Ids are never reused, nor their crops.
    double                     voxel       = 0.0;  ///< Objects' voxel edge, m; 0 from old saves.
    std::vector<RoomRecord>    rooms;
    std::vector<MappedObject>  objects;
    std::vector<ObjectEvent>   events;  ///< What happened to the objects; empty from old saves.
    std::vector<std::uint8_t>  quality;
    std::vector<std::uint8_t>  surface_quality;
    std::vector<std::uint8_t>  flags;
    std::vector<std::uint16_t> structure_hits;  ///< Wall-height LiDAR returns per cell.
    std::vector<std::uint16_t> band_clear;      ///< Rays that crossed the wall band per cell.
};

/**
 * @brief Writes @p snapshot into @p directory, creating it; each file is replaced atomically.
 * @return An empty string on success, else what failed.
 */
std::string saveWorld(const std::string& directory, const WorldSnapshot& snapshot);

/**
 * @brief Whether a saved world belongs on this map: same grid within a centimetre, and nearly
 * every cell classed alike, as the map it was built on or as its floor plan (map.pgm, which is
 * what map_server serves back). A new map does not fit.
 *
 * @param snapshot      The saved world.
 * @param cells         Cell classes of the current map on @p geometry, CV_8UC1.
 * @param geometry      The current map's grid.
 * @param min_agreement Share of cells, 0 to 1, that must be classed alike.
 */
bool worldFits(
    const WorldSnapshot& snapshot, const cv::Mat& cells, const GridGeometry& geometry,
    double min_agreement = 0.97);

/**
 * @brief Writes a map as map.pgm and map.yaml, as map_saver would, so the map the world was built
 * on is kept beside it and map_server can serve it back.
 *
 * @param cells Cell classes on @p geometry, CV_8UC1.
 * @return An empty string on success, else what failed.
 */
std::string
saveOccupancy(const std::string& directory, const cv::Mat& cells, const GridGeometry& geometry);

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

/// Each object's best crop as JPEG bytes, by object id.
using Crops = std::map<int, std::vector<std::uint8_t>>;

/**
 * @brief Writes @p crops as crops/O<id>.jpg under @p directory, and removes the crop files of
 *        objects no longer in it.
 * @return Empty on success, else what failed.
 */
std::string saveCrops(const std::string& directory, const Crops& crops);

/// The crops saved under @p directory for the objects in @p ids; missing files are skipped.
[[nodiscard]] Crops loadCrops(const std::string& directory, const std::vector<int>& ids);

/**
 * @brief Reads a snapshot written by saveWorld().
 * @details Does not throw: a missing, damaged or impossible file is reported through @p error.
 * @param directory The world's directory.
 * @param error     Set to what failed when nothing is returned.
 * @return The snapshot, or std::nullopt when the world cannot be read.
 */
std::optional<WorldSnapshot> loadWorld(const std::string& directory, std::string& error);

/**
 * @brief Moves a saved world out of @p directory into a new subdirectory, @p aside, so a world
 * that does not fit this map is kept rather than saved over.
 * @return An empty string on success, else what failed.
 */
std::string setAsideWorld(const std::string& directory, std::string& aside);

}  // namespace canopy

#endif  // CANOPY__STORE__WORLD_STORE_HPP_
