#ifndef CANOPY__MAP__WALL_LAYERS_HPP_
#define CANOPY__MAP__WALL_LAYERS_HPP_

/**
 * @file wall_layers.hpp
 * @brief Where a LiDAR saw walls: returns at wall height, and rays that crossed that height empty.
 */

#include <Eigen/Core>
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

#include "canopy/map/grid.hpp"

namespace canopy
{

/// The wall band and how many sightings make a cell a wall or clear.
struct WallParams
{
    double min_z     = 1.4;  ///< Bottom of the band, m above the map.
    double max_z     = 2.2;  ///< Top of the band, m above the map.
    int    min_hits  = 3;    ///< Returns in the band that make a cell a wall.
    int    min_clear = 5;    ///< Rays across the band above a cell that make it clear.
    int    min_cells = 200;  ///< Wall cells seen before the walls are ready to use.
};

/**
 * @brief Per-cell counts of LiDAR returns in a band at wall height, and of rays that crossed it.
 *
 * A wall is what returns in the band; a table the ray passed over leaves the band empty above it.
 * Counts saturate at 65535 and follow the grid when SLAM grows or shifts it.
 */
class WallLayers
{
public:
    explicit WallLayers(WallParams params = {});

    /// Carries the counts onto @p geometry; cells it newly holds start at zero.
    void setGeometry(const GridGeometry& geometry);

    /**
     * @brief Counts one return: a hit where it lands in the band, a clear cell where its ray
     *        crossed the band short of it.
     *
     * @param origin The sensor, map frame, m.
     * @param point  The return, map frame, m.
     */
    void addReturn(const Eigen::Vector3f& origin, const Eigen::Vector3f& point);

    /// Takes counts saved with a world; ignored unless both are sized to the grid.
    void restore(std::vector<std::uint16_t> hits, std::vector<std::uint16_t> clear);

    /// At least WallParams::min_cells wall cells on the current grid.
    [[nodiscard]] bool ready() const;

    /// Cells with at least WallParams::min_hits returns.
    [[nodiscard]] int wallCells() const { return wall_cells_; }

    /// Cells with at least WallParams::min_clear rays across the band.
    [[nodiscard]] int clearedCells() const { return cleared_cells_; }

    /// Returns in the band per cell, row major on the grid.
    [[nodiscard]] const std::vector<std::uint16_t>& hits() const { return hits_; }

    /// Rays across the band per cell, row major on the grid.
    [[nodiscard]] const std::vector<std::uint16_t>& clear() const { return clear_; }

    /// Wall cells, CV_8U 255, grown by @p reach cells.
    [[nodiscard]] cv::Mat walls(int reach) const;

    /// Cells the band was seen across, CV_8U 255.
    [[nodiscard]] cv::Mat cleared() const;

private:
    void recount();

    WallParams                 params_;
    GridGeometry               geometry_;
    std::vector<std::uint16_t> hits_;
    std::vector<std::uint16_t> clear_;
    int                        wall_cells_    = 0;
    int                        cleared_cells_ = 0;
};

}  // namespace canopy

#endif  // CANOPY__MAP__WALL_LAYERS_HPP_
