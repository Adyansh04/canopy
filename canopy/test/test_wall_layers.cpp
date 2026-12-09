/**
 * @file test_wall_layers.cpp
 * @brief LiDAR returns at wall height make walls; rays across the band clear what they pass over.
 */

#include <gmock/gmock.h>

#include <Eigen/Core>
#include <cstdint>
#include <vector>

#include "canopy/map/wall_layers.hpp"

namespace canopy
{
namespace
{

const GridGeometry    kGrid{ 0.1, 0.0, 0.0, 50, 50 };  // 5 m square, 10 cm cells.
const Eigen::Vector3f kSensor(0.5F, 2.5F, 1.8F);       // In the band.

std::uint8_t at(const cv::Mat& mask, double x, double y, const GridGeometry& grid = kGrid)
{
    const CellIndex cell = grid.toCell(x, y);
    return mask.at<std::uint8_t>(cell.y, cell.x);
}

WallLayers layersOn(const GridGeometry& grid, WallParams params = {})
{
    WallLayers layers(params);
    layers.setGeometry(grid);
    return layers;
}

TEST(WallLayers, MarksAWallWhereEnoughReturnsLandInTheBand)
{
    WallLayers            layers = layersOn(kGrid);
    const Eigen::Vector3f wall(4.05F, 2.55F, 1.8F);
    layers.addReturn(kSensor, wall);
    layers.addReturn(kSensor, wall);
    EXPECT_EQ(layers.wallCells(), 0);
    layers.addReturn(kSensor, wall);
    EXPECT_EQ(layers.wallCells(), 1);
    EXPECT_EQ(at(layers.walls(0), 4.05, 2.55), 255);
    EXPECT_EQ(at(layers.walls(1), 4.15, 2.55), 255);  // Grown by a cell.
    EXPECT_EQ(at(layers.walls(0), 4.15, 2.55), 0);
}

TEST(WallLayers, ClearsTheCellsARayCrossedInTheBandShortOfTheWall)
{
    WallLayers            layers = layersOn(kGrid);
    const Eigen::Vector3f wall(4.05F, 2.55F, 1.8F);
    for (int i = 0; i < 5; ++i)
    {
        layers.addReturn(kSensor, wall);
    }
    const cv::Mat cleared = layers.cleared();
    EXPECT_EQ(at(cleared, 2.0, 2.52), 255);
    EXPECT_EQ(at(cleared, 4.05, 2.55), 0);
    EXPECT_GT(layers.clearedCells(), 30);
}

TEST(WallLayers, PassesOverATableBelowTheBand)
{
    WallLayers            layers = layersOn(kGrid);
    const Eigen::Vector3f table_top(3.0F, 2.5F, 0.75F);
    for (int i = 0; i < 5; ++i)
    {
        layers.addReturn(kSensor, table_top);
    }
    EXPECT_EQ(layers.wallCells(), 0);
    const cv::Mat cleared = layers.cleared();
    // The ray leaves the band 0.95 m out, where it drops below 1.4 m.
    EXPECT_EQ(at(cleared, 1.0, 2.5), 255);
    EXPECT_EQ(at(cleared, 2.5, 2.5), 0);
}

TEST(WallLayers, KeepsItsWallsWhereTheyAreWhenTheMapGrows)
{
    WallLayers            layers = layersOn(kGrid);
    const Eigen::Vector3f wall(4.05F, 2.55F, 1.8F);
    for (int i = 0; i < 3; ++i)
    {
        layers.addReturn(kSensor, wall);
    }
    const GridGeometry grown{ 0.1, -1.0, -1.0, 70, 70 };
    layers.setGeometry(grown);
    EXPECT_EQ(layers.wallCells(), 1);
    EXPECT_EQ(layers.hits().size(), grown.cellCount());
    EXPECT_EQ(at(layers.walls(0), 4.05, 2.55, grown), 255);
}

TEST(WallLayers, RestoresOnlyLayersSizedToItsGrid)
{
    WallLayers layers = layersOn(kGrid);
    layers.restore(std::vector<std::uint16_t>(10, 9), std::vector<std::uint16_t>(10, 9));
    EXPECT_EQ(layers.wallCells(), 0);
    std::vector<std::uint16_t> hits(kGrid.cellCount(), 0);
    hits[7] = 3;
    layers.restore(hits, std::vector<std::uint16_t>(kGrid.cellCount(), 5));
    EXPECT_EQ(layers.wallCells(), 1);
    EXPECT_EQ(layers.clearedCells(), static_cast<int>(kGrid.cellCount()));
}

TEST(WallLayers, IsReadyOnceEnoughWallCellsAreSeen)
{
    WallParams params;
    params.min_hits   = 1;
    params.min_cells  = 2;
    WallLayers layers = layersOn(kGrid, params);
    layers.addReturn(kSensor, Eigen::Vector3f(4.05F, 1.05F, 1.8F));
    EXPECT_FALSE(layers.ready());
    layers.addReturn(kSensor, Eigen::Vector3f(4.05F, 3.05F, 1.8F));
    EXPECT_TRUE(layers.ready());
}

}  // namespace
}  // namespace canopy
