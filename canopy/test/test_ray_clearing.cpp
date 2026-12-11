/**
 * @file test_ray_clearing.cpp
 * @brief Free space from depth views: a shifted table shrinks where it stood, and an object behind
 *        another keeps its voxels and its belief.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numbers>
#include <utility>

#include "object_scene.hpp"

namespace canopy
{
namespace
{

/// A camera pitched for a long view over a table 3 m ahead.
Camera longView()
{
    Camera camera;
    camera.pitch = 0.3;
    return camera;
}

const Box kHere{ "table", { 0.2, 1.0, 0.0 }, { 1.0, 1.6, 0.75 } };
// Most of it still where it stood, so the view detects the same table.
const Box kShifted{ "table", { 0.5, 1.0, 0.0 }, { 1.3, 1.6, 0.75 } };
// Behind the table, for the depth past its top to land on within range.
const Box kBackWall{ "wall", { -3.0, 3.0, 0.0 }, { 4.0, 3.2, 2.5 } };

/// Voxels of @p object above the lowest 0.2 m whose centres pass @p inside.
template <typename Inside>
int voxelsAbove(const ObjectMap& map, const MappedObject& object, Inside inside)
{
    return static_cast<int>(std::ranges::count_if(object.voxels, [&](std::uint64_t key) {
        const Eigen::Vector3d centre = map.centreOf(key);
        return centre.z() > 0.2 && inside(centre);
    }));
}

TEST(RayClearing, AShiftedTableShrinksWhereItStood)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere, kBackWall }, { kHere }, stamp));
    }
    const MappedObject* table = byLabel(map, "table");
    ASSERT_NE(table, nullptr);
    const int  id      = table->id;
    const auto vacated = [](const Eigen::Vector3d& centre) { return centre.x() < 0.42; };
    ASSERT_GT(voxelsAbove(map, *table, vacated), 0);
    for (const double stamp : { 3.0, 4.0 })
    {
        fuse(map, render(camera, pose, { kShifted, kBackWall }, { kShifted }, stamp));
    }
    EXPECT_EQ(countActive(map), 1);
    table = std::as_const(map).find(id);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(voxelsAbove(map, *table, vacated), 0);
    EXPECT_GT(voxelsAbove(map, *table, [](const Eigen::Vector3d& c) { return c.x() > 1.05; }), 0);
    EXPECT_GT(table->existence.probability(4.0), 0.9);
}

TEST(RayClearing, AnObjectBehindAnotherKeepsItsVoxelsAndItsBelief)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    const MappedObject* table = byLabel(map, "table");
    ASSERT_NE(table, nullptr);
    const int         id     = table->id;
    const std::size_t voxels = table->voxels.size();
    // A cabinet, never detected, stands between the camera and the table.
    const Box cabinet{ "cabinet", { -0.2, 0.0, 0.0 }, { 1.5, 0.3, 1.5 } };
    for (const double stamp : { 3.0, 4.0, 5.0 })
    {
        fuse(map, render(camera, pose, { cabinet, kHere }, {}, stamp));
    }
    table = std::as_const(map).find(id);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->voxels.size(), voxels);
    EXPECT_EQ(table->state, ObjectState::kActive);
    EXPECT_GT(table->existence.probability(5.0), 0.9);
}

}  // namespace
}  // namespace canopy
