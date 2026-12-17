/**
 * @file test_ray_clearing.cpp
 * @brief Free space from depth views: a shifted table shrinks where it stood, an object behind
 *        another keeps its voxels and its belief, and a small one outlasts far views.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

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

const Box kCube{ "cube", { 2.50, 1.30, 0.75 }, { 2.55, 1.35, 0.80 } };
const Box kCan{ "can", { 2.51, 1.32, 0.75 }, { 2.59, 1.40, 0.87 } };

/// A camera on a robot's arm, looking down at table tops.
Camera armCamera()
{
    return { .intrinsics = { 910.0, 910.0, 640.0, 360.0, 1280, 720 },
             .height     = 1.57,
             .pitch      = 0.45 };
}

/// A map that holds @p thing, on the table, after three close looks.
ObjectMap mapWith(const Box& thing, const ObjectMapParams& params)
{
    const Camera camera = armCamera();
    const auto   close  = camera.pose(2.5, -0.2, std::numbers::pi / 2.0);
    ObjectMap    map(params);
    for (const double stamp : { 1.0, 2.0, 2.5 })
    {
        fuse(map, render(camera, close, { kTable, thing, kWall }, { thing }, stamp));
    }
    return map;
}

TEST(RayClearing, ASmallObjectOutlastsFarViewsWhosePosesAreALittleOff)
{
    const Camera    camera = armCamera();
    const auto      far    = camera.pose(2.5, -1.2, std::numbers::pi / 2.0);
    ObjectMapParams params;
    params.still_pose_error_rad = 0.004;
    ObjectMap map               = mapWith(kCube, params);
    const int id                = byLabel(map, "cube")->id;
    double    stamp             = 3.0;
    for (const double yaw_off : { -0.005, 0.0, 0.005 })
    {
        for (const double y_off : { -0.015, 0.0, 0.015 })
        {
            Frame frame = render(camera, far, { kTable, kCube, kWall }, {}, stamp);
            frame.input.map_from_camera =
                camera.pose(2.5, -1.2 + y_off, (std::numbers::pi / 2.0) + yaw_off);
            fuse(map, frame);
            stamp += 1.0;
        }
    }
    EXPECT_GT(std::as_const(map).find(id)->existence.probability(stamp), 0.9);
}

TEST(RayClearing, ASmallObjectTakenAwayIsNoticed)
{
    const Camera    camera = armCamera();
    const auto      far    = camera.pose(2.5, -1.2, std::numbers::pi / 2.0);
    ObjectMapParams params;
    params.still_pose_error_rad = 0.004;
    ObjectMap map               = mapWith(kCan, params);
    const int id                = byLabel(map, "can")->id;
    for (const double stamp : { 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 })
    {
        fuse(map, render(camera, far, { kTable, kWall }, {}, stamp));
    }
    EXPECT_EQ(std::as_const(map).find(id)->state, ObjectState::kRemoved);
}

TEST(RayClearing, FarViewsLeaveASmallObjectItsTop)
{
    // Its top, 1 cm under the centre of its top voxels, is all a far view passes over.
    const Box       tin{ "tin", { 2.51, 1.32, 0.75 }, { 2.59, 1.40, 0.85 } };
    const Camera    camera = armCamera();
    const auto      far    = camera.pose(2.5, -1.2, std::numbers::pi / 2.0);
    ObjectMapParams params;
    ObjectMap       map    = mapWith(tin, params);
    const auto      voxels = byLabel(map, "tin")->voxels.size();
    const double    top    = byLabel(map, "tin")->z_max;
    for (const double stamp : { 3.0, 4.0, 5.0, 6.0 })
    {
        fuse(map, render(camera, far, { kTable, tin, kWall }, {}, stamp));
    }
    EXPECT_EQ(byLabel(map, "tin")->voxels.size(), voxels);
    EXPECT_NEAR(byLabel(map, "tin")->z_max, top, 1e-9);  // m
}

TEST(RayClearing, TheFramesOfOneStopAreOneLook)
{
    const Camera    camera = armCamera();
    const auto      far    = camera.pose(2.5, -1.2, std::numbers::pi / 2.0);
    ObjectMapParams params;
    params.view_absence_gap_s = 1.0;
    ObjectMap map             = mapWith(kCan, params);
    const int id              = byLabel(map, "can")->id;
    for (const double stamp : { 3.5, 3.6, 3.7, 3.8, 4.5 })
    {
        fuse(map, render(camera, far, { kTable, kWall }, {}, stamp));
        EXPECT_DOUBLE_EQ(
            std::as_const(map).find(id)->existence.lastAbsent(),
            stamp < 4.5 ? 3.5 : 4.5);
    }
}

/// A LiDAR's returns over the table's directions, cast into @p scene.
std::vector<Eigen::Vector3f> scanOf(const Eigen::Vector3d& origin, const std::vector<Box>& scene)
{
    std::vector<Eigen::Vector3f> points;
    // Every quarter degree, 90 to 135 degrees of azimuth and -35 to -2 of elevation.
    for (int column = 0; column <= 180; ++column)
    {
        for (int row = 0; row <= 132; ++row)
        {
            const double          a = (90.0 + (0.25 * column)) * std::numbers::pi / 180.0;
            const double          e = (-35.0 + (0.25 * row)) * std::numbers::pi / 180.0;
            const Eigen::Vector3d direction(
                std::cos(e) * std::cos(a),
                std::cos(e) * std::sin(a),
                std::sin(e));
            const double t = castRay(origin, direction, scene);
            if (std::isfinite(t) && t < 8.0)
            {
                points.emplace_back((origin + (t * direction)).cast<float>());
            }
        }
    }
    return points;
}

/// Fuses one scan from @p origin of @p scene at @p stamp.
void fuseScan(
    ObjectMap& map, const Eigen::Vector3d& origin, const std::vector<Box>& scene, double stamp)
{
    const std::vector<Eigen::Vector3f> points = scanOf(origin, scene);
    ObservationBatch                   batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
    batch.add(SourceView{
        ScanView{ .source = 0, .stamp = stamp, .points = points, .origin = origin.cast<float>() } });
    map.integrate(batch, stamp);
}

TEST(RayClearing, ALidarShowsAGoneTableGoneOnceAGap)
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
    const int             id     = table->id;
    const std::size_t     voxels = table->voxels.size();
    const double          before = table->existence.probability(3.0);
    const Eigen::Vector3d lidar(1.6, -1.5, 1.23);
    fuseScan(map, lidar, { kBackWall }, 3.0);
    table = std::as_const(map).find(id);
    ASSERT_NE(table, nullptr);
    EXPECT_LT(table->existence.probability(3.0), before);
    EXPECT_DOUBLE_EQ(table->existence.lastAbsent(), 3.0);
    EXPECT_EQ(table->voxels.size(), voxels);
    // Its next scans are the same look again until the gap has passed.
    fuseScan(map, lidar, { kBackWall }, 3.5);
    EXPECT_DOUBLE_EQ(std::as_const(map).find(id)->existence.lastAbsent(), 3.0);
    fuseScan(map, lidar, { kBackWall }, 4.5);
    EXPECT_DOUBLE_EQ(std::as_const(map).find(id)->existence.lastAbsent(), 4.5);
}

TEST(RayClearing, ALidarThatSeesTheTableLeavesIt)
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
    const int    id          = table->id;
    const double last_absent = table->existence.lastAbsent();
    fuseScan(map, Eigen::Vector3d(1.6, -1.5, 1.23), { kHere, kBackWall }, 3.0);
    table = std::as_const(map).find(id);
    ASSERT_NE(table, nullptr);
    EXPECT_DOUBLE_EQ(table->existence.lastAbsent(), last_absent);
    EXPECT_GT(table->existence.probability(3.0), 0.9);
}

TEST(RayClearing, AnObjectShowsItsSilhouetteUnlessSomethingStandsBeforeIt)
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
    const auto view_of = [&](const Frame& frame) {
        return DepthView{ .stamp           = 3.0,
                          .depth           = frame.input.depth,
                          .intrinsics      = frame.input.intrinsics,
                          .map_from_camera = frame.input.map_from_camera };
    };
    const Frame clear = render(camera, pose, { kHere, kBackWall }, {}, 3.0);
    const auto  shown = map.silhouette(*table, view_of(clear), 32);
    ASSERT_TRUE(shown.has_value());
    EXPECT_GT(shown->width, 60);
    EXPECT_GT(std::ranges::count(shown->mask, std::uint8_t{ 255 }), shown->width * 4);
    const Box   cabinet{ "cabinet", { -0.2, 0.0, 0.0 }, { 1.5, 0.3, 1.5 } };
    const Frame hidden = render(camera, pose, { cabinet, kHere, kBackWall }, {}, 3.0);
    EXPECT_FALSE(map.silhouette(*table, view_of(hidden), 32).has_value());
}

}  // namespace
}  // namespace canopy
