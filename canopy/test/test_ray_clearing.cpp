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
#include <tuple>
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

// Between a bed and the corner of a room, with something right behind each side but its front.
const Box kCabinet{ "cabinet", { 1.0, 2.56, 0.0 }, { 1.56, 2.98, 0.7 } };
const Box kSideWall{ "wall", { 1.58, -3.0, 0.0 }, { 1.8, 3.2, 2.5 } };
const Box kBed{ "bed", { -0.5, 0.95, 0.0 }, { 0.98, 2.98, 0.6 } };

/// The view of the corner from @p x, @p y, by a camera as a robot's chest has it.
std::pair<Camera, Eigen::Isometry3d> towardsTheCorner(double x, double y, double yaw_off = 0.0)
{
    Camera camera;
    camera.height = 1.03;
    camera.pitch  = 0.349;
    return { camera, camera.pose(x, y, std::atan2(2.8 - y, 1.28 - x) + yaw_off) };
}

/// A map that holds the cabinet in its corner, seen from two sides.
ObjectMap mapWithTheCabinet()
{
    ObjectMap map;
    double    stamp = 1.0;
    for (const auto& [x, y] : { std::pair{ 0.4, 0.3 }, std::pair{ 1.3, 0.8 } })
    {
        const auto [camera, pose] = towardsTheCorner(x, y);
        for (int look = 0; look < 2; ++look)
        {
            fuse(
                map,
                render(camera, pose, { kCabinet, kBed, kBackWall, kSideWall }, { kCabinet }, stamp));
            stamp += 1.0;
        }
    }
    return map;
}

TEST(RayClearing, AThingTakenFromAgainstAWallIsNoticed)
{
    // From across the bed, a third of what shows about where it stood is the walls and the bed, and
    // more with the robot some centimetres off its place.
    for (const auto& [x, y, off] : { std::tuple{ -0.3, 0.6, 0.0 },
                                     std::tuple{ -0.8, 1.6, 0.0 },
                                     std::tuple{ -0.3, 0.6, 0.05 } })
    {
        ObjectMap map             = mapWithTheCabinet();
        const int id              = byLabel(map, "cabinet")->id;
        const auto [camera, pose] = towardsTheCorner(x, y);
        for (int stamp = 10; stamp < 18; ++stamp)
        {
            Frame frame = render(camera, pose, { kBed, kBackWall, kSideWall }, {}, stamp);
            frame.input.map_from_camera.translation().y() -= off;
            fuse(map, frame);
        }
        const MappedObject* left = std::as_const(map).find(id);
        EXPECT_TRUE(left == nullptr || left->state != ObjectState::kActive)
            << "from " << x << ", " << y << ", " << off << " m off";
    }
}

TEST(RayClearing, AThingAgainstAWallThatTheDetectorMissesStays)
{
    ObjectMap map   = mapWithTheCabinet();
    const int id    = byLabel(map, "cabinet")->id;
    double    stamp = 10.0;
    for (const double yaw_off : { -0.026, 0.0, 0.026 })
    {
        for (const double off : { -0.04, 0.0, 0.04 })
        {
            const auto [camera, pose] = towardsTheCorner(-0.3, 0.6);
            Frame frame = render(camera, pose, { kCabinet, kBed, kBackWall, kSideWall }, {}, stamp);
            frame.input.map_from_camera = towardsTheCorner(-0.3 + off, 0.6 - off, yaw_off).second;
            fuse(map, frame);
            stamp += 1.0;
        }
    }
    EXPECT_GT(std::as_const(map).find(id)->existence.probability(stamp), 0.9);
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

/// A view as rough as a depth camera's: each pixel up to 1 cm off, another than its neighbours.
Frame rough(Frame frame)
{
    for (std::size_t i = 0; i < frame.depth.size(); ++i)
    {
        frame.depth[i] += 0.005F * (static_cast<float>((i * 7919U) % 5U) - 2.0F);
    }
    return frame;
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

TEST(RayClearing, ASmallObjectTakenAwayIsNoticedHoweverTheVoxelsLie)
{
    // What shows where it stood is the table's top, which is as near as the edge of anything there.
    const Camera    camera = armCamera();
    const auto      close  = camera.pose(2.5, -0.2, std::numbers::pi / 2.0);
    ObjectMapParams params;
    params.voxel                = 0.025;
    params.still_pose_error_rad = 0.002;
    int noticed                 = 0;
    for (const double raised : { 0.0, 0.005, 0.01, 0.015, 0.02 })  // The table, m.
    {
        const Eigen::Vector3d up(0.0, 0.0, raised);
        const Box             table{ "table", kTable.low, kTable.high + up };
        const Box             cube{ "cube", kCube.low + up, kCube.high + up };
        ObjectMap             map(params);
        for (const double stamp : { 1.0, 2.0, 3.0 })
        {
            fuse(map, render(camera, close, { table, cube, kWall }, { cube }, stamp));
        }
        const int id = byLabel(map, "cube")->id;
        for (int stamp = 4; stamp < 12; ++stamp)
        {
            fuse(map, rough(render(camera, close, { table, kWall }, {}, stamp)));
        }
        const MappedObject* left = std::as_const(map).find(id);
        noticed += left == nullptr || left->state != ObjectState::kActive ? 1 : 0;
    }
    EXPECT_EQ(noticed, 5);
}

TEST(RayClearing, AFlatObjectIsNotTakenForTheTopItLiesOn)
{
    const Box       card{ "card", { 2.40, 1.30, 0.75 }, { 2.60, 1.40, 0.765 } };
    const Camera    camera = armCamera();
    const auto      close  = camera.pose(2.5, -0.2, std::numbers::pi / 2.0);
    ObjectMapParams params;
    params.voxel  = 0.025;
    ObjectMap map = mapWith(card, params);
    const int id  = byLabel(map, "card")->id;
    for (const double stamp : { 4.0, 5.0, 6.0, 7.0 })
    {
        fuse(map, rough(render(camera, close, { kTable, card, kWall }, {}, stamp)));
    }
    EXPECT_GT(std::as_const(map).find(id)->existence.probability(7.0), 0.9);
}

TEST(RayClearing, TheRimOfAnObjectInThePicturesCornerTellsNothing)
{
    // A camera close above its neighbour has the end of a clamp in view, past which it sees, as the
    // map has it a little too long there.
    const Box       clamp{ "clamp", { 2.30, 1.30, 0.75 }, { 2.50, 1.44, 0.79 } };
    const Camera    camera = armCamera();
    ObjectMapParams params;
    params.voxel = 0.025;
    ObjectMap map =
        mapWith({ "clamp", clamp.low, clamp.high + Eigen::Vector3d(0.06, 0, 0) }, params);
    const int id      = byLabel(map, "clamp")->id;
    Camera    hand    = camera;
    hand.height       = 1.05;
    hand.pitch        = 1.4;
    const auto beside = hand.pose(2.72, 1.32, std::numbers::pi / 2.0);
    for (const double stamp : { 4.0, 5.0, 6.0, 7.0 })
    {
        fuse(map, render(hand, beside, { kTable, clamp, kWall }, {}, stamp));
    }
    EXPECT_GT(std::as_const(map).find(id)->existence.probability(7.0), 0.9);
}

TEST(RayClearing, ALongLowObjectTakenAwayIsNoticed)
{
    // The table top shows 5 cm behind where it lay, however long it was.
    const Box       wrench{ "wrench", { 2.35, 1.32, 0.75 }, { 2.75, 1.37, 0.80 } };
    const Camera    camera = armCamera();
    const auto      near   = camera.pose(2.5, 0.2, std::numbers::pi / 2.0);
    ObjectMapParams params;
    params.voxel  = 0.025;
    ObjectMap map = mapWith(wrench, params);
    const int id  = byLabel(map, "wrench")->id;
    for (const double stamp : { 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 })
    {
        fuse(map, render(camera, near, { kTable, kWall }, {}, stamp));
    }
    EXPECT_EQ(std::as_const(map).find(id)->state, ObjectState::kRemoved);
}

TEST(RayClearing, ACubeInARowThatTheDetectorMissesStays)
{
    // Close above the row, the neighbours stand where the view measures the table's height.
    const std::vector<Box> row{ { "cube", { 2.42, 1.30, 0.75 }, { 2.47, 1.35, 0.80 } },
                                { "cube", { 2.50, 1.30, 0.75 }, { 2.55, 1.35, 0.80 } },
                                { "cube", { 2.58, 1.30, 0.75 }, { 2.63, 1.35, 0.80 } } };
    const Camera           camera = armCamera();
    ObjectMapParams        params;
    params.voxel                = 0.025;
    params.still_pose_error_rad = 0.002;
    ObjectMap        map(params);
    std::vector<Box> scene{ kTable, kWall };
    scene.insert(scene.end(), row.begin(), row.end());
    const auto mapping = camera.pose(2.5, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 1.0, 2.0, 2.5 })
    {
        fuse(map, render(camera, mapping, scene, row, stamp));
    }
    ASSERT_EQ(countActive(map), 3);
    const auto close = camera.pose(2.525, 0.5, std::numbers::pi / 2.0);
    for (int stamp = 4; stamp < 16; ++stamp)
    {
        fuse(map, render(camera, close, scene, { row[0], row[2] }, stamp));
    }
    EXPECT_EQ(countActive(map), 3);
}

TEST(RayClearing, ALowBoardSeenEndOnFromAfarStays)
{
    // Along its length, a view far and low sees its own top behind each of its top voxels.
    const Box       board{ "cutting board", { 2.30, 1.25, 0.75 }, { 2.70, 1.50, 0.78 } };
    const Camera    arm = armCamera();
    ObjectMapParams params;
    params.voxel = 0.025;
    ObjectMap  map(params);
    const auto close = arm.pose(2.5, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 1.0, 2.0, 2.5 })
    {
        fuse(map, render(arm, close, { kTable, board, kWall }, { board }, stamp));
    }
    const int id = byLabel(map, "cutting board")->id;
    Camera    head;
    head.pitch                   = 0.5;
    const auto             along = head.pose(0.5, 1.345, 0.0);
    const std::vector<Box> scene{ kTable, board, kWall };
    for (int stamp = 4; stamp < 16; ++stamp)
    {
        fuse(map, render(head, along, scene, {}, stamp));
    }
    EXPECT_EQ(std::as_const(map).find(id)->state, ObjectState::kActive);
}

TEST(RayClearing, AHandBesideACubeTheDetectorMissesTakesNothingFromIt)
{
    // A gripper nobody maps hovers just above the table beside the cube, about as high as it.
    const Box       hand{ "hand", { 2.56, 1.28, 0.76 }, { 2.66, 1.37, 0.84 } };
    const Camera    arm = armCamera();
    const Camera    head;
    ObjectMapParams params;
    params.voxel                = 0.025;
    params.still_pose_error_rad = 0.002;
    const std::vector<std::pair<Camera, Eigen::Isometry3d>> views{
        { arm, arm.pose(2.5, -0.2, std::numbers::pi / 2.0) },
        { arm, arm.pose(2.525, 0.5, std::numbers::pi / 2.0) },
        { head, head.pose(2.525, 0.55, std::numbers::pi / 2.0) },
        { head, head.pose(1.9, 0.7, std::numbers::pi / 4.0) }
    };
    for (const auto& [camera, pose] : views)
    {
        ObjectMap map = mapWith(kCube, params);
        const int id  = byLabel(map, "cube")->id;
        for (int stamp = 4; stamp < 16; ++stamp)
        {
            fuse(map, render(camera, pose, { kTable, kCube, hand, kWall }, {}, stamp));
        }
        EXPECT_EQ(std::as_const(map).find(id)->state, ObjectState::kActive)
            << pose.translation().transpose();
    }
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
    ObjectMap& map, const Eigen::Vector3d& origin, const std::vector<Box>& scene, double stamp,
    bool steady = true)
{
    const std::vector<Eigen::Vector3f> points = scanOf(origin, scene);
    ObservationBatch                   batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
    batch.add(SourceView{ ScanView{ .source = 0,
                                    .stamp  = stamp,
                                    .points = points,
                                    .origin = origin.cast<float>(),
                                    .steady = steady } });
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
    // Swept while the robot turned, a scan shows nothing.
    fuseScan(map, lidar, { kBackWall }, 2.5, false);
    EXPECT_LT(std::as_const(map).find(id)->existence.lastAbsent(), 2.5);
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

TEST(RayClearing, ALidarLeavesAThingThatStandsALittleBehindItsMappedPlace)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere, kBackWall }, { kHere }, stamp));
    }
    Box behind = kHere;
    behind.low.y() += 0.2;
    behind.high.y() += 0.2;
    fuseScan(map, { 1.6, -1.5, 1.23 }, { behind, kBackWall }, 3.0);
    EXPECT_FALSE(byLabel(map, "table")->existence.missedSinceDetected());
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

/// What a LiDAR with few rays returns from @p scene, 1.9 degrees apart sideways and 1 degree in
/// height, its pattern turned by @p phase of a step, from a robot whose pose is @p turn_rad off.
std::vector<Eigen::Vector3f> sparseScanOf(
    const Eigen::Vector3d& origin, const std::vector<Box>& scene, double phase, double turn_rad)
{
    std::vector<Eigen::Vector3f> points;
    for (int column = 0; column < 192; ++column)
    {
        for (int row = 0; row < 60; ++row)
        {
            const double          a = (column + phase) * 2.0 * std::numbers::pi / 192.0;
            const double          e = (-52.0 + row + phase) * std::numbers::pi / 180.0;
            const Eigen::Vector3d direction(
                std::cos(e) * std::cos(a),
                std::cos(e) * std::sin(a),
                std::sin(e));
            const double t = castRay(origin, direction, scene);
            if (std::isfinite(t) && t < 10.0)
            {
                const Eigen::Vector3d seen =
                    Eigen::AngleAxisd(turn_rad, Eigen::Vector3d::UnitZ()) * (t * direction);
                points.emplace_back((origin + seen).cast<float>());
            }
        }
    }
    return points;
}

TEST(RayClearing, ALidarWithAFewRaysOnASmallObjectDoesNotMissIt)
{
    const Box              table{ "table", { -0.6, 1.2, 0.0 }, { 0.6, 3.2, 0.75 } };
    const Box              bin{ "bin", { 1.8, 2.3, 0.0 }, { 2.07, 2.5, 0.3 } };
    const Box              crate{ "crate", { -2.0, 2.3, 0.0 }, { -1.55, 2.75, 0.4 } };
    const std::vector<Box> small{ { "mug", { 0.24, 2.5, 0.75 }, { 0.36, 2.59, 0.88 } },
                                  { "bowl", { -0.2, 1.67, 0.75 }, { -0.03, 1.84, 0.82 } },
                                  { "cup", { 0.17, 1.27, 0.75 }, { 0.23, 1.33, 0.83 } } };
    std::vector<Box>       scene{ table, bin, crate, kBackWall };
    scene.back().low.y()  = 4.0;
    scene.back().high.y() = 4.2;
    scene.insert(scene.end(), small.begin(), small.end());
    const Camera          camera = longView();
    const auto            pose   = camera.pose(0.0, 0.0, std::numbers::pi / 2.0);
    const Eigen::Vector3d lidar(0.0, 0.0, 1.2);
    const auto            scan = [&](ObjectMap& map, const std::vector<Box>& there, int step) {
        // A standing robot's pose still sways, a degree to either side.
        const double     turn   = (step % 3 - 1) * std::numbers::pi / 180.0;
        const auto       points = sparseScanOf(lidar, there, 0.1 * (step % 10), turn);
        ObservationBatch batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
        batch.add(SourceView{ ScanView{ .source = 0,
                                                   .stamp  = 3.0 + step,
                                                   .points = points,
                                                   .origin = lidar.cast<float>() } });
        return map.integrate(batch, 3.0 + step);
    };
    ObjectMap map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, scene, scene, stamp));
    }
    for (int step = 0; step < 30; ++step)
    {
        EXPECT_TRUE(scan(map, scene, step).missed.empty()) << step;
    }
    for (const char* label : { "mug", "bowl", "cup", "bin", "crate", "table" })
    {
        const MappedObject* object = byLabel(map, label);
        ASSERT_NE(object, nullptr) << label;
        EXPECT_FALSE(object->existence.missedSinceDetected()) << label;
    }
    // A crate of 45 cm taken away is noticed from 3 m. A bin of 27 cm, which might only stand a
    // little beside its place, is left to the cameras.
    std::vector<Box> without = scene;
    std::erase_if(without, [](const Box& box) {
        return box.label == "bin" || box.label == "crate";
    });
    const int        taken = byLabel(map, "crate")->id;
    std::vector<int> missed;
    for (int step = 30; step < 33; ++step)
    {
        missed = scan(map, without, step).missed;
    }
    EXPECT_EQ(missed, std::vector<int>{ taken });
}

TEST(RayClearing, ALidarLeavesALowBoardThatStays)
{
    const Box       board{ "cutting board", { 2.30, 1.25, 0.75 }, { 2.70, 1.50, 0.78 } };
    ObjectMapParams params;
    params.voxel = 0.025;
    for (const Eigen::Vector3d& origin : { Eigen::Vector3d(2.9, 0.0, 1.2),
                                           Eigen::Vector3d(3.2, -0.6, 1.0),
                                           Eigen::Vector3d(2.9, 0.6, 1.23) })
    {
        ObjectMap map = mapWith(board, params);
        const int id  = byLabel(map, "cutting board")->id;
        for (int stamp = 4; stamp < 16; ++stamp)
        {
            fuseScan(map, origin, { kTable, board, kWall }, stamp);
        }
        EXPECT_EQ(std::as_const(map).find(id)->state, ObjectState::kActive) << origin.transpose();
    }
}

/// How many tables are on @p map, none longer than @p longest, m.
int tablesUpTo(const ObjectMap& map, double longest)
{
    return static_cast<int>(std::ranges::count_if(map.objects(), [&](const MappedObject& object) {
        return object.label() == "table" && object.state == ObjectState::kActive &&
               object.box_size.maxCoeff() <= longest;
    }));
}

TEST(RayClearing, TwoDesksWhoseEndsShowThroughADoorStayTwo)
{
    const Camera           camera = longView();
    const Box              one{ "table", { -1.5, 3.0, 0.0 }, { -0.3, 3.8, 0.75 } };
    const Box              other{ "table", { 0.6, 3.0, 0.0 }, { 1.8, 3.8, 0.75 } };
    const Box              back{ "wall", { -4.0, 5.0, 0.0 }, { 4.0, 5.2, 2.5 } };
    const std::vector<Box> room{ one, other, back };
    std::vector<Box>       past_a_door = room;
    past_a_door.push_back({ "wall", { -4.0, 2.0, 0.0 }, { -0.45, 2.1, 2.5 } });
    past_a_door.push_back({ "wall", { 0.75, 2.0, 0.0 }, { 4.0, 2.1, 2.5 } });
    ObjectMap map;
    for (const double stamp : { 1.0, 2.0, 7.0, 8.0 })
    {
        const auto outside = camera.pose(0.15, -1.0, std::numbers::pi / 2.0);
        fuse(map, render(camera, outside, past_a_door, { one, other }, stamp));
    }
    ASSERT_EQ(tablesUpTo(map, 0.6), 2);
    // From inside, each of them is seen at its full length.
    for (const double stamp : { 11.0, 12.0, 18.0, 24.0 })
    {
        fuse(map, render(camera, camera.pose(-1.2, 0.8, 1.6), room, { one, other }, stamp));
        fuse(map, render(camera, camera.pose(1.5, 0.8, 1.6), room, { one, other }, stamp + 1.0));
    }
    EXPECT_EQ(tablesUpTo(map, 1.3), 2);
    EXPECT_EQ(countActive(map), 2);

    // Loaded again, they are still two.
    ObjectMap loaded;
    loaded.restore(map.objects(), 1);
    loaded.restoreOpenBetween(map.openBetween());
    for (const double stamp : { 31.0, 37.0, 43.0 })
    {
        fuse(loaded, render(camera, camera.pose(-1.2, -3.0, 0.0), { back }, {}, stamp));
    }
    EXPECT_EQ(tablesUpTo(loaded, 1.3), 2);
}

TEST(RayClearing, TheEndsOfATableEitherSideOfWhatHidesItsMiddleAreOne)
{
    const Camera camera = longView();
    // The detector gives each end a mask of its own.
    const Box left{ "table", { -1.5, 3.0, 0.0 }, { 0.15, 3.8, 0.75 } };
    const Box right{ "table", { 0.15, 3.0, 0.0 }, { 1.8, 3.8, 0.75 } };
    const Box cupboard{ "cupboard", { -0.1, 2.0, 0.0 }, { 0.4, 2.3, 1.6 } };
    const Box back{ "wall", { -4.0, 5.0, 0.0 }, { 4.0, 5.2, 2.5 } };
    ObjectMap map;
    for (const double stamp : { 1.0, 2.0, 7.0, 13.0 })
    {
        const auto pose = camera.pose(0.15, -1.0, std::numbers::pi / 2.0);
        fuse(map, render(camera, pose, { left, right, cupboard, back }, { left, right }, stamp));
    }
    EXPECT_EQ(countActive(map), 1);
    EXPECT_EQ(tablesUpTo(map, 3.0), 0);
}

TEST(RayClearing, TheEndsOfATableWhoseTopShowsBetweenThemAreOne)
{
    // The detector sees two tables in it, whose ends are 0.8 m apart.
    const Box left{ "table", { -1.5, 3.0, 0.0 }, { -0.25, 3.8, 0.75 } };
    const Box right{ "table", { 0.55, 3.0, 0.0 }, { 1.8, 3.8, 0.75 } };
    const Box top{ "top", { -0.25, 3.0, 0.72 }, { 0.55, 3.8, 0.75 } };
    const Box back{ "wall", { -4.0, 5.0, 0.0 }, { 4.0, 5.2, 2.5 } };
    Camera    low;
    low.height = 0.5;
    low.pitch  = 0.0;
    for (const Camera& camera : { longView(), low })
    {
        SCOPED_TRACE(camera.height);
        ObjectMap map;
        for (const double stamp : { 1.0, 2.0, 7.0, 13.0 })
        {
            const auto pose = camera.pose(0.15, 0.2, std::numbers::pi / 2.0);
            fuse(map, render(camera, pose, { left, right, top, back }, { left, right }, stamp));
        }
        EXPECT_EQ(countActive(map), 1);
        EXPECT_TRUE(map.openBetween().empty());
    }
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
