#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "canopy/observations/voxel_keys.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

/// One object as one view's masks left it in an empty map.
struct Lifted
{
    int           view;
    std::string   label;
    std::size_t   voxels;
    std::uint64_t fingerprint;  ///< Of the voxel keys: any other set gives another.
    bool          top_seen;
    double        z_min;  ///< m.
    double        z_max;  ///< m.
};

// clang-format off
/// The expected lifting of the same views: voxel count, key fingerprint and height range.
const std::vector<Lifted> kExpectedLift{
    { 0, "table", 1304, 8180213918003993749ULL, true, 0.000000, 0.760000 },
    { 0, "mug", 13, 14247602600322941956ULL, false, 0.720000, 0.840000 },
    { 1, "table", 930, 6571770220289628171ULL, true, 0.000000, 0.760000 },
    { 1, "mug", 10, 3510941451261227779ULL, false, 0.720000, 0.800000 },
    { 2, "table", 1077, 7610865960498211396ULL, false, 0.000000, 0.720000 },
};
// clang-format on

std::uint64_t fingerprint(const std::vector<std::uint64_t>& voxels)
{
    std::uint64_t sum = 0;
    for (const std::uint64_t key : voxels)
    {
        sum += key * std::uint64_t{ 0x9E3779B97F4A7C15 };
    }
    return sum;
}

TEST(CameraLift, LiftsTheSceneAsRecorded)
{
    const Camera           camera;
    const std::vector<Box> scene{ kTable, kMug, kWall };
    // Where the camera stands and turns: x, y in m, yaw in rad.
    const std::array<std::array<double, 3>, 3> views{
        { { 2.6, 0.2, std::numbers::pi / 2.0 }, { 1.2, 1.4, 0.0 }, { 0.5, 0.0, 0.0 } }
    };
    std::vector<Lifted> lifted;
    for (int v = 0; v < static_cast<int>(views.size()); ++v)
    {
        const auto& [x, y, yaw] = views[static_cast<std::size_t>(v)];
        const Frame frame       = render(camera, camera.pose(x, y, yaw), scene, scene, 1.0);
        ObjectMap   map;
        fuse(map, frame);
        for (const MappedObject& object : map.objects())
        {
            lifted.push_back({ v,
                               object.label(),
                               object.voxels.size(),
                               fingerprint(object.voxels),
                               object.top_seen,
                               object.z_min,
                               object.z_max });
        }
    }
    ASSERT_EQ(lifted.size(), kExpectedLift.size());
    for (std::size_t i = 0; i < lifted.size(); ++i)
    {
        const Lifted& expected = kExpectedLift[i];
        SCOPED_TRACE("view " + std::to_string(expected.view) + " " + expected.label);
        EXPECT_EQ(lifted[i].view, expected.view);
        EXPECT_EQ(lifted[i].label, expected.label);
        EXPECT_EQ(lifted[i].voxels, expected.voxels);
        EXPECT_EQ(lifted[i].fingerprint, expected.fingerprint);
        EXPECT_EQ(lifted[i].top_seen, expected.top_seen);
        EXPECT_NEAR(lifted[i].z_min, expected.z_min, 1e-6);
        EXPECT_NEAR(lifted[i].z_max, expected.z_max, 1e-6);
    }
}

TEST(VoxelKeys, BesideLeadsToTheVoxelsAroundOne)
{
    const VoxelGrid     grid(0.04);
    const std::uint64_t key = grid.key({ -0.5, 0.01, 0.7 });
    for (const auto& [dx, dy] : { std::pair{ 0, 0 }, { 1, 0 }, { -1, 1 }, { 1, -1 }, { -1, -1 } })
    {
        const Eigen::Vector3d there = grid.centre(key) + Eigen::Vector3d(0.04 * dx, 0.04 * dy, 0.0);
        EXPECT_EQ(key + VoxelGrid::beside(dx, dy), grid.key(there)) << dx << ", " << dy;
        EXPECT_EQ(
            key + VoxelGrid::beside(dx, dy) + 1,
            grid.key(there + Eigen::Vector3d(0.0, 0.0, 0.04)));
    }
}

TEST(VoxelKeys, ABoundSearchedFromTheLastOneIsTheLowerBound)
{
    std::mt19937               random(3);
    std::vector<std::uint64_t> keys;
    keys.reserve(500);
    for (int n = 0; n < 500; ++n)
    {
        // Close together here and far apart there.
        keys.push_back((keys.empty() ? 0 : keys.back()) + (random() % (n < 250 ? 3 : 1000)));
    }
    for (const std::uint64_t step : { 1U, 40U, 9000U })
    {
        std::size_t from = 0;
        for (std::uint64_t target = 0; target < keys.back() + (3 * step); target += step)
        {
            from             = boundFrom(keys, from, target);
            const auto bound = std::ranges::lower_bound(keys, target);
            ASSERT_EQ(from, static_cast<std::size_t>(bound - keys.begin())) << target;
        }
    }
    EXPECT_EQ(boundFrom({}, 0, 7), 0U);
}

TEST(CoveredShare, CountsThePixelsOfOneMaskUnderAnother)
{
    // Four of six pixels in a row, the last one past the end of the other mask.
    const std::vector<std::uint8_t> row{ 255, 255, 0, 255, 255, 0 };
    const std::vector<std::uint8_t> wide(12, 255);
    const MaskInput part{ .x = 10, .y = 5, .width = 6, .height = 1, .mask = row.data() };
    MaskInput       whole{ .x = 8, .y = 4, .width = 6, .height = 2, .mask = wide.data() };
    EXPECT_DOUBLE_EQ(coveredShare(part, whole), 0.75);
    EXPECT_DOUBLE_EQ(coveredShare(part, part), 1.0);
    whole.y = 6;
    EXPECT_DOUBLE_EQ(coveredShare(part, whole), 0.0);
    EXPECT_DOUBLE_EQ(coveredShare(MaskInput{}, whole), 0.0);
}

TEST(CameraLift, DropsAMaskWithTooLittleInRange)
{
    // A camera at the mug's height looks at it from 5.5 m, past the 4.5 m depth range.
    Camera level;
    level.pitch            = 0.05;
    level.height           = 0.9;
    const Frame      frame = render(level, level.pose(-3.0, 1.34, 0.0), { kMug }, { kMug }, 1.0);
    ObservationBatch batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 20);
    ObjectMap        map;
    ASSERT_EQ(frame.inputs.size(), 1U);
    for (const MaskInput& mask : frame.inputs)
    {
        EXPECT_FALSE(liftMask(mask, frame.input, map.liftParams(), batch).has_value());
    }
}

}  // namespace
}  // namespace canopy
