#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <opencv2/imgproc.hpp>
#include <optional>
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

/// A frame that shows a person 2 m ahead and a wall 4 m ahead, and one mask over the person's
/// @p person and the wall's @p wall columns beside them, 200 rows high.
struct PersonBeforeAWall
{
    static constexpr int kRows = 200;

    PersonBeforeAWall(int person, int wall)
      : camera(Camera{})
    {
        camera.pitch = 0.0;
        const Box body{ "person", { 2.0, -0.25, 0.0 }, { 2.3, 0.25, 1.8 } };
        frame = render(
            camera,
            camera.pose(0.0, 0.0, 0.0),
            { body, { "wall", { 4.0, -4.0, 0.0 }, { 4.2, 4.0, 2.5 } } },
            {},
            1.0);
        // The image column where the person's left side, at y = 0.25 m, ends and the wall begins.
        const int edge =
            static_cast<int>(std::ceil(camera.intrinsics.cx - (0.25 * camera.intrinsics.fx / 2.0)));
        pixels.assign(static_cast<std::size_t>(person + wall) * kRows, 255);
        mask.label  = "person";
        mask.score  = 0.9F;
        mask.x      = edge - wall;
        mask.y      = 140;
        mask.width  = person + wall;
        mask.height = kRows;
        mask.mask   = pixels.data();
    }

    Camera                    camera;
    Frame                     frame;
    std::vector<std::uint8_t> pixels;
    MaskInput                 mask;
};

double depthOf(const Observation& seen)
{
    double sum = 0.0;
    for (const Eigen::Vector3f& point : seen.points)
    {
        sum += point.x();
    }
    return sum / static_cast<double>(seen.points.size());
}

TEST(CameraLift, TakesWhatFillsMostOfTheMaskNotWhatHasMostVoxels)
{
    // The wall, twice as far off, has four times the voxels for each pixel.
    const PersonBeforeAWall view(44, 32);
    ObservationBatch        batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
    const auto              seen = liftMask(view.mask, view.frame.input, {}, batch);
    ASSERT_TRUE(seen.has_value());
    EXPECT_NEAR(depthOf(*seen), 2.0, 0.05);
}

TEST(CameraLift, TellsAlsoOfWhatFillsLessOfTheMask)
{
    const PersonBeforeAWall view(24, 44);
    ObservationBatch        batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
    const auto              parts = liftParts(view.mask, view.frame.input, {}, batch, 0.15);
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_NEAR(depthOf(parts[0]), 4.0, 0.05);
    EXPECT_NEAR(depthOf(parts[1]), 2.0, 0.05);
    EXPECT_EQ(liftParts(view.mask, view.frame.input, {}, batch, 0.5).size(), 1U);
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

/// A wall 4 m ahead and maybe somebody before it, as a camera 1.2 m up sees them.
struct Hallway
{
    static constexpr double kWall = 4.0;

    Camera                camera;
    Eigen::Isometry3d     pose;
    std::vector<Box>      boxes{ { "wall", { kWall, -20.0, 0.0 }, { kWall + 0.2, 20.0, 3.0 } } };
    std::optional<double> somebody;     ///< How far before the wall their back is, m.
    double                noise = 0.0;  ///< Of a depth of 1 m, m; it grows with the square.
    /// How far the depth of what is near reaches beyond its edges, px, as a stereo camera's does.
    int                       near_bleeds_px = 0;
    std::vector<float>        depth;
    std::vector<std::uint8_t> bits;

    /// The camera @p away from the spot (kWall, 0) of the wall, @p aside of straight on, rad.
    Hallway(double away, double aside)
    {
        camera.intrinsics = { 300.0, 300.0, 212.0, 120.0, 424, 240 };
        camera.pitch      = 0.0;
        camera.height     = 1.2;
        pose = camera.pose(kWall - (away * std::cos(aside)), away * std::sin(aside), -aside);
    }

    /// Puts a post a metre before the camera that hides about half of somebody, or of their shadow:
    /// the left one for @p side 1, the right one for -1.
    void hide(double side)
    {
        const double          x     = somebody ? kWall - *somebody - 0.12 : kWall;
        const Eigen::Vector3d eye   = pose.translation();
        const Eigen::Vector3d ahead = Eigen::Vector3d(x - eye.x(), -eye.y(), 0.0).normalized();
        const Eigen::Vector3d left(-ahead.y(), ahead.x(), 0.0);
        const Eigen::Vector3d at = eye + ahead + (0.2 * side * left);
        const Eigen::Vector3d half(0.14, 0.14, 0.0);
        const Eigen::Vector3d top(0.0, 0.0, 2.2 - at.z());
        boxes.push_back({ "post", { at.x() - 0.14, at.y() - 0.14, 0.0 }, at + half + top });
    }

    /// Somebody's shape, round and 1.7 m high: how far along a ray it is hit; infinite when not.
    [[nodiscard]] double shapeAlong(const Eigen::Vector3d& from, const Eigen::Vector3d& way) const
    {
        constexpr double kDeep = 0.12;
        constexpr double kWide = 0.24;
        if (!somebody)
        {
            return std::numeric_limits<double>::infinity();
        }
        const Eigen::Array2d half(kDeep, kWide);
        const Eigen::Array2d at =
            (from.head<2>() - Eigen::Vector2d(kWall - *somebody - kDeep, 0.0)).array() / half;
        const Eigen::Array2d go   = way.head<2>().array() / half;
        const double         a    = go.square().sum();
        const double         b    = (at * go).sum();
        const double         root = (b * b) - (a * (at.square().sum() - 1.0));
        const double         t    = root < 0.0 ? -1.0 : (-b - std::sqrt(root)) / a;
        const double         z    = from.z() + (t * way.z());
        return t > 0.0 && z > 0.0 && z < 1.7 ? t : std::numeric_limits<double>::infinity();
    }

    /// The mask of the pixels for which @p shows(point, whether it is somebody) holds.
    template <typename Shows>
    [[nodiscard]] MaskInput maskOf(const Shows& shows)
    {
        const Intrinsics&                k = camera.intrinsics;
        std::mt19937                     random(7);
        std::normal_distribution<double> off(0.0, 1.0);
        depth.assign(static_cast<std::size_t>(k.width) * k.height, 0.0F);
        bits.assign(depth.size(), 0);
        for (int v = 0; v < k.height; ++v)
        {
            for (int u = 0; u < k.width; ++u)
            {
                const Eigen::Vector3d ray((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0);
                const Eigen::Vector3d way   = pose.linear() * ray;
                const double          far   = castRay(pose.translation(), way, boxes);
                const double          near  = shapeAlong(pose.translation(), way);
                const double          z     = std::min(far, near);
                const std::size_t     at    = (static_cast<std::size_t>(v) * k.width) + u;
                const Eigen::Vector3d point = pose.translation() + (z * way);
                depth[at]                   = static_cast<float>(z + (noise * z * z * off(random)));
                bits[at]                    = shows(point, near < far) ? 255 : 0;
            }
        }
        if (near_bleeds_px > 0)
        {
            const int across = (2 * near_bleeds_px) + 1;
            cv::Mat   image(k.height, k.width, CV_32FC1, depth.data());
            cv::erode(image, image, cv::Mat::ones(across, across, CV_8U));
        }
        // Cut out as detectors do, with nothing around it.
        cv::Mat        whole(k.height, k.width, CV_8UC1, bits.data());
        const cv::Rect roi = cv::boundingRect(whole);
        bits               = std::vector<std::uint8_t>(whole(roi).clone().reshape(1, 1));
        return { .label     = "person",
                 .score     = 0.9F,
                 .x         = roi.x,
                 .y         = roi.y,
                 .width     = roi.width,
                 .height    = roi.height,
                 .mask      = bits.data(),
                 .embedding = {} };
    }

    [[nodiscard]] DepthImage image() const
    {
        const Intrinsics& k = camera.intrinsics;
        return { depth.data(), k.width, k.height, static_cast<std::size_t>(k.width) };
    }
};

/// Somebody's outline on the wall.
bool shadow(const Eigen::Vector3d& point, bool /*is_somebody*/)
{
    return point.x() > Hallway::kWall - 0.01 && std::abs(point.y()) < 0.24 && point.z() > 0.02 &&
           point.z() < 1.7;
}

TEST(Picture, IsAShadowOnAWallHoweverItIsSeen)
{
    for (const double away : { 1.5, 3.0, 5.0 })
    {
        for (const double aside : { 0.0, 0.6, -1.1 })
        {
            for (const double noise : { 0.0, 0.0035 })
            {
                SCOPED_TRACE(testing::Message() << away << " m, " << aside << ", " << noise);
                Hallway hallway(away, aside);
                hallway.noise        = noise;
                const MaskInput mask = hallway.maskOf(shadow);
                EXPECT_TRUE(isPicture(mask, hallway.image()));
            }
        }
    }
}

TEST(Picture, IsAShadowButNobodyWhereAPostCutsThemOff)
{
    // On a slanted wall the side that is left runs away from the camera, or towards it.
    const auto body = [](const Eigen::Vector3d&, bool is_somebody) { return is_somebody; };
    for (const double aside : { 0.0, 1.1, -1.1 })
    {
        for (const double side : { -1.0, 1.0 })
        {
            SCOPED_TRACE(testing::Message() << aside << ", hidden on side " << side);
            Hallway on_the_wall(3.0, aside);
            on_the_wall.near_bleeds_px = 4;
            on_the_wall.hide(side);
            const MaskInput dark = on_the_wall.maskOf(shadow);
            EXPECT_TRUE(isPicture(dark, on_the_wall.image()));
            Hallway before_it(3.0, aside);
            before_it.near_bleeds_px = 4;
            before_it.somebody       = 0.5;
            before_it.hide(side);
            const MaskInput person = before_it.maskOf(body);
            EXPECT_FALSE(isPicture(person, before_it.image()));
        }
    }
}

TEST(Picture, IsNobodyWhoStandsThereEvenLeaningOnTheWall)
{
    const auto body = [](const Eigen::Vector3d&, bool is_somebody) { return is_somebody; };
    for (const double away : { 1.5, 3.0, 5.0 })
    {
        for (const double before_wall : { 0.0, 0.5, 1.0 })
        {
            for (const int bleeds : { 0, 4 })
            {
                SCOPED_TRACE(testing::Message() << away << " m, " << before_wall << ", " << bleeds);
                Hallway hallway(away, 0.4);
                hallway.noise          = bleeds > 0 ? 0.0035 : 0.0;
                hallway.near_bleeds_px = bleeds;
                hallway.somebody       = before_wall;
                const MaskInput mask   = hallway.maskOf(body);
                EXPECT_FALSE(isPicture(mask, hallway.image()));
            }
        }
    }
}

TEST(Picture, IsNothingTheDepthDoesNotTell)
{
    Hallway         hallway(3.0, 0.0);
    const MaskInput mask = hallway.maskOf(shadow);
    std::ranges::fill(hallway.depth, std::numeric_limits<float>::quiet_NaN());
    EXPECT_FALSE(isPicture(mask, hallway.image()));
    EXPECT_FALSE(isPicture({}, hallway.image()));
}

}  // namespace
}  // namespace canopy
