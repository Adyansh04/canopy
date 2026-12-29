/**
 * @file test_object_map.cpp
 * @brief The object map's core: second looks, supports, operator labels, voxel keys and boxes.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <tuple>

#include "canopy/objects/object_map.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

/// An object made of voxels at the given floor points, 0.2-0.6 m up, fitted with the walls at
/// @p frame_yaw.
MappedObject fitted(const std::vector<Eigen::Vector2d>& points, double frame_yaw)
{
    ObjectMap    map;
    MappedObject object;
    object.id           = 1;
    object.votes["box"] = 1.0F;
    object.observations = 3;
    for (const Eigen::Vector2d& point : points)
    {
        for (int layer = 1; layer <= 3; ++layer)
        {
            object.voxels.push_back(map.keyOf({ point.x(), point.y(), 0.2 * layer }));
        }
    }
    std::sort(object.voxels.begin(), object.voxels.end());
    object.voxels.erase(
        std::unique(object.voxels.begin(), object.voxels.end()),
        object.voxels.end());
    map.restore({ object });
    map.setFrame(frame_yaw);
    return map.objects().front();
}

/// Points every 2 cm over a rectangle turned by @p yaw about @p centre, kept where @p keep says.
std::vector<Eigen::Vector2d> rectangle(
    Eigen::Vector2d centre, double length, double width, double yaw,
    const std::function<bool(double, double)>& keep = [](double, double) { return true; })
{
    std::vector<Eigen::Vector2d> points;
    for (int i = 0; i * 0.02 <= length; ++i)
    {
        for (int j = 0; j * 0.02 <= width; ++j)
        {
            const double u = (i * 0.02) - (0.5 * length);
            const double v = (j * 0.02) - (0.5 * width);
            if (keep(u, v))
            {
                points.emplace_back(
                    centre.x() + (u * std::cos(yaw)) - (v * std::sin(yaw)),
                    centre.y() + (u * std::sin(yaw)) + (v * std::cos(yaw)));
            }
        }
    }
    return points;
}

double axisError(double a, double b)
{
    return std::abs(std::remainder(a - b, std::numbers::pi / 2.0));
}

TEST(ObjectMap, OffersASecondLookAtAGlimpseButNotAtAPieceOfWhatItKnows)
{
    // A bed seen twice, a vase in front of it once, and one of the bed's legs once on its own.
    const Camera camera;
    const Box    bed{ "bed", { 1.0, 1.2, 0.35 }, { 3.0, 2.2, 0.72 } };
    const Box    leg{ "bed", { 2.6, 1.3, 0.0 }, { 2.9, 1.6, 0.15 } };
    const Box    vase{ "vase", { 1.5, 0.9, 0.0 }, { 1.7, 1.1, 0.4 } };
    ObjectMap    map;
    const auto   pose  = camera.pose(2.0, 0.2, std::numbers::pi / 2.0);
    Frame        first = render(camera, pose, { bed, leg, vase }, { bed, vase }, 1.0);
    fuse(map, first);
    Frame second = render(camera, pose, { bed, leg, vase }, { bed, leg }, 2.0);
    fuse(map, second);
    ASSERT_EQ(countActive(map), 3);

    const std::vector<const MappedObject*> glimpses = map.glimpses();
    ASSERT_EQ(glimpses.size(), 1U);
    EXPECT_EQ(glimpses[0]->label(), "vase");
    // 1 um: observations carry their origins as floats.
    EXPECT_NEAR(glimpses[0]->seen_from.x(), 2.0, 1e-6);
    EXPECT_NEAR(glimpses[0]->seen_from.y(), 0.2, 1e-6);
}

TEST(ObjectMap, RemembersWhereTheBaseStoodForASecondLook)
{
    // The camera rides 0.4 m ahead of the base: a second look must stand the base where it stood.
    const Camera      camera;
    const Box         vase{ "vase", { 1.9, 1.4, 0.0 }, { 2.1, 1.6, 0.4 } };
    const auto        pose          = camera.pose(2.0, 0.2, std::numbers::pi / 2.0);
    Eigen::Isometry3d map_from_base = Eigen::Isometry3d::Identity();
    map_from_base.translate(Eigen::Vector3d(2.0, -0.2, 0.0));
    ObjectMap map;
    Frame     frame           = render(camera, pose, { vase }, { vase }, 1.0);
    frame.input.base_from_map = map_from_base.inverse();
    fuse(map, frame);

    const std::vector<const MappedObject*> glimpses = map.glimpses();
    ASSERT_EQ(glimpses.size(), 1U);
    EXPECT_NEAR(glimpses[0]->seen_from.x(), 2.0, 1e-6);  // 1 um, as above.
    EXPECT_NEAR(glimpses[0]->seen_from.y(), -0.2, 1e-6);
}

TEST(ObjectMap, TakesADetectorsCountertopForASupport)
{
    const Camera camera;
    const Box    counter{ "countertop", kTable.low, kTable.high };
    ObjectMap    map;
    for (int step = 0; step < 2; ++step)
    {
        Frame frame = render(
            camera,
            camera.pose(2.6, 0.2, std::numbers::pi / 2.0),
            { counter, kWall },
            { counter },
            1.0 + step);
        fuse(map, frame);
    }
    EXPECT_FALSE(map.surfaces().empty());
}

TEST(ObjectMap, TakesAThingForWhatItsLastWordsSay)
{
    const ObjectMap map;
    for (const char* label : { "desk", "office desk", "kitchen counter", "bathroom vanity" })
    {
        EXPECT_TRUE(map.isSupport(label)) << label;
    }
    for (const char* label : { "desk chair", "table lamp", "worktable", "table ", "" })
    {
        EXPECT_FALSE(map.isSupport(label)) << label;
    }
}

TEST(ObjectMap, OffersALookAtAGlimpseBesideARemovedObject)
{
    // A chair seen twice and then carried off; another set down beside it and seen once.
    const Camera            camera;
    const Box               gone{ "chair", { 2.0, 1.0, 0.0 }, { 2.5, 1.5, 0.9 } };
    const Box               set{ "chair", { 2.6, 1.0, 0.0 }, { 3.1, 1.5, 0.9 } };
    const Eigen::Isometry3d view = camera.pose(2.6, 0.2, std::numbers::pi / 2.0);
    ObjectMap               map;
    for (int step = 0; step < 2; ++step)
    {
        Frame frame = render(camera, view, { gone, kWall }, { gone }, 1.0 + step);
        fuse(map, frame);
    }
    ASSERT_EQ(countActive(map), 1);
    const int removed        = map.objects().front().id;
    map.find(removed)->state = ObjectState::kRemoved;
    Frame frame              = render(camera, view, { set, kWall }, { set }, 10.0);
    fuse(map, frame);
    ASSERT_EQ(map.glimpses().size(), 1U);
    EXPECT_NE(map.glimpses().front()->id, removed);
}

TEST(ObjectBox, LaysAPartlySeenFootprintAlongTheWalls)
{
    // Half a 1.0 x 0.6 m fridge, cut along its diagonal: the tightest box around it is diagonal.
    const MappedObject fridge = fitted(
        rectangle(
            { 2.0, 1.0 },
            1.0,
            0.6,
            0.0,
            [](double u, double v) { return (u / 0.5) + (v / 0.3) <= 0.0; }),
        0.0);
    EXPECT_LT(axisError(fridge.box_yaw, 0.0), 0.01);
    EXPECT_NEAR(fridge.box_size.maxCoeff(), 1.0, 0.1);
    EXPECT_NEAR(fridge.box_size.minCoeff(), 0.6, 0.1);
}

TEST(ObjectBox, LaysARoundBinAlongTheWallsWhateverTheirAngle)
{
    const auto bin = rectangle({ 1.0, 1.0 }, 0.3, 0.3, 0.0, [](double u, double v) {
        return std::hypot(u, v) <= 0.15;
    });
    for (const double walls : { 0.0, 0.5 })
    {
        const MappedObject fitted_bin = fitted(bin, walls);
        EXPECT_LT(axisError(fitted_bin.box_yaw, walls), 0.01) << walls;
        EXPECT_LT(fitted_bin.box_size.maxCoeff(), 0.42) << walls;
    }
}

TEST(ObjectBox, TurnsWithALongObjectSetAtAnAngle)
{
    const double       yaw  = 35.0 * std::numbers::pi / 180.0;
    const MappedObject sofa = fitted(rectangle({ 3.0, 2.0 }, 2.0, 0.8, yaw), 0.0);
    EXPECT_LT(axisError(sofa.box_yaw, yaw), 0.05);
    EXPECT_NEAR(sofa.box_size.maxCoeff(), 2.0, 0.1);
    EXPECT_NEAR(sofa.box_size.minCoeff(), 0.8, 0.1);
}

TEST(ObjectBox, IsNotStretchedByAFewStrayVoxels)
{
    std::vector<Eigen::Vector2d> table  = rectangle({ 2.0, 2.0 }, 1.0, 1.0, 0.0);
    const std::size_t            strays = table.size() / 100;
    for (std::size_t i = 0; i < strays; ++i)
    {
        table.emplace_back(2.9, 2.0 + (0.01 * static_cast<double>(i % 10)));
    }
    const MappedObject box = fitted(table, 0.0);
    EXPECT_LT(box.box_size.maxCoeff(), 1.1);
    EXPECT_NEAR(box.box_centre.x(), 2.0, 0.05);
}

TEST(ObjectMap, KeepsAnOperatorsLabelAndBoxOverWhatTheVoxelsSay)
{
    ObjectMap    map;
    MappedObject object;
    object.id             = 1;
    object.votes          = { { "bowl", 27.0F }, { "dining table", 25.0F } };
    object.operator_label = "dining table";
    object.box_pinned     = true;
    object.box_centre     = { 3.0, 3.0 };
    object.box_size       = { 1.6, 0.9 };
    object.box_yaw        = 0.2;
    // A metre-square slab at table height, nowhere near the operator's box.
    for (int i = 0; i < 25; ++i)
    {
        for (int j = 0; j < 25; ++j)
        {
            object.voxels.push_back(map.keyOf({ 0.04 * i, 0.04 * j, 0.72 }));
        }
    }
    map.restore({ object });
    map.setFrame(0.3);  // Refits every other box.
    const MappedObject& back = map.objects().front();
    EXPECT_EQ(back.label(), "dining table");
    EXPECT_FLOAT_EQ(back.confidence(), 1.0F);
    EXPECT_DOUBLE_EQ(back.box_centre.x(), 3.0);
    EXPECT_DOUBLE_EQ(back.box_size.x(), 1.6);
    EXPECT_DOUBLE_EQ(back.box_yaw, 0.2);
    EXPECT_NEAR(back.z_max, 0.74, 0.03);  // The height still comes from the voxels.
}

TEST(ObjectMap, TellsAnObjectWhoseEmbeddingMovedFromItsCopy)
{
    MappedObject object;
    object.embedding  = { 0.1F, 0.2F, 0.3F };
    MappedObject copy = object;
    EXPECT_TRUE(copy == object);
    object.embedding.back() = 0.4F;
    EXPECT_FALSE(copy == object);
    copy.embedding = { 0.1F, 0.2F };
    EXPECT_FALSE(copy == object);
    EXPECT_TRUE(MappedObject{} == MappedObject{});  // No embedding on either side.
}

TEST(ObjectMap, KeysRoundTrip)
{
    const ObjectMap       map;
    const Eigen::Vector3d point(-3.21, 7.5, 0.83);
    const Eigen::Vector3d centre = map.centreOf(map.keyOf(point));
    EXPECT_LT((centre - point).cwiseAbs().maxCoeff(), map.params().voxel);
}

}  // namespace
}  // namespace canopy
