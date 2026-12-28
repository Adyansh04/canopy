/**
 * @file test_object_fusion.cpp
 * @brief Objects from masks and depth: fusing views, tops, drift, sightings, absence and embeddings.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <tuple>
#include <vector>

#include "canopy/objects/object_map.hpp"
#include "canopy/observations/box_sampling.hpp"
#include "canopy/observations/voxel_keys.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

std::vector<float> embeddingAt(double cosine)
{
    return { static_cast<float>(cosine),
             static_cast<float>(std::sqrt(1.0 - (cosine * cosine))),
             0.0F,
             0.0F };
}

TEST(ObjectMap, FusesATableAndTheMugOnItAcrossViews)
{
    const Camera           camera;
    const std::vector<Box> scene{ kTable, kMug, kWall };
    ObjectMap              map;

    // From the table's near side, then from its left end.
    Frame first =
        render(camera, camera.pose(2.6, 0.2, std::numbers::pi / 2.0), scene, { kTable, kMug }, 1.0);
    fuse(map, first);
    Frame second = render(camera, camera.pose(1.2, 1.4, 0.0), scene, { kTable, kMug }, 2.0);
    fuse(map, second);

    ASSERT_EQ(countActive(map), 2);
    const MappedObject* table = byLabel(map, "table");
    const MappedObject* mug   = byLabel(map, "mug");
    ASSERT_NE(table, nullptr);
    ASSERT_NE(mug, nullptr);
    EXPECT_EQ(table->observations, 2);
    EXPECT_EQ(mug->observations, 2);
    EXPECT_EQ(mug->support, table->id);
    EXPECT_NEAR(mug->centroid.x(), 2.54, 0.05);
    EXPECT_NEAR(mug->centroid.y(), 1.34, 0.05);
    EXPECT_NEAR(table->z_max, 0.75, 0.06);
    // The table's box spans what was seen of it: most of its top.
    EXPECT_GT(table->box_size.maxCoeff(), 0.9);

    const std::vector<Surface> surfaces = map.surfaces();
    ASSERT_EQ(surfaces.size(), 1U);
    EXPECT_NEAR(surfaces[0].height, 0.75, 0.06);
}

TEST(ObjectMap, TakesATablesTopBelowTheMugItsMaskTookIn)
{
    // The table's mask takes in the mug standing on it, as a mask's edge does: the surface is the
    // table's top all the same, and the mug stands on it.
    const Camera camera;
    const Box    table_and_mug{ "table", { 2.0, 1.0, 0.0 }, { 3.2, 1.8, 0.85 } };
    ObjectMap    map;
    // From the table's near side, then from its left end.
    Frame first = render(
        camera,
        camera.pose(2.6, 0.2, std::numbers::pi / 2.0),
        { kTable, kMug, kWall },
        { table_and_mug, kMug },
        1.0);
    fuse(map, first);
    Frame second = render(
        camera,
        camera.pose(1.2, 1.4, 0.0),
        { kTable, kMug, kWall },
        { table_and_mug, kMug },
        2.0);
    fuse(map, second);
    const MappedObject* table = byLabel(map, "table");
    const MappedObject* mug   = byLabel(map, "mug");
    ASSERT_NE(table, nullptr);
    ASSERT_NE(mug, nullptr);
    EXPECT_GT(table->z_max, 0.8);  // The mug's voxels are the table's too.
    const std::vector<Surface> surfaces = map.surfaces();
    ASSERT_EQ(surfaces.size(), 1U);
    EXPECT_NEAR(surfaces[0].height, 0.75, 0.05);
    EXPECT_EQ(mug->support, table->id);
}

TEST(ObjectMap, KeepsAShelfsTopAboveItsLowerTier)
{
    // A deep low tier a high camera sees from above, and a back panel to 1.4 m a low camera sees
    // from the front, as one shelf: the tier's dense top is no clutter, and the shelf's top
    // stays its highest voxel.
    const Camera head;
    Camera       chest;
    chest.height = 1.03;
    chest.pitch  = 0.349;
    const Box tier{ "shelf", { 2.0, 1.0, 0.0 }, { 3.0, 1.85, 0.4 } };
    const Box panel{ "shelf", { 2.0, 1.85, 0.0 }, { 3.0, 1.95, 1.4 } };
    const Box shelf{ "shelf", { 2.0, 1.0, 0.0 }, { 3.0, 1.95, 1.4 } };
    ObjectMap map;
    Frame     above = render(
        head,
        head.pose(2.5, 0.2, std::numbers::pi / 2.0),
        { tier, panel, kWall },
        { shelf },
        1.0);
    fuse(map, above);
    Frame front = render(
        chest,
        chest.pose(2.5, -0.5, std::numbers::pi / 2.0),
        { tier, panel, kWall },
        { shelf },
        2.0);
    fuse(map, front);
    const MappedObject* mapped = byLabel(map, "shelf");
    ASSERT_NE(mapped, nullptr);
    EXPECT_GT(mapped->z_max, 1.3);
    EXPECT_NEAR(mapped->top, mapped->z_max, 0.05);
}

TEST(ObjectMap, TakesNoTopFromFurnitureTallerThanTheViewReached)
{
    // A bookshelf a metre off, taller than the camera looks up: its mask runs off the image
    // and its highest voxel is only where the view stopped. The table beside it is seen whole.
    const Camera camera;
    const Box    shelf{ "bookshelf", { 2.0, 1.8, 0.0 }, { 3.0, 2.15, 2.0 } };
    const Box    table{ "table", { 3.4, 1.6, 0.0 }, { 4.4, 2.0, 0.75 } };
    ObjectMap    map;
    Frame        frame = render(
        camera,
        camera.pose(3.2, 0.9, std::numbers::pi / 2.0),
        { shelf, table },
        { shelf, table },
        1.0);
    fuse(map, frame);

    ASSERT_NE(byLabel(map, "bookshelf"), nullptr);
    ASSERT_NE(byLabel(map, "table"), nullptr);
    EXPECT_LT(byLabel(map, "bookshelf")->z_max, 1.2);
    const std::vector<Surface> surfaces = map.surfaces();
    ASSERT_EQ(surfaces.size(), 1U);
    EXPECT_EQ(surfaces[0].id, byLabel(map, "table")->id);
}

TEST(ObjectMap, ToleratesLocalisationDriftBetweenVisits)
{
    const Camera           camera;
    const std::vector<Box> scene{ kTable, kMug, kWall };
    ObjectMap              map;
    Frame                  first =
        render(camera, camera.pose(2.6, 0.2, std::numbers::pi / 2.0), scene, { kTable, kMug }, 1.0);
    fuse(map, first);

    // Same view, but the map now believes the robot stands 0.15 m further right.
    Eigen::Isometry3d drifted = camera.pose(2.6, 0.2, std::numbers::pi / 2.0);
    Frame             again   = render(camera, drifted, scene, { kTable, kMug }, 2.0);
    again.input.map_from_camera.translation() += Eigen::Vector3d(0.15, 0.10, 0.0);
    fuse(map, again);

    EXPECT_EQ(countActive(map), 2);
}

TEST(ObjectMap, LetsASharedLabelJoinWhatAWeakEmbeddingAloneWouldNot)
{
    // Crops of one table from two visits can score 0.6 on an image embedder; the shared label
    // still joins the second sighting, which drift has put 0.15 m past the table's end.
    const Camera            camera;
    const std::vector<Box>  scene{ kTable, kWall };
    const Eigen::Isometry3d view = camera.pose(2.6, 0.2, std::numbers::pi / 2.0);
    ObjectMap               map;
    for (const auto& [stamp, cosine, drift] :
         std::vector<std::tuple<double, double, double>>{ { 1.0, 1.0, 0.0 }, { 2.0, 0.6, 0.75 } })
    {
        Frame frame = render(camera, view, scene, { kTable }, stamp);
        for (MaskInput& input : frame.inputs)
        {
            input.embedding = embeddingAt(cosine);
        }
        frame.input.map_from_camera.translation() += Eigen::Vector3d(drift, 0.0, 0.0);
        fuse(map, frame);
    }
    EXPECT_EQ(countActive(map), 1);
}

TEST(ObjectMap, ForgetsAnObjectThatIsGone)
{
    const Camera camera;
    ObjectMap    map;
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    Frame        seen = render(camera, pose, { kTable, kMug, kWall }, { kTable, kMug }, 1.0);
    fuse(map, seen);
    ASSERT_NE(byLabel(map, "mug"), nullptr);

    for (int step = 0; step < 12; ++step)
    {
        Frame gone = render(camera, pose, { kTable, kWall }, { kTable }, 2.0 + step);
        fuse(map, gone);
    }
    const auto mug =
        std::find_if(map.objects().begin(), map.objects().end(), [](const MappedObject& o) {
            return o.label() == "mug";
        });
    ASSERT_NE(mug, map.objects().end());
    EXPECT_EQ(mug->state, ObjectState::kRemoved);
    EXPECT_NE(byLabel(map, "table"), nullptr);
}

TEST(ObjectMap, KeepsAnUndetectedObjectThatIsStillThere)
{
    const Camera camera;
    ObjectMap    map;
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    Frame        seen = render(camera, pose, { kTable, kMug, kWall }, { kTable, kMug }, 1.0);
    fuse(map, seen);

    // The detector misses the mug, but depth still finds it where it was.
    for (int step = 0; step < 12; ++step)
    {
        Frame missed = render(camera, pose, { kTable, kMug, kWall }, { kTable }, 2.0 + step);
        fuse(map, missed);
    }
    const MappedObject* mug = byLabel(map, "mug");
    ASSERT_NE(mug, nullptr);
    EXPECT_EQ(mug->state, ObjectState::kActive);
}

TEST(ObjectMap, DropsWhatTheRobotsOwnBodyBoxHolds)
{
    // The camera sees the robot's own leg 0.4 m ahead, which the detector calls something, and a
    // ladder 1.6 m out. With the body boxed in the base frame, only the ladder is mapped.
    const Camera      camera;
    const Box         leg{ "phantom", { 1.95, 0.35, 0.0 }, { 2.1, 0.5, 0.5 } };
    const Box         ladder{ "ladder", { 1.7, 1.6, 0.0 }, { 2.3, 1.7, 1.5 } };
    const auto        pose          = camera.pose(2.0, 0.0, std::numbers::pi / 2.0);
    Eigen::Isometry3d map_from_base = Eigen::Isometry3d::Identity();
    map_from_base.translate(Eigen::Vector3d(2.0, 0.0, 0.0));
    map_from_base.rotate(Eigen::AngleAxisd(std::numbers::pi / 2.0, Eigen::Vector3d::UnitZ()));

    for (const bool boxed : { false, true })
    {
        ObjectMapParams params;
        if (boxed)
        {
            params.self_box = Eigen::AlignedBox3d(
                Eigen::Vector3d(-0.6, -0.35, 0.0),
                Eigen::Vector3d(0.6, 0.35, 0.8));
        }
        ObjectMap map(params);
        Frame     frame           = render(camera, pose, { leg, ladder }, { leg, ladder }, 1.0);
        frame.input.base_from_map = map_from_base.inverse();
        fuse(map, frame);
        EXPECT_NE(byLabel(map, "ladder"), nullptr);
        EXPECT_EQ(byLabel(map, "phantom") == nullptr, boxed);
    }
}

TEST(ObjectMap, WhatAnOperatorCalledAnObjectDecidesWhichMasksJoinIt)
{
    // Masks of what stood on it once gave the table more votes as a bowl than as a table.
    const Camera camera;
    const Box    bowl{ "bowl", { 2.5, 1.3, 0.75 }, { 2.7, 1.5, 0.83 } };
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kTable, kWall }, { kTable }, stamp));
    }
    MappedObject* table   = map.find(byLabel(map, "table")->id);
    table->votes["bowl"]  = 3.0F * table->votes["table"];
    table->operator_label = "table";
    const int id          = table->id;
    for (const double stamp : { 3.0, 4.0 })
    {
        fuse(map, render(camera, pose, { kTable, bowl, kWall }, { kTable, bowl }, stamp));
    }
    EXPECT_EQ(countActive(map), 2);
    EXPECT_EQ(byLabel(map, "table")->id, id);
    ASSERT_NE(byLabel(map, "bowl"), nullptr);
    EXPECT_LT(byLabel(map, "bowl")->box_size.maxCoeff(), 0.35);
}

TEST(ObjectMap, CountsTwoCamerasAtOneInstantAsOneSighting)
{
    // Two cameras catch a fragment in one render, a few ms apart; only the table is seen again.
    const Camera camera;
    const Box    vase{ "vase", { 2.0, 1.2, 0.75 }, { 2.1, 1.3, 0.95 } };
    ObjectMap    map;
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 1.0, 1.004 })
    {
        Frame frame = render(camera, pose, { kTable, vase, kWall }, { kTable, vase }, stamp);
        fuse(map, frame);
    }
    Frame later = render(camera, pose, { kTable, vase, kWall }, { kTable }, 2.0);
    fuse(map, later);

    EXPECT_EQ(map.pruneUnconfirmed(ObjectMapParams{}.confirm_s + 10.0), 1);
    EXPECT_EQ(byLabel(map, "vase"), nullptr);
    EXPECT_NE(byLabel(map, "table"), nullptr);
}

TEST(ObjectMap, CountsALateKeyframeMaskAsASightingOfItsOwn)
{
    // A slow detector's masks for an older keyframe arrive after those of a newer one.
    const Camera camera;
    ObjectMap    map;
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 20.0, 1.0 })
    {
        Frame frame = render(camera, pose, { kTable, kWall }, { kTable }, stamp);
        fuse(map, frame);
    }

    EXPECT_EQ(byLabel(map, "table")->observations, 2);
}

/// A unit embedding whose cosine with (1, 0, 0, 0) is @p cosine.
TEST(ObjectMap, KeepsAMugApartFromTheTableAnImageEmbedderFindsAlike)
{
    // The mug's mask takes in the table top around it, as a real segmenter's does, and masked crops
    // of unlike objects score 0.7 to 0.8 on an image embedder: not enough to make them one thing.
    const Camera           camera;
    const std::vector<Box> scene{ kTable, kMug, kWall };
    const Box              bleeding{ "mug", { 2.4, 1.2, 0.7 }, { 2.68, 1.48, 0.85 } };
    // And NaN, from an embedder that overflowed: no kinship.
    for (const double cosine : { 0.72, 0.82, std::numeric_limits<double>::quiet_NaN() })
    {
        ObjectMap map;
        for (int step = 0; step < 3; ++step)
        {
            Frame frame = render(
                camera,
                camera.pose(2.6, 0.2, std::numbers::pi / 2.0),
                scene,
                { step == 0 ? kTable : bleeding },
                1.0 + step);
            for (MaskInput& input : frame.inputs)
            {
                input.embedding = embeddingAt(input.label == "table" ? 1.0 : cosine);
            }
            fuse(map, frame);
        }
        map.mergeDuplicates();
        ASSERT_EQ(countActive(map), 2) << cosine;
        const MappedObject* mug = byLabel(map, "mug");
        ASSERT_NE(mug, nullptr);
        EXPECT_EQ(mug->support, byLabel(map, "table")->id);
    }
}

TEST(ObjectMap, JoinsAViewUnderAnotherNameOnlyWhenTheEmbeddingsAgree)
{
    // A second view of a 3 m table, called a desk, overlaps the first by less than a strong match.
    const Camera camera;
    const Box    table{ "table", { 1.0, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    const Box    near{ "table", { 1.0, 1.0, 0.0 }, { 2.5, 1.8, 0.75 } };
    const Box    far{ "desk", { 1.9, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    for (const auto& [cosine, objects] :
         std::vector<std::pair<double, int>>{ { 0.92, 1 }, { 0.82, 2 } })
    {
        ObjectMap map;
        for (const auto& [x, view] :
             std::vector<std::pair<double, Box>>{ { 1.75, near }, { 2.95, far } })
        {
            Frame frame =
                render(camera, camera.pose(x, 0.0, std::numbers::pi / 2.0), { table }, { view }, x);
            for (MaskInput& input : frame.inputs)
            {
                input.embedding = embeddingAt(input.label == "table" ? 1.0 : cosine);
            }
            fuse(map, frame);
        }
        EXPECT_EQ(countActive(map), objects) << cosine;
    }
}

TEST(ObjectMap, KeepsABookApartFromTheShelfItStandsIn)
{
    // An open shelf with a book on its lower tier. The shelf's mask takes in everything inside its
    // box, the book included, as the mock detector's does, so the book lies within the shelf.
    const Camera           camera;
    const Box              shelf{ "shelf", { 2.0, 1.4, 0.0 }, { 3.2, 1.8, 1.2 } };
    const Box              book{ "book", { 2.4, 1.5, 0.3 }, { 2.6, 1.7, 0.55 } };
    const std::vector<Box> scene{
        { "back", { 2.0, 1.75, 0.0 }, { 3.2, 1.8, 1.2 } },
        { "side", { 2.0, 1.4, 0.0 }, { 2.05, 1.8, 1.2 } },
        { "side", { 3.15, 1.4, 0.0 }, { 3.2, 1.8, 1.2 } },
        { "tier", { 2.0, 1.4, 0.25 }, { 3.2, 1.8, 0.3 } },
        book,
        kWall,
    };
    // The shelf first; then frames in which only the book is detected.
    ObjectMap map;
    for (int step = 0; step < 3; ++step)
    {
        Frame frame = render(
            camera,
            camera.pose(2.6, 0.3, std::numbers::pi / 2.0),
            scene,
            { step == 0 ? shelf : book },
            1.0 + step);
        fuse(map, frame);
    }
    EXPECT_EQ(countActive(map), 2);
    ASSERT_NE(byLabel(map, "book"), nullptr);
    EXPECT_EQ(byLabel(map, "shelf")->votes.count("book"), 0U);
}

/// What a LiDAR returns from a 0.6 x 0.4 x 0.8 m cabinet from (2.8, 0.8): its front and its top.
Observation lidarCabinet(ObservationBatch& batch, double stamp, bool top)
{
    // Returns 2 cm apart: 21 across, 38 up the front and 31 deep over the top.
    std::vector<Eigen::Vector3f> returns;
    for (int across = 0; across <= 20; ++across)
    {
        const float y = 0.8F + (0.02F * static_cast<float>(across));
        for (int up = 0; up < 38; ++up)
        {
            // The front face, towards the robot at the origin.
            returns.emplace_back(2.8F, y, 0.05F + (0.02F * static_cast<float>(up)));
        }
        for (int deep = 0; top && deep <= 30; ++deep)
        {
            returns.emplace_back(2.8F + (0.02F * static_cast<float>(deep)), y, 0.8F);
        }
    }
    const auto points = batch.allocatePoints(returns.size());
    std::ranges::copy(returns, points.begin());
    Observation observation;
    observation.stamp         = stamp;
    observation.label         = batch.keepText("cabinet");
    observation.score         = 0.8F;
    observation.points        = points;
    observation.sensor_origin = Eigen::Vector3f(0.0F, 0.0F, 1.2F);
    return observation;
}

TEST(ObjectFusion, ALidarOnlyObservationCreatesConfirmsAndAbsorbs)
{
    ObjectMap        map;
    ObservationBatch batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 20);
    batch.add(lidarCabinet(batch, 1.0, true));
    const FusionOutcome first = map.integrate(batch, 1.0);
    ASSERT_EQ(first.outcomes.size(), 1U);
    ASSERT_NE(first.outcomes[0].object, 0);
    EXPECT_FALSE(first.outcomes[0].best_view);  // No image: no view to keep.

    batch.clear();
    batch.add(lidarCabinet(batch, 2.0, true));
    const FusionOutcome second = map.integrate(batch, 2.0);
    ASSERT_EQ(second.outcomes.size(), 1U);
    EXPECT_EQ(second.outcomes[0].object, first.outcomes[0].object);

    const MappedObject* cabinet = std::as_const(map).find(first.outcomes[0].object);
    ASSERT_NE(cabinet, nullptr);
    EXPECT_TRUE(map.confirmed(*cabinet));
    EXPECT_EQ(cabinet->label(), "cabinet");
    EXPECT_TRUE(cabinet->top_seen);  // Its top layer spreads over the footprint.
    EXPECT_NEAR(cabinet->z_max, 0.8, 0.05);
}

TEST(ObjectFusion, ALidarThatSeesOnlyAFrontDoesNotSeeTheTop)
{
    ObjectMap        map;
    ObservationBatch batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 20);
    batch.add(lidarCabinet(batch, 1.0, false));
    const FusionOutcome fused = map.integrate(batch, 1.0);
    ASSERT_NE(fused.outcomes[0].object, 0);
    EXPECT_FALSE(std::as_const(map).find(fused.outcomes[0].object)->top_seen);
}

TEST(ObjectFusion, ABoxOnlyDetectionBecomesAnObjectOfThatBox)
{
    ObjectMap         map;
    ObservationBatch  batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 20);
    const OrientedBox box{ .centre = Eigen::Vector3f(2.0F, -1.0F, 0.4F),
                           .size   = Eigen::Vector3f(1.2F, 0.6F, 0.8F),
                           .yaw    = 0.0F };
    Observation       observation;
    observation.stamp    = 1.0;
    observation.label    = batch.keepText("desk");
    observation.score    = 0.9F;
    observation.box      = box;
    observation.points   = sampleBox(box, map.liftParams().voxel, batch);
    observation.top_seen = true;
    batch.add(observation);
    const FusionOutcome fused = map.integrate(batch, 1.0);
    ASSERT_NE(fused.outcomes[0].object, 0);
    const MappedObject* desk = std::as_const(map).find(fused.outcomes[0].object);
    EXPECT_NEAR(desk->box_centre.x(), 2.0, 0.05);
    EXPECT_NEAR(desk->box_centre.y(), -1.0, 0.05);
    EXPECT_NEAR(std::max(desk->box_size.x(), desk->box_size.y()), 1.2, 0.1);
    EXPECT_NEAR(desk->z_max, 0.8, 0.05);
}

TEST(ObjectFusion, AMugStandsOnItsTableDespiteTheTableBleedingIntoItsMask)
{
    const ObjectMapParams params;
    const VoxelGrid       grid(params.voxel);
    // Every voxel centre between the two corners, counted in whole voxels.
    const auto filled =
        [&](MappedObject& object, const Eigen::Vector3d& low, const Eigen::Vector3d& high) {
            const Eigen::Vector3i steps = ((high - low) / params.voxel).array().round().cast<int>();
            for (int i = 0; i <= steps.x(); ++i)
            {
                for (int j = 0; j <= steps.y(); ++j)
                {
                    for (int k = 0; k <= steps.z(); ++k)
                    {
                        object.voxels.push_back(
                            grid.key(low + (params.voxel * Eigen::Vector3d(i, j, k))));
                    }
                }
            }
        };
    MappedObject table;
    table.id             = 1;
    table.votes["table"] = 1.0F;
    table.observations   = 3;
    table.top_seen       = true;  // Seen from above, as fusion marks a table it looked down on.
    filled(table, { 0.0, 0.0, 0.70 }, { 1.2, 0.8, 0.74 });    // Its top, at 0.75 m.
    filled(table, { 0.0, 0.0, 0.02 }, { 0.05, 0.05, 0.70 });  // A leg.
    MappedObject mug;
    mug.id           = 2;
    mug.votes["mug"] = 1.0F;
    mug.observations = 3;
    filled(mug, { 0.50, 0.40, 0.78 }, { 0.58, 0.48, 0.86 });
    // A mask's edge takes in a little of the tabletop and the floor under the table's edge.
    mug.voxels.push_back(grid.key({ 0.50, 0.40, 0.62 }));
    mug.voxels.push_back(grid.key({ 0.54, 0.40, 0.66 }));
    ObjectMap map(params);
    map.restore({ table, mug }, 3);
    const MappedObject* rested = std::as_const(map).find(2);
    ASSERT_NE(rested, nullptr);
    EXPECT_LT(rested->z_min, 0.70);  // Its lowest voxel is below the tabletop...
    EXPECT_EQ(rested->support, 1);   // ...and it still rests on the table.
}

TEST(BoxSampling, RefusesABoxItCannotSample)
{
    const auto box = [](float side) {
        return OrientedBox{ .centre = Eigen::Vector3f::Zero(),
                            .size   = Eigen::Vector3f(side, 1.0F, 1.0F) };
    };
    EXPECT_TRUE(usableBox(box(1.0F)));
    EXPECT_FALSE(usableBox(box(0.0F)));
    EXPECT_FALSE(usableBox(box(100.0F)));  // A detector's fault, not furniture.
    EXPECT_FALSE(usableBox(box(std::numeric_limits<float>::quiet_NaN())));
}

/// A table with a mug and a bowl on it, a crate and a bin on the floor beside it.
std::vector<Box> furnishedCorner()
{
    return { kTable,
             kMug,
             { "bowl", { 2.9, 1.2, 0.75 }, { 3.05, 1.35, 0.83 } },
             { "crate", { 1.2, 1.2, 0.0 }, { 1.6, 1.6, 0.4 } },
             { "bin", { 3.6, 1.3, 0.0 }, { 3.9, 1.6, 0.4 } } };
}

TEST(ObjectFusion, APoseThatIsOffMovesNothing)
{
    Camera camera;
    camera.pitch                 = 0.45;
    const auto             pose  = camera.pose(2.5, -1.2, std::numbers::pi / 2.0);
    const std::vector<Box> scene = furnishedCorner();
    ObjectMap              map;
    for (const double stamp : { 1.0, 2.0, 3.0 })
    {
        fuse(map, render(camera, pose, scene, scene, stamp));
    }
    ASSERT_EQ(countActive(map), 5);
    std::map<int, Eigen::Vector2d> before;
    for (const MappedObject& object : map.objects())
    {
        before[object.id] = object.box_centre;
    }
    // The localiser now has the robot 0.3 m to the side and 4 degrees round.
    const Eigen::Isometry3d drift =
        Eigen::Translation3d(0.3, 0.05, 0.0) * Eigen::Translation3d(2.5, -1.2, 0.0) *
        Eigen::AngleAxisd(0.07, Eigen::Vector3d::UnitZ()) * Eigen::Translation3d(-2.5, 1.2, 0.0);
    for (const double stamp : { 10.0, 11.1, 12.2, 13.3 })
    {
        Frame frame                 = render(camera, pose, scene, scene, stamp);
        frame.input.map_from_camera = drift * pose;
        const FusionOutcome   fused = fuse(map, frame);
        const Eigen::Vector3d middle(2.5, 1.3, 0.5);
        EXPECT_LT((fused.shift * drift * middle - middle).norm(), 0.06);
        EXPECT_THAT(fused.events, ::testing::IsEmpty());
    }
    EXPECT_EQ(countActive(map), 5);
    for (const MappedObject& object : map.objects())
    {
        ASSERT_TRUE(before.contains(object.id));
        EXPECT_LT((object.box_centre - before[object.id]).norm(), 0.08) << object.label();
    }
}

}  // namespace
}  // namespace canopy
