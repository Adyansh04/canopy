/**
 * @file test_object_cleanup.cpp
 * @brief Merging duplicates, dropping fragments, and the clean-up pass.
 */

#include <gmock/gmock.h>

#include <numbers>
#include <tuple>
#include <vector>

#include "canopy/objects/object_map.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

/// A block of voxels from @p x0 to @p x1 along x, a chair's depth and height.
MappedObject block(const ObjectMap& map, int id, double x0, double x1, int observations)
{
    MappedObject object;
    object.id           = id;
    object.votes        = { { "chair", 10.0F } };
    object.observations = observations;
    object.first_seen   = 1.0;
    object.last_seen    = 50.0;
    for (int i = 0; 0.04 * i < x1 - x0; ++i)
    {
        for (int j = 0; j < 12; ++j)
        {
            for (int k = 0; k < 20; ++k)
            {
                object.voxels.push_back(map.keyOf({ x0 + (0.04 * i), 0.04 * j, 0.04 * k }));
            }
        }
    }
    return object;
}

/// Voxels filling the box from @p low to @p high, all voted @p label.
MappedObject solid(
    const ObjectMap& map, int id, const std::string& label, float votes, const Eigen::Vector3d& low,
    const Eigen::Vector3d& high)
{
    MappedObject object;
    object.id                   = id;
    object.votes                = { { label, votes } };
    object.observations         = 10;
    const Eigen::Array3i counts = ((high - low) / 0.04).array().round().cast<int>();
    for (int i = 0; i < counts.x(); ++i)
    {
        for (int j = 0; j < counts.y(); ++j)
        {
            for (int k = 0; k < counts.z(); ++k)
            {
                const Eigen::Vector3d step(i + 0.5, j + 0.5, k + 0.5);
                object.voxels.push_back(map.keyOf(low + (0.04 * step)));
            }
        }
    }
    return object;
}

TEST(ObjectMap, MergesTwoSidesOfATableThatShareNoVoxels)
{
    // A chair hides the middle of a 3 m table, so each view masks one end of it.
    const Camera camera;
    const Box    table{ "table", { 1.0, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    const Box    left{ "table", { 1.0, 1.0, 0.0 }, { 2.5, 1.8, 0.75 } };
    const Box    right{ "table", { 2.55, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    ObjectMap    map;
    Frame        first =
        render(camera, camera.pose(1.75, 0.0, std::numbers::pi / 2.0), { table }, { left }, 1.0);
    fuse(map, first);
    Frame second =
        render(camera, camera.pose(3.25, 0.0, std::numbers::pi / 2.0), { table }, { right }, 2.0);
    fuse(map, second);
    ASSERT_EQ(countActive(map), 2);

    EXPECT_EQ(map.mergeDuplicates(), 1);
    ASSERT_EQ(countActive(map), 1);
    EXPECT_GT(byLabel(map, "table")->box_size.maxCoeff(), 2.5);
}

TEST(ObjectMap, JoinsTheEndsOfATableButNotTwoChairs)
{
    // Each gap is 0.6 m: a chair hides a table's middle, and two chairs stand side by side.
    const Camera           camera;
    const Box              table{ "table", { 1.0, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    const Box              left{ "table", { 1.0, 1.0, 0.0 }, { 1.9, 1.8, 0.75 } };
    const Box              right{ "table", { 2.5, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    const Box              chair_a{ "chair", { 5.0, 1.0, 0.0 }, { 5.45, 1.45, 0.9 } };
    const Box              chair_b{ "chair", { 6.05, 1.0, 0.0 }, { 6.5, 1.45, 0.9 } };
    ObjectMap              map;
    const std::vector<Box> scene{ table, chair_a, chair_b };
    for (const auto& [x, masks] :
         std::vector<std::pair<double, std::vector<Box>>>{ { 1.45, { left } },
                                                           { 3.25, { right } },
                                                           { 5.75, { chair_a, chair_b } } })
    {
        Frame frame = render(camera, camera.pose(x, -0.2, std::numbers::pi / 2.0), scene, masks, x);
        fuse(map, frame);
    }
    ASSERT_EQ(countActive(map), 4);

    map.mergeDuplicates();
    EXPECT_EQ(countActive(map), 3);
    EXPECT_GT(byLabel(map, "table")->box_size.maxCoeff(), 2.5);
}

TEST(ObjectMap, MergesALowFragmentUnderTheBedItBelongsTo)
{
    // A bed frame, and one of its legs seen alone in another view: too low to touch the frame.
    const Camera camera;
    const Box    bed{ "bed", { 1.0, 1.2, 0.35 }, { 3.0, 2.2, 0.72 } };
    const Box    leg{ "bed", { 2.6, 1.3, 0.0 }, { 2.9, 1.6, 0.15 } };
    ObjectMap    map;
    const auto   pose  = camera.pose(2.0, 0.2, std::numbers::pi / 2.0);
    Frame        first = render(camera, pose, { bed, leg }, { bed }, 1.0);
    fuse(map, first);
    Frame second = render(camera, pose, { bed, leg }, { leg }, 2.0);
    fuse(map, second);
    ASSERT_EQ(countActive(map), 2);

    map.mergeDuplicates();
    EXPECT_EQ(countActive(map), 1);
}

TEST(ObjectMap, DropsAFragmentNoSecondSightingConfirms)
{
    const Camera camera;
    const Box    vase{ "vase", { 2.0, 1.2, 0.75 }, { 2.1, 1.3, 0.95 } };
    ObjectMap    map;
    const auto   pose  = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    Frame        first = render(camera, pose, { kTable, vase, kWall }, { kTable, vase }, 1.0);
    fuse(map, first);
    Frame second = render(camera, pose, { kTable, vase, kWall }, { kTable }, 2.0);
    fuse(map, second);

    const double window = ObjectMapParams{}.confirm_s;
    EXPECT_EQ(map.pruneUnconfirmed(window - 10.0), 0);  // Within the window: it may yet be seen.
    EXPECT_EQ(map.pruneUnconfirmed(window + 10.0), 1);
    EXPECT_EQ(byLabel(map, "vase"), nullptr);
    EXPECT_NE(byLabel(map, "table"), nullptr);
}

TEST(ObjectMap, KeepsTheSightingStampsAcrossAMerge)
{
    std::vector<double> counted;
    for (int i = 0; i < 20; ++i)
    {
        recordSighting(counted, static_cast<double>(19 - i));
    }
    EXPECT_EQ(counted.size(), kMaxSightingStamps);
    EXPECT_TRUE(std::ranges::is_sorted(counted));
    EXPECT_DOUBLE_EQ(counted.back(), 19.0);
    EXPECT_FALSE(isNewSighting(counted, 18.97, 0.05));
    EXPECT_TRUE(isNewSighting(counted, 18.5, 0.05));
}

TEST(ObjectMap, JoinsTwoGlimpsesOfATableBeforeDroppingEither)
{
    // One end of the table seen once, the other once more than the confirmation window later.
    const Camera    camera;
    const Box       table{ "table", { 1.0, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    const Box       left{ "table", { 1.0, 1.0, 0.0 }, { 2.5, 1.8, 0.75 } };
    const Box       right{ "table", { 2.55, 1.0, 0.0 }, { 4.0, 1.8, 0.75 } };
    ObjectMapParams params;
    params.housekeeping_period_s = 0.0;
    ObjectMap map(params);
    Frame     first =
        render(camera, camera.pose(1.75, 0.0, std::numbers::pi / 2.0), { table }, { left }, 1.0);
    fuse(map, first);
    Frame second = render(
        camera,
        camera.pose(3.25, 0.0, std::numbers::pi / 2.0),
        { table },
        { right },
        params.confirm_s + 10.0);
    fuse(map, second);

    ASSERT_EQ(countActive(map), 1);
    EXPECT_GT(byLabel(map, "table")->box_size.maxCoeff(), 2.5);
}

TEST(ObjectMap, KeepsAMovedNightstandApartFromThePlaceItLeft)
{
    // 0.8 m from where it stood to where it turned up: as near as the two ends of a table.
    ObjectMap    map;
    MappedObject was = solid(map, 1, "nightstand", 10.0F, { 0.0, 0.0, 0.0 }, { 0.6, 0.6, 0.72 });
    MappedObject is  = solid(map, 2, "nightstand", 10.0F, { 0.0, 1.4, 0.0 }, { 0.6, 2.0, 0.72 });
    was.first_seen   = 1.0;
    was.last_seen    = 50.0;
    is.first_seen    = 100.0;
    is.last_seen     = 120.0;
    map.restore({ was, is }, 3);
    EXPECT_EQ(map.mergeDuplicates(), 1);  // Nobody looked where it stood: it may be one long one.

    was.look = { .stamp = 90.0, .shown = 0.7F, .hidden = 0.3F, .behind = 0 };
    for (const auto& both : { std::vector{ was, is }, std::vector{ is, was } })
    {
        ObjectMap looked;
        looked.restore(both, 3);
        EXPECT_EQ(looked.mergeDuplicates(), 0);
    }
}

TEST(ObjectMap, WhatWasSeenFromStandstillStaysConfirmedWithPiecesSeenOnTheWay)
{
    // One end of a table seen twice from standstill, all of it more often while the robot walked.
    ObjectMap    map;
    MappedObject end   = solid(map, 1, "table", 10.0F, { 0.0, 0.0, 0.0 }, { 0.8, 0.8, 0.72 });
    MappedObject whole = solid(map, 2, "table", 10.0F, { 0.0, 0.0, 0.0 }, { 1.6, 0.8, 0.72 });
    end.observations   = 2;
    whole.observations = 5;
    whole.still_seen   = false;
    map.restore({ end, whole }, 3);
    ASSERT_EQ(map.mergeDuplicates(), 1);
    ASSERT_EQ(countActive(map), 1);
    EXPECT_TRUE(map.confirmed(*byLabel(map, "table")));
}

TEST(ObjectMap, KeepsTwoObjectsAnOperatorToldApart)
{
    ObjectMap    map;
    MappedObject left    = block(map, 1, 0.0, 0.48, 30);
    MappedObject right   = block(map, 2, 0.48, 0.96, 30);  // Touching: one chair to the merge pass.
    left.operator_label  = "chair";
    right.operator_label = "chair";
    map.restore({ left, right }, 9);
    map.mergeDuplicates();
    EXPECT_EQ(map.objects().size(), 2U);
    EXPECT_EQ(map.nextId(), 9);  // The saved counter, not the highest id plus one.
}

TEST(ObjectMap, KeepsATableApartFromTheOneAPersonSaysItIsNot)
{
    // Linked as moved, 0.7 m clear of where it stood: as near as the two ends of one table.
    const Camera camera{ .pitch = 0.3 };
    const auto   pose = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    const Box    here{ "table", { 0.2, 1.0, 0.0 }, { 1.0, 1.6, 0.75 } };
    const Box    there = shifted(here, { 1.5, 0.0, 0.0 });
    ObjectMap    map;
    for (const auto& [box, stamp] : std::vector<std::pair<Box, double>>{ { here, 1.0 },
                                                                         { here, 2.0 },
                                                                         { there, 3.0 },
                                                                         { there, 4.0 },
                                                                         { there, 5.0 } })
    {
        fuse(map, render(camera, pose, { box }, { box }, stamp));
    }
    ASSERT_EQ(countActive(map), 1);
    const int id    = byLabel(map, "table")->id;
    const int other = map.partMove(id, "Ana", 6.0);
    ASSERT_NE(other, 0);
    EXPECT_EQ(map.mergeDuplicates(), 0);
    EXPECT_NE(std::as_const(map).find(id), nullptr);
    EXPECT_NE(std::as_const(map).find(other), nullptr);
}

TEST(ObjectMap, KeepsTwoDesksApartThroughAMergeOfOneOfThem)
{
    // The ends of two desks 0.8 m apart, seen through between, and a better view of the first.
    ObjectMap                       map;
    const std::vector<MappedObject> desks{
        solid(map, 1, "desk", 5.0F, { 1.0, 0.0, 0.6 }, { 2.4, 0.64, 0.76 }),
        solid(map, 2, "desk", 5.0F, { 3.2, 0.0, 0.6 }, { 4.6, 0.64, 0.76 }),
    };
    MappedObject better = solid(map, 3, "desk", 9.0F, { 1.0, 0.0, 0.6 }, { 2.4, 0.64, 0.76 });
    better.observations = 20;
    map.restore({ desks[0], desks[1], better }, 4);
    map.restoreOpenBetween({ { 1, 2 } });

    EXPECT_EQ(map.mergeDuplicates(), 1);
    EXPECT_EQ(countActive(map), 2);
    EXPECT_THAT(map.openBetween(), ::testing::ElementsAre(::testing::Pair(2, 3)));
}

TEST(ObjectMap, KeepsWhatAnOperatorSaidThroughAMerge)
{
    ObjectMap    map;
    MappedObject named   = block(map, 1, 0.0, 0.48, 5);
    MappedObject plain   = block(map, 2, 0.48, 0.96, 40);
    named.operator_label = "chair";  // The same label as its neighbour: the merge pass joins them.
    named.name           = "the reading chair";
    named.operator_named = true;
    named.checked        = true;
    map.restore({ named, plain });
    map.mergeDuplicates();
    ASSERT_EQ(map.objects().size(), 1U);
    const MappedObject& kept = map.objects().front();
    EXPECT_EQ(kept.id, 1);  // Fewer sightings, but the one the operator worked on.
    EXPECT_EQ(kept.operator_label, "chair");
    EXPECT_EQ(kept.name, "the reading chair");
    EXPECT_TRUE(kept.checked);
}

TEST(ObjectMap, CleansUpTheFloorButNotARugOrWhatAnOperatorChecked)
{
    ObjectMap    map;
    MappedObject slab   = solid(map, 1, "table", 9.0F, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 0.08 });
    MappedObject rug    = solid(map, 2, "rug", 9.0F, { 2.0, 0.0, 0.0 }, { 3.0, 1.0, 0.04 });
    MappedObject boards = solid(map, 3, "rug", 9.0F, { 4.0, 0.0, 0.0 }, { 5.0, 1.0, 0.04 });
    MappedObject kept   = solid(map, 4, "table", 9.0F, { 6.0, 0.0, 0.0 }, { 7.0, 1.0, 0.08 });
    boards.name         = "Wooden Floor";  // The describer saw floorboards, whatever the votes.
    kept.checked        = true;
    const MappedObject low_table =
        solid(map, 5, "coffee table", 9.0F, { 8.0, 0.0, 0.0 }, { 9.0, 1.0, 0.4 });
    const MappedObject basket =
        solid(map, 6, "basket", 9.0F, { 10.0, 0.0, 0.0 }, { 10.4, 0.3, 0.12 });
    map.restore({ slab, rug, boards, kept, low_table, basket });

    const std::vector<std::string> removed = map.cleanUp({});
    EXPECT_THAT(removed, testing::ElementsAre("1 table (the floor)", "3 rug (the floor)"));
    EXPECT_EQ(map.find(1)->state, ObjectState::kRemoved);
    EXPECT_EQ(map.find(1)->removed_by, "clean-up: the floor");
    EXPECT_EQ(map.find(2)->state, ObjectState::kActive);
    EXPECT_EQ(map.find(4)->state, ObjectState::kActive);
    EXPECT_TRUE(map.find(4)->removed_by.empty());
    EXPECT_EQ(map.find(5)->state, ObjectState::kActive);
}

TEST(ObjectMap, CleansUpAPieceOfASofaButNotWhatStandsOnOrBesideIt)
{
    ObjectMap          map;
    const MappedObject sofa  = solid(map, 1, "sofa", 20.0F, { 0.0, 0.0, 0.0 }, { 1.6, 0.8, 0.8 });
    const MappedObject piece = solid(map, 2, "chair", 2.0F, { 0.4, 0.2, 0.0 }, { 0.8, 0.6, 0.4 });
    // As weak and as far inside, but an operator relabelled it: theirs to judge.
    MappedObject cushion      = solid(map, 3, "pillow", 2.0F, { 0.8, 0.2, 0.0 }, { 1.2, 0.6, 0.4 });
    cushion.operator_label    = "cushion";
    const MappedObject beside = solid(map, 4, "chair", 2.0F, { 1.6, 0.0, 0.0 }, { 2.0, 0.4, 0.8 });
    const MappedObject book   = solid(map, 5, "book", 1.0F, { 0.2, 0.2, 0.8 }, { 0.4, 0.4, 0.84 });
    map.restore({ sofa, piece, cushion, beside, book });

    const std::vector<std::string> removed = map.cleanUp({});
    EXPECT_THAT(removed, testing::ElementsAre("2 chair (inside O1)"));
    EXPECT_EQ(map.find(2)->removed_by, "clean-up: inside O1");
    EXPECT_EQ(map.find(1)->state, ObjectState::kActive);
    EXPECT_EQ(map.find(3)->state, ObjectState::kActive);
    EXPECT_EQ(map.find(4)->state, ObjectState::kActive);
    EXPECT_EQ(map.find(5)->state, ObjectState::kActive);  // Resting on it, not standing in it.
    EXPECT_TRUE(map.cleanUp({}).empty());                 // Nothing left to take on a second call.
}

}  // namespace
}  // namespace canopy
