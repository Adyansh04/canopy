/**
 * @file test_object_history.cpp
 * @brief Change events and the history queries over them.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <numbers>
#include <set>
#include <tuple>

#include "canopy/objects/object_map.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

std::vector<ObjectEvent::Kind> kindsOf(const ObjectMap& map, int id)
{
    std::vector<ObjectEvent::Kind> kinds;
    for (const ObjectEvent& event : map.events())
    {
        if (event.id == id)
        {
            kinds.push_back(event.kind);
        }
    }
    return kinds;
}

TEST(ObjectHistory, TellsWhenAMugAppearedWentMissingAndWasGone)
{
    const Camera camera;
    ObjectMap    map;
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 1.0, 2.0 })
    {
        Frame seen = render(camera, pose, { kTable, kMug, kWall }, { kTable, kMug }, stamp);
        fuse(map, seen);
    }
    const MappedObject* mug = byLabel(map, "mug");
    ASSERT_NE(mug, nullptr);
    const int id = mug->id;
    EXPECT_THAT(kindsOf(map, id), ::testing::ElementsAre(ObjectEvent::Kind::kAppeared));

    for (int step = 0; step < 12; ++step)
    {
        Frame gone = render(camera, pose, { kTable, kWall }, { kTable }, 3.0 + step);
        fuse(map, gone);
    }
    using K = ObjectEvent::Kind;
    EXPECT_THAT(kindsOf(map, id), ::testing::ElementsAre(K::kAppeared, K::kMissing, K::kRemoved));
    const std::vector<ObjectEvent> story = map.history("O" + std::to_string(id), 0.0, 10);
    ASSERT_EQ(story.size(), 3U);
    EXPECT_NEAR(story.front().at.x(), 2.54, 0.05);
    EXPECT_GT(story.back().stamp, story[1].stamp);
    EXPECT_EQ(map.history("mug", 0.0, 1).size(), 1U) << "the newest, at most";
    EXPECT_TRUE(map.history("sofa", 0.0, 10).empty());
    // Picked out by id, as a search's matches are, the story is the same.
    EXPECT_EQ(map.history(std::set<int>{ id }, 0.0, 10).size(), story.size());
    EXPECT_TRUE(map.history(std::set<int>{}, 0.0, 10).empty());
}

TEST(ObjectHistory, KeepsTheIdOfAMugFoundElsewhereAfterItWentMissing)
{
    const Camera camera;
    ObjectMap    map;
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    // The same table and mug 2.5 m along: too far to be the same object where it stood.
    const Box other_table{ "table", { 4.5, 1.0, 0.0 }, { 5.7, 1.8, 0.75 } };
    const Box far_mug{ "mug", { 5.0, 1.3, 0.75 }, { 5.08, 1.38, 0.85 } };
    for (const double stamp : { 1.0, 2.0 })
    {
        Frame seen = render(camera, pose, { kTable, kMug, kWall }, { kTable, kMug }, stamp);
        fuse(map, seen);
    }
    const int first = byLabel(map, "mug")->id;
    for (int step = 0; step < 12; ++step)
    {
        Frame gone = render(camera, pose, { kTable, kWall }, { kTable }, 3.0 + step);
        fuse(map, gone);
    }
    const auto there = camera.pose(5.1, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 20.0, 21.0 })
    {
        Frame seen =
            render(camera, there, { other_table, far_mug, kWall }, { other_table, far_mug }, stamp);
        fuse(map, seen);
    }
    // Found 2.5 m along after it went missing: the same mug, moved, under its first id.
    const MappedObject* again = byLabel(map, "mug");
    ASSERT_NE(again, nullptr);
    EXPECT_EQ(again->id, first);
    EXPECT_NEAR(again->box_centre.x(), 5.04, 0.1);
    using K = ObjectEvent::Kind;
    EXPECT_THAT(
        kindsOf(map, first),
        ::testing::ElementsAre(K::kAppeared, K::kMissing, K::kRemoved, K::kMoved));
    const auto moved = std::ranges::find_if(map.events(), [&](const ObjectEvent& e) {
        return e.id == first && e.kind == K::kMoved;
    });
    ASSERT_NE(moved, map.events().end());
    ASSERT_TRUE(moved->from.has_value());
    EXPECT_NEAR(moved->from->x(), 2.54, 0.05);
}

TEST(ObjectHistory, NamesTheMugThatWentMissingWhenOneAppearsInAnotherRoom)
{
    const Camera    camera;
    ObjectMapParams params;
    params.relink_s = 10.0;
    ObjectMap map(params);
    map.setRoomLookup([](const Eigen::Vector2d& at) {
        return at.x() < 4.0 ? RoomAt{ "R1", 1 } : RoomAt{ "R2", 2 };
    });
    const auto pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    const Box  other_table{ "table", { 4.5, 1.0, 0.0 }, { 5.7, 1.8, 0.75 } };
    const Box  far_mug{ "mug", { 5.0, 1.3, 0.75 }, { 5.08, 1.38, 0.85 } };
    // One like it stays: the one that turns up elsewhere may be any mug.
    const Box stays{ "mug", { 3.0, 1.3, 0.75 }, { 3.08, 1.38, 0.85 } };
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(
            map,
            render(camera, pose, { kTable, kMug, stays, kWall }, { kTable, kMug, stays }, stamp));
    }
    const int first = byLabel(map, "mug")->id;
    for (int step = 0; step < 12; ++step)
    {
        fuse(map, render(camera, pose, { kTable, stays, kWall }, { kTable, stays }, 30.0 + step));
    }
    const auto old = std::ranges::find_if(map.objects(), [&](const MappedObject& object) {
        return object.id == first;
    });
    ASSERT_NE(old, map.objects().end());
    const double empty = old->existence.lastAbsent();
    ASSERT_GT(empty - old->last_seen, params.relink_s);
    // Long after its last sighting, but soon after its place was seen empty: within relink_s.
    const auto there = camera.pose(5.1, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { empty + 3.0, empty + 4.0 })
    {
        fuse(
            map,
            render(camera, there, { other_table, far_mug, kWall }, { other_table, far_mug }, stamp));
    }
    const auto appeared = std::ranges::find_if(map.events(), [&](const ObjectEvent& event) {
        return event.kind == ObjectEvent::Kind::kAppeared && event.label == "mug" &&
               event.stamp > empty;
    });
    ASSERT_NE(appeared, map.events().end());  // Another room: a new mug, not the old one moved.
    EXPECT_EQ(appeared->other, first);
}

TEST(ObjectHistory, ASofaSeenPartAtATimeHasNotMoved)
{
    // 3.6 m long: the first view takes in its left part, the second all of it.
    const Box    sofa{ "sofa", { 0.0, 1.6, 0.0 }, { 3.6, 2.5, 0.8 } };
    const Camera camera;
    ObjectMap    map;
    const auto   left = camera.pose(0.2, 0.2, std::numbers::pi / 2.0);
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, left, { sofa }, { sofa }, stamp));
    }
    const MappedObject* first = byLabel(map, "sofa");
    ASSERT_NE(first, nullptr);
    const int             id   = first->id;
    const Eigen::Vector2d part = first->box_centre;

    const auto whole = camera.pose(1.8, -0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 3.0, 4.0 })
    {
        fuse(map, render(camera, whole, { sofa }, { sofa }, stamp));
    }
    const MappedObject* seen = byLabel(map, "sofa");
    ASSERT_NE(seen, nullptr);
    ASSERT_EQ(seen->id, id);
    // Its box's middle shifted past move_distance, but the box still covers where it was.
    ASSERT_GT((seen->box_centre - part).norm(), ObjectMapParams{}.move_distance) << "test geometry";
    using K = ObjectEvent::Kind;
    EXPECT_THAT(kindsOf(map, id), ::testing::ElementsAre(K::kAppeared));
}

TEST(ObjectHistory, GoesOnFromARestoredWorldWithoutRepeatingIt)
{
    const Camera camera;
    ObjectMap    map;
    const auto   pose = camera.pose(2.6, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 1.0, 2.0 })
    {
        Frame seen = render(camera, pose, { kTable, kMug, kWall }, { kTable, kMug }, stamp);
        fuse(map, seen);
    }
    const std::vector<ObjectEvent> saved(map.events().begin(), map.events().end());
    ObjectMap                      later;
    later.restore(map.objects(), map.nextId());
    later.restoreEvents(saved);
    Frame seen = render(camera, pose, { kTable, kMug, kWall }, { kTable, kMug }, 50.0);
    fuse(later, seen);
    EXPECT_EQ(later.events().size(), saved.size()) << "nothing new happened";
}

}  // namespace
}  // namespace canopy
