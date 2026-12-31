/**
 * @file test_object_query.cpp
 * @brief find_objects' filters: relations, distance, time, belief and staleness, with the text
 *        ranking searchObjects() gives.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "canopy/query/object_query.hpp"

namespace canopy
{
namespace
{

MappedObject
object(int id, const std::string& label, const Eigen::Vector2d& centre, double z_min, double z_max)
{
    MappedObject made;
    made.id           = id;
    made.votes[label] = 1.0F;
    made.observations = 3;
    made.box_centre   = centre;
    made.box_size     = Eigen::Vector2d(0.2, 0.2);
    made.z_min        = z_min;
    made.z_max        = z_max;
    made.top          = z_max;
    made.last_seen    = 10.0 * id;
    made.existence    = ExistenceBelief({}, made.last_seen);
    return made;
}

/// A kitchen: a table with a mug on it and a crate under it, a cabinet with a cup in it, and
/// a second mug on the floor across the room.
struct Kitchen
{
    WorldSnapshot world;
    RoomTypeTable types;
    SearchParams  params;

    Kitchen()
    {
        MappedObject table     = object(1, "table", { 2.0, 1.0 }, 0.0, 0.75);
        table.box_size         = { 1.2, 0.8 };
        MappedObject mug       = object(2, "mug", { 2.1, 1.0 }, 0.75, 0.85);
        mug.support            = 1;
        MappedObject crate     = object(3, "crate", { 2.0, 1.1 }, 0.0, 0.3);
        MappedObject far       = object(4, "mug", { 6.0, 4.0 }, 0.0, 0.1);
        MappedObject cabinet   = object(5, "cabinet", { 4.0, 0.5 }, 0.0, 1.8);
        cabinet.box_size       = { 0.8, 0.5 };
        MappedObject cup       = object(6, "cup", { 4.1, 0.5 }, 0.9, 1.0);
        world.min_observations = 1;
        world.rooms            = std::make_shared<const RoomModel>();
        for (const MappedObject& made : { table, mug, crate, far, cabinet, cup })
        {
            world.objects.push_back(std::make_shared<const MappedObject>(made));
        }
    }

    [[nodiscard]] std::vector<int> ids(const ObjectQuery& query) const
    {
        std::vector<int> found;
        for (const SearchMatch& match : runQuery(world, query, types, params))
        {
            found.push_back(match.object->id);
        }
        return found;
    }
};

TEST(ObjectQuery, NamesTheThreeRelations)
{
    EXPECT_EQ(relationNamed(""), Relation::kNone);
    EXPECT_EQ(relationNamed("On"), Relation::kOn);
    EXPECT_EQ(relationNamed("in"), Relation::kIn);
    EXPECT_EQ(relationNamed("UNDER"), Relation::kUnder);
    EXPECT_FALSE(relationNamed("beside").has_value());
}

/// A query of @p text standing in @p relation to object @p other.
ObjectQuery related(const std::string& text, Relation relation, int other)
{
    ObjectQuery query;
    query.text            = text;
    query.relation        = relation;
    query.relation_object = other;
    return query;
}

TEST(ObjectQuery, FindsWhatRestsOnWhatStandsInAndWhatIsUnder)
{
    const Kitchen kitchen;
    EXPECT_THAT(kitchen.ids(related("mug", Relation::kOn, 1)), ::testing::ElementsAre(2));
    EXPECT_THAT(kitchen.ids(related("", Relation::kUnder, 1)), ::testing::ElementsAre(3));
    EXPECT_THAT(kitchen.ids(related("", Relation::kIn, 5)), ::testing::ElementsAre(6));
    // Related to an object nobody knows, nothing is.
    EXPECT_TRUE(kitchen.ids(related("", Relation::kOn, 99)).empty());
}

TEST(ObjectQuery, LeavesOutWhatSaysItsRelationAgain)
{
    const MappedObject table = object(5, "dining table", { 2.0, 1.0 }, 0.0, 0.75);
    EXPECT_EQ(thingAsked("mug on the dining table", "on", table), "mug");
    EXPECT_EQ(thingAsked("on O5", "on", table), "");
    EXPECT_EQ(thingAsked("ON the table", "on", table), "");
    EXPECT_EQ(thingAsked("lamp on wheels on the table", "on", table), "lamp on wheels");
    EXPECT_EQ(thingAsked("mug on a tray", "on", table), "mug on a tray");
    EXPECT_EQ(thingAsked("mug_4", "on", table), "mug_4");
}

TEST(ObjectQuery, FiltersByDistanceTimeBeliefAndStaleness)
{
    Kitchen     kitchen;
    ObjectQuery near;
    near.text          = "mug";
    near.near          = Eigen::Vector2d(6.0, 4.5);
    near.near_radius_m = 1.0;
    EXPECT_THAT(kitchen.ids(near), ::testing::ElementsAre(4));
    ObjectQuery recent;
    recent.text         = "mug";
    recent.seen_after_s = 30.0;
    EXPECT_THAT(kitchen.ids(recent), ::testing::ElementsAre(4));
    ObjectQuery sure;
    sure.text          = "mug";
    sure.min_existence = 0.5;
    sure.now_s         = 50.0;
    EXPECT_THAT(kitchen.ids(sure), ::testing::UnorderedElementsAre(2, 4));
    // Unseen for a week, the mugs may well be gone.
    sure.now_s = 7.0 * 24.0 * 3600.0;
    EXPECT_THAT(kitchen.ids(sure), ::testing::IsEmpty());
    MappedObject stale       = *kitchen.world.objects[3];
    stale.state              = ObjectState::kStale;
    kitchen.world.objects[3] = std::make_shared<const MappedObject>(stale);
    ObjectQuery fresh;
    fresh.text          = "mug";
    fresh.include_stale = false;
    EXPECT_THAT(kitchen.ids(fresh), ::testing::ElementsAre(2));
}

TEST(ObjectQuery, RanksWhatIsNotWhereItWasLowerAndListsAGoneOneOnlyForItsOtherPlaces)
{
    Kitchen      kitchen;
    MappedObject second = *kitchen.world.objects[1];
    MappedObject fourth = *kitchen.world.objects[3];
    ASSERT_EQ(second.label(), "mug");
    second.state             = ObjectState::kStale;
    fourth.state             = ObjectState::kRemoved;
    kitchen.world.objects[1] = std::make_shared<const MappedObject>(second);
    kitchen.world.objects[3] = std::make_shared<const MappedObject>(fourth);
    ObjectQuery mug;
    mug.text = "mug";
    EXPECT_THAT(kitchen.ids(mug), ::testing::ElementsAre(2));
    // It once stood elsewhere: somewhere to look.
    fourth.expected          = { ExpectedPlace{} };
    kitchen.world.objects[3] = std::make_shared<const MappedObject>(fourth);
    const auto matches       = runQuery(kitchen.world, mug, {}, {});
    ASSERT_EQ(matches.size(), 2U);
    EXPECT_EQ(matches[0].object->id, 2);
    EXPECT_DOUBLE_EQ(matches[0].score, 0.5);
    EXPECT_EQ(matches[1].object->id, 4);
    EXPECT_DOUBLE_EQ(matches[1].score, 0.25);
    // Nobody asked for it by name, or a person said it is no object: not there.
    ObjectQuery all;
    EXPECT_THAT(kitchen.ids(all), ::testing::Not(::testing::Contains(4)));
    fourth.removed_by        = "operator";
    kitchen.world.objects[3] = std::make_shared<const MappedObject>(fourth);
    EXPECT_THAT(kitchen.ids(mug), ::testing::ElementsAre(2));
}

TEST(ObjectQuery, RanksPlainTextAsTheSearchDoes)
{
    const Kitchen                    kitchen;
    std::vector<const MappedObject*> all;
    all.reserve(kitchen.world.objects.size());
    for (const auto& held : kitchen.world.objects)
    {
        all.push_back(held.get());
    }
    for (const std::string text : { "mug", "cup", "O3", "", "all the objects", "furniture" })
    {
        std::vector<int> searched;
        for (const SearchMatch& match : searchObjects(all, text, {}, kitchen.types, kitchen.params))
        {
            searched.push_back(match.object->id);
        }
        ObjectQuery query;
        query.text = text;
        EXPECT_EQ(kitchen.ids(query), searched) << text;
    }
}

}  // namespace
}  // namespace canopy
