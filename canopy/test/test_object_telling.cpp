/**
 * @file test_object_telling.cpp
 * @brief What people say of where things are: weighed against looks, settled by them, kept for what
 *        nobody has mapped.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <numbers>
#include <vector>

#include "object_scene.hpp"

namespace canopy
{
namespace
{

using Why = ExpectedPlace::Why;

/// A table with a mug, seen twice in room R1; R2 starts at x = 6 m.
class Telling : public ::testing::Test
{
protected:
    Telling()
    {
        map_.setRoomLookup([](const Eigen::Vector2d& at) {
            return at.x() < 6.0 ? RoomAt{ "R1", 1 } : RoomAt{ "R2", 2 };
        });
        for (const double stamp : { 1.0, 2.0 })
        {
            fuse(map_, render(camera_, pose_, { kTable, kMug }, { kTable, kMug }, stamp));
        }
        id_ = byLabel(map_, "mug")->id;
    }

    [[nodiscard]] static ExpectedPlace room(const std::string& id, double since)
    {
        ExpectedPlace place;
        place.why    = Why::kTold;
        place.room   = id;
        place.since  = since;
        place.detail = "Ana";
        return place;
    }

    [[nodiscard]] const MappedObject& mug() const { return *map_.find(id_); }

    Camera            camera_;
    Eigen::Isometry3d pose_ = camera_.pose(2.6, 0.6, std::numbers::pi / 2.0);
    ObjectMap         map_;
    int               id_ = 0;
};

TEST_F(Telling, AWordDoubtsWhereItWasSeenAndNamesThePlace)
{
    ASSERT_TRUE(map_.tell(id_, room("R2", 10.0)));
    // Where it was seen stays, in doubt: no look has found it gone.
    EXPECT_EQ(mug().state, ObjectState::kActive);
    EXPECT_NEAR(mug().box_centre.x(), 2.54, 0.05);
    EXPECT_LE(mug().existence.probability(10.0), map_.params().expectation.doubted);
    EXPECT_FALSE(mug().existence.missedSinceDetected());
    const auto likely = likelyPlaces(
        mug().expected,
        mug().box(),
        mug().existence.probability(10.0),
        10.0,
        map_.params().expectation);
    ASSERT_EQ(likely.size(), 1U);
    EXPECT_GT(likely[0].share, 0.6);
    const auto events = map_.takeStepEvents();
    EXPECT_EQ(events.back().kind, ObjectEvent::Kind::kTold);
    EXPECT_EQ(events.back().detail, "Ana");
}

TEST_F(Telling, AWordThatItIsWhereTheMapHasItChangesNothing)
{
    const double before = mug().existence.probability(10.0);
    EXPECT_FALSE(map_.tell(id_, room("R1", 10.0)));
    ExpectedPlace on_table;
    on_table.why     = Why::kTold;
    on_table.support = byLabel(map_, "table")->id;
    on_table.since   = 10.0;
    EXPECT_FALSE(map_.tell(id_, on_table));
    EXPECT_TRUE(mug().expected.empty());
    EXPECT_DOUBLE_EQ(mug().existence.probability(10.0), before);
    EXPECT_FALSE(map_.tell(999, room("R2", 10.0)));
}

TEST_F(Telling, ALookAtItSettlesTheWordAndALateFrameDoesNot)
{
    ASSERT_TRUE(map_.tell(id_, room("R2", 10.0)));
    // A mask of a frame taken before the word was said comes in late.
    fuse(map_, render(camera_, pose_, { kTable, kMug }, { kTable, kMug }, 9.0));
    EXPECT_EQ(mug().expected.size(), 1U);
    fuse(map_, render(camera_, pose_, { kTable, kMug }, { kTable, kMug }, 11.0));
    EXPECT_TRUE(mug().expected.empty());
    EXPECT_GT(mug().existence.probability(11.0), 0.5);
}

TEST_F(Telling, OneFoundWhereItWasSaidToBeKeepsItsId)
{
    ASSERT_TRUE(map_.tell(id_, room("R2", 10.0)));
    // Nobody has looked at its old place since.
    const Box  counter{ "counter", { 7.4, 1.0, 0.0 }, { 8.6, 1.6, 0.9 } };
    const Box  there{ "mug", { 7.9, 1.2, 0.9 }, { 8.0, 1.3, 1.02 } };
    const auto next_room = camera_.pose(8.0, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 20.0, 21.0 })
    {
        fuse(map_, render(camera_, next_room, { counter, there }, { counter, there }, stamp));
    }
    EXPECT_NEAR(mug().box_centre.x(), 7.95, 0.05);
    ASSERT_EQ(mug().expected.size(), 1U);
    EXPECT_EQ(mug().expected[0].why, Why::kStoodHere);
    EXPECT_NEAR(mug().expected[0].box.centre.x(), 2.54, 0.05);
}

TEST_F(Telling, TheLastWordCounts)
{
    ASSERT_TRUE(map_.tell(id_, room("R2", 10.0)));
    ASSERT_TRUE(map_.tell(id_, room("R3", 20.0)));
    ASSERT_EQ(mug().expected.size(), 1U);
    EXPECT_EQ(mug().expected[0].room, "R3");
}

TEST_F(Telling, ARoomSearchedInVainIsEmptyForWhatWasSaidBeforeTheSearch)
{
    ASSERT_TRUE(map_.tell(id_, room("R2", 10.0)));
    map_.foundNoneIn("R2", std::vector<int>{ id_ }, "mug", 5.0, 30.0);  // Began before the word.
    EXPECT_LT(mug().expected[0].last_empty, 0.0);
    map_.foundNoneIn("R3", std::vector<int>{ id_ }, "mug", 15.0, 30.0);
    EXPECT_LT(mug().expected[0].last_empty, 0.0);
    map_.foundNoneIn("R2", std::vector<int>{ id_ }, "mug", 15.0, 30.0);
    EXPECT_DOUBLE_EQ(mug().expected[0].last_empty, 30.0);
}

TEST_F(Telling, AThingNobodyMappedIsKeptUntilOneAppears)
{
    map_.tell("Book", room("R1", 10.0));
    map_.tell("keys", room("R2", 10.0));
    map_.tell("keys", room("R1", 12.0));
    ASSERT_EQ(map_.told().size(), 2U);
    ASSERT_EQ(map_.told()[1].places.size(), 1U);
    EXPECT_EQ(map_.told()[1].places[0].room, "R1");
    // Pictures show some at two more places.
    for (const double x : { 1.0, 3.0 })
    {
        ExpectedPlace shown;
        shown.why        = Why::kSeenThen;
        shown.box.centre = { x, 2.0 };
        shown.since      = 5.0;
        map_.tell("Keys", shown);
    }
    EXPECT_EQ(map_.told()[1].places.size(), 3U);
    const Box book{ "book", { 2.8, 1.2, 0.75 }, { 3.0, 1.35, 0.81 } };
    for (const double stamp : { 20.0, 21.0 })
    {
        fuse(map_, render(camera_, pose_, { kTable, kMug, book }, { kTable, kMug, book }, stamp));
    }
    ASSERT_EQ(map_.told().size(), 1U);
    EXPECT_EQ(map_.told()[0].words, "keys");
    map_.forgetTold("KEYS", 20.0);
    EXPECT_TRUE(map_.told().empty());
}

TEST_F(Telling, AWordOfAnotherOutlivesAFindOfTheFirst)
{
    map_.tell("mug", room("R2", 10.0));
    ExpectedPlace shown;
    shown.why        = Why::kSeenThen;
    shown.box.centre = { 1.0, 2.0 };
    shown.since      = 5.0;
    map_.tell("mug", shown);
    // A search finds the one that stood on the table before the word was said: what a picture shows
    // may be that one.
    map_.forgetTold("mug", mug().first_seen);
    ASSERT_EQ(map_.told().size(), 1U);
    ASSERT_EQ(map_.told()[0].places.size(), 1U);
    EXPECT_EQ(map_.told()[0].places[0].room, "R2");

    const Box  counter{ "counter", { 7.4, 1.0, 0.0 }, { 8.6, 1.6, 0.9 } };
    const Box  other{ "mug", { 7.9, 1.2, 0.9 }, { 8.0, 1.3, 1.02 } };
    const auto next_room = camera_.pose(8.0, 0.6, std::numbers::pi / 2.0);
    for (const double stamp : { 20.0, 21.0 })
    {
        fuse(map_, render(camera_, next_room, { counter, other }, { counter, other }, stamp));
    }
    EXPECT_TRUE(map_.told().empty());
}

}  // namespace
}  // namespace canopy
