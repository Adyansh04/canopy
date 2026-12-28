/**
 * @file test_ride_along.cpp
 * @brief What stood on a table that was moved, and where things are looked for that stood
 *        elsewhere before.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

#include "object_scene.hpp"

namespace canopy
{
namespace
{

using Kind = ObjectEvent::Kind;
using Why  = ExpectedPlace::Why;

/// A camera that has a whole table 2 m ahead in the picture, its far edge too.
Camera pitched()
{
    Camera camera;
    camera.pitch = 0.45;
    return camera;
}

/// A box of the same size @p by metres off.
Box shifted(Box box, const Eigen::Vector3d& by)
{
    box.low += by;
    box.high += by;
    return box;
}

/// A 1.2 x 0.6 m table with two mugs 0.5 m apart, watched where it stands and where it is moved to.
class RideAlong : public ::testing::Test
{
protected:
    void SetUp() override
    {
        map_.setRoomLookup([](const Eigen::Vector2d& at) {
            return at.x() < 6.0 ? RoomAt{ "R1", 1 } : RoomAt{ "R2", 2 };
        });
        for (const double stamp : { 1.0, 2.0 })
        {
            see(here_, { table_, left_, right_ }, { table_, left_, right_ }, stamp);
        }
        table_id_ = idAt(table_);
        left_id_  = idAt(left_);
        right_id_ = idAt(right_);
        EXPECT_NE(table_id_, 0);
        EXPECT_NE(left_id_, 0);
        EXPECT_NE(right_id_, 0);
        EXPECT_NE(left_id_, right_id_);
    }

    void
    see(const Eigen::Isometry3d& from, const std::vector<Box>& scene,
        const std::vector<Box>& detected, double stamp)
    {
        const FusionOutcome outcome = fuse(map_, render(camera_, from, scene, detected, stamp));
        events_.insert(events_.end(), outcome.events.begin(), outcome.events.end());
    }

    /// The live object of @p box's label whose centre is within @p off_m of the box's, or 0.
    [[nodiscard]] int idAt(const Box& box, double off_m = 0.12) const
    {
        const Eigen::Vector2d centre = 0.5 * (box.low + box.high).head<2>();
        for (const MappedObject& object : map_.objects())
        {
            if (object.label() == box.label && object.state == ObjectState::kActive &&
                (object.box_centre - centre).norm() < off_m)
            {
                return object.id;
            }
        }
        return 0;
    }

    [[nodiscard]] const MappedObject& object(int id) const { return *map_.find(id); }

    [[nodiscard]] std::vector<Kind> kindsOf(int id) const
    {
        std::vector<Kind> kinds;
        for (const ObjectEvent& event : events_)
        {
            if (event.id == id)
            {
                kinds.push_back(event.kind);
            }
        }
        return kinds;
    }

    /// The table's old place, looked at after it went.
    void findOldPlaceEmpty(const std::vector<Box>& scene, double stamp)
    {
        for (int look = 0; look < 3; ++look)
        {
            see(here_, scene, {}, stamp + (1.1 * look));
        }
    }

    Camera                   camera_ = pitched();
    Eigen::Isometry3d        here_   = camera_.pose(1.0, -1.2, std::numbers::pi / 2.0);
    Eigen::Isometry3d        there_  = camera_.pose(4.0, -1.2, std::numbers::pi / 2.0);
    Box                      table_{ "table", { 0.4, 1.0, 0.0 }, { 1.6, 1.6, 0.75 } };
    Box                      left_{ "mug", { 0.7, 1.2, 0.75 }, { 0.8, 1.3, 0.87 } };
    Box                      right_{ "mug", { 1.2, 1.2, 0.75 }, { 1.3, 1.3, 0.87 } };
    const Eigen::Vector3d    moved_{ 3.0, 0.0, 0.0 };
    ObjectMap                map_;
    std::vector<ObjectEvent> events_;
    int                      table_id_ = 0;
    int                      left_id_  = 0;
    int                      right_id_ = 0;
};

TEST_F(RideAlong, WhatStoodOnAMovedTableIsTakenToBeAtItsPlaceOnIt)
{
    const Box table = shifted(table_, moved_);
    const Box left  = shifted(left_, moved_);
    const Box right = shifted(right_, moved_);
    // Only the table is recognised at its new place.
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table, left, right }, { table }, stamp);
    }
    findOldPlaceEmpty({ table, left, right }, 70.0);

    EXPECT_EQ(idAt(table), table_id_);
    EXPECT_EQ(idAt(left), left_id_);
    EXPECT_EQ(idAt(right), right_id_);
    const MappedObject& mug = object(left_id_);
    ASSERT_NE(mug.guess(), nullptr);
    EXPECT_EQ(mug.guess()->why, Why::kRodeAlong);
    EXPECT_EQ(mug.guess()->support, table_id_);
    EXPECT_NEAR(mug.guess()->box.centre.x(), 3.75, 0.1);
    EXPECT_EQ(mug.support, table_id_);
    EXPECT_NEAR(mug.z_min, 0.75, 0.06);
    // Reckoned, not seen: believed less than what a camera has shown, and as old as its sighting.
    EXPECT_NEAR(mug.existence.probability(73.0), map_.params().expectation.belief, 0.01);
    EXPECT_DOUBLE_EQ(mug.last_seen, 2.0);
    EXPECT_THAT(kindsOf(left_id_), ::testing::Contains(Kind::kRodeAlong));
    EXPECT_THAT(kindsOf(left_id_), ::testing::Not(::testing::Contains(Kind::kMissing)));
    const auto rode = std::ranges::find_if(events_, [&](const ObjectEvent& event) {
        return event.id == left_id_ && event.kind == Kind::kRodeAlong;
    });
    EXPECT_EQ(rode->other, table_id_);
    ASSERT_TRUE(rode->from.has_value());
    EXPECT_NEAR(rode->from->x(), 0.75, 0.1);
}

TEST_F(RideAlong, SeenThereEachMugKeepsItsOwnId)
{
    const Box table = shifted(table_, moved_);
    const Box left  = shifted(left_, moved_);
    const Box right = shifted(right_, moved_);
    // Recognised at once, before anyone looks at the old place. The nearest new mug to the right
    // one's old place is the left one: only the table tells them apart.
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table, left, right }, { table, left, right }, stamp);
    }
    findOldPlaceEmpty({ table, left, right }, 70.0);
    EXPECT_EQ(idAt(table), table_id_);
    EXPECT_EQ(idAt(left), left_id_);
    EXPECT_EQ(idAt(right), right_id_);
    EXPECT_EQ(object(left_id_).guess(), nullptr);
    EXPECT_EQ(countActive(map_), 3);
    EXPECT_GT(object(left_id_).existence.probability(73.0), 0.9);
}

TEST_F(RideAlong, AMugSeenThereLaterIsTheOneThatRodeAlong)
{
    const Box table = shifted(table_, moved_);
    const Box left  = shifted(left_, moved_);
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table, left }, { table }, stamp);
    }
    findOldPlaceEmpty({ table, left }, 70.0);
    ASSERT_NE(object(left_id_).guess(), nullptr);
    // A hand's width off where the table took it.
    const Box found = shifted(left, { 0.12, 0.05, 0.0 });
    see(there_, { table, found }, { table, found }, 100.0);
    EXPECT_EQ(object(left_id_).guess(), nullptr);
    EXPECT_NEAR(object(left_id_).box_centre.x(), 3.87, 0.05);
    EXPECT_DOUBLE_EQ(object(left_id_).last_seen, 100.0);
}

TEST_F(RideAlong, OneSightingBeforeTheTableIsKnownAgainIsEnough)
{
    const Box table = shifted(table_, moved_);
    const Box left  = shifted(left_, moved_);
    see(there_, { table, left }, { table, left }, 60.0);
    // Never again: other things hide it from every other stand.
    see(there_, { table, left }, { table }, 61.0);
    findOldPlaceEmpty({ table, left }, 70.0);
    EXPECT_EQ(idAt(table), table_id_);
    EXPECT_EQ(idAt(left), left_id_);
    EXPECT_EQ(object(left_id_).guess(), nullptr);
    EXPECT_DOUBLE_EQ(object(left_id_).last_seen, 60.0);
}

TEST_F(RideAlong, FollowsATableThatWasSeenOnlyInPartAtFirst)
{
    const Box table = shifted(table_, moved_);
    const Box left  = shifted(left_, moved_);
    Box       part  = table;
    part.high.x()   = 0.5 * (table.low.x() + table.high.x());
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table, left }, { part }, stamp);
    }
    findOldPlaceEmpty({ table, left }, 70.0);
    ASSERT_NE(object(left_id_).guess(), nullptr);
    EXPECT_GT(std::abs(object(left_id_).box_centre.x() - 3.75), 0.2);
    see(there_, { table, left }, { table }, 80.0);
    ASSERT_NE(object(left_id_).guess(), nullptr);
    EXPECT_NEAR(object(left_id_).box_centre.x(), 3.75, 0.1);
    EXPECT_NEAR(object(left_id_).guess()->box.centre.x(), 3.75, 0.1);
}

TEST_F(RideAlong, WhatWasTakenOffBeforeTheMoveIsNotInvented)
{
    // Somebody takes the left mug while the table still stands there.
    for (const double stamp : { 10.0, 11.1, 12.2 })
    {
        see(here_, { table_, right_ }, { table_, right_ }, stamp);
    }
    const Box table = shifted(table_, moved_);
    const Box right = shifted(right_, moved_);
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table, right }, { table }, stamp);
    }
    findOldPlaceEmpty({ table, right }, 70.0);
    EXPECT_EQ(idAt(table), table_id_);
    EXPECT_NE(object(right_id_).guess(), nullptr);
    EXPECT_EQ(object(left_id_).guess(), nullptr);
    EXPECT_NEAR(object(left_id_).box_centre.x(), 0.75, 0.1);
    EXPECT_THAT(kindsOf(left_id_), ::testing::Not(::testing::Contains(Kind::kRodeAlong)));
}

TEST_F(RideAlong, WhatIsStillSeenAtTheOldPlaceDidNotRideAlong)
{
    const Box table = shifted(table_, moved_);
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table }, { table }, stamp);
    }
    // The table went; the left mug now stands on a crate where it was.
    const Box crate{ "crate", { 0.6, 1.1, 0.0 }, { 0.9, 1.4, 0.75 } };
    for (const double stamp : { 70.0, 71.1, 72.2 })
    {
        see(here_, { crate, left_ }, { crate, left_ }, stamp);
    }
    EXPECT_EQ(idAt(table), table_id_);
    EXPECT_EQ(idAt(left_), left_id_);
    EXPECT_EQ(object(left_id_).guess(), nullptr);
    EXPECT_NE(object(right_id_).guess(), nullptr);
}

TEST_F(RideAlong, AWrongGuessGoesAwayAfterLooks)
{
    const Box table = shifted(table_, moved_);
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table }, { table }, stamp);
    }
    findOldPlaceEmpty({ table }, 70.0);
    ASSERT_NE(object(left_id_).guess(), nullptr);
    // The table is bare. The frames of one stop are one look at a guess.
    see(there_, { table }, { table }, 80.0);
    see(there_, { table }, { table }, 81.1);
    EXPECT_EQ(object(left_id_).state, ObjectState::kActive);
    for (const double stamp : { 85.1, 90.2 })
    {
        see(there_, { table }, { table }, stamp);
    }
    EXPECT_NE(object(left_id_).state, ObjectState::kActive);
    EXPECT_NE(object(right_id_).state, ObjectState::kActive);
    EXPECT_THAT(kindsOf(left_id_), ::testing::Contains(Kind::kMissing));
}

TEST_F(RideAlong, WhatIsSeenOnItTellsWhichWayRoundTheTableWasPutDown)
{
    // Carried 3 m and turned half round: the left mug is now on the right.
    const Box table = shifted(table_, moved_);
    const Box book{ "book", { 0.7, 1.4, 0.75 }, { 0.9, 1.55, 0.79 } };
    for (const double stamp : { 3.0, 4.0 })
    {
        see(here_, { table_, left_, right_, book }, { table_, left_, right_, book }, stamp);
    }
    const int book_id = idAt(book);
    ASSERT_NE(book_id, 0);
    const auto turned = [&](const Box& box) {
        const Eigen::Vector3d about(2.0 * 2.5, 2.0 * 1.3, 0.0);
        Box                   round = box;
        round.low.head<2>()         = about.head<2>() - box.high.head<2>();
        round.high.head<2>()        = about.head<2>() - box.low.head<2>();
        return round;
    };
    ASSERT_NEAR(turned(table_).low.x(), table.low.x(), 1e-9);
    const Box left  = turned(left_);
    const Box right = turned(right_);
    // The book is seen, the mugs only later.
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table, left, right, turned(book) }, { table, turned(book) }, stamp);
    }
    findOldPlaceEmpty({ table, left, right, turned(book) }, 70.0);
    EXPECT_EQ(idAt(turned(book)), book_id);
    // The table's far edge was out of sight: it was turned about a point a little off its middle.
    EXPECT_EQ(idAt(left, 0.2), left_id_);
    EXPECT_EQ(idAt(right, 0.2), right_id_);
}

TEST_F(RideAlong, ATableTurnedAQuarterTurnsWhatStandsOnIt)
{
    // Its long side runs along y now.
    const Box table{ "table", { 3.7, 0.9, 0.0 }, { 4.3, 2.1, 0.75 } };
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table }, { table }, stamp);
    }
    findOldPlaceEmpty({ table }, 70.0);
    ASSERT_NE(object(left_id_).guess(), nullptr);
    const Eigen::Vector2d left  = object(left_id_).box_centre;
    const Eigen::Vector2d right = object(right_id_).box_centre;
    EXPECT_NEAR((left - right).norm(), 0.5, 0.06);
    EXPECT_NEAR(std::abs(left.y() - right.y()), 0.5, 0.06);
    EXPECT_NEAR(left.x(), 4.0, 0.12);
}

TEST_F(RideAlong, AThingBroughtBackIsFoundWhereItStoodBefore)
{
    // The left mug goes to a counter in the next room, two hours later.
    const Eigen::Isometry3d next_room = camera_.pose(8.0, -1.2, std::numbers::pi / 2.0);
    const Box               counter{ "counter", { 7.4, 1.0, 0.0 }, { 8.6, 1.6, 0.9 } };
    const Box               there{ "mug", { 7.9, 1.2, 0.9 }, { 8.0, 1.3, 1.02 } };
    for (const double stamp : { 10.0, 11.1, 12.2 })
    {
        see(here_, { table_, right_ }, { table_, right_ }, stamp);
    }
    // Nothing links it there but a hand: a robot carried it.
    map_.pickUp({ .id    = left_id_,
                  .words = "mug",
                  .hand  = "hand",
                  .robot = "robot",
                  .at    = { 0.75, 1.25, 0.8 },
                  .stamp = 13.0 });
    map_.carry("hand", { 7.95, 1.25, 1.0 });
    map_.putDown("hand", 20.0);
    for (const double stamp : { 30.0, 31.0 })
    {
        see(next_room, { counter, there }, { counter, there }, stamp);
    }
    ASSERT_EQ(idAt(there), left_id_);
    const auto& places = object(left_id_).expected;
    ASSERT_EQ(places.size(), 1U);
    EXPECT_EQ(places[0].why, Why::kStoodHere);
    EXPECT_EQ(places[0].support, table_id_);
    EXPECT_NEAR(places[0].box.centre.x(), 0.75, 0.05);

    // A day later it is gone from there, the wall behind showing, and back on its table: another
    // room, far past relink_s.
    constexpr double kDay = 86400.0;
    for (const double look : { 0.0, 1.1, 2.2 })
    {
        see(next_room, { counter, kWall }, { counter }, kDay + look);
    }
    ASSERT_NE(object(left_id_).state, ObjectState::kActive);
    for (const double look : { 9000.0, 9001.0 })
    {
        see(here_, { table_, left_, right_ }, { table_, left_, right_ }, kDay + look);
    }
    EXPECT_EQ(idAt(left_), left_id_);
    EXPECT_EQ(idAt(right_), right_id_);
}

TEST_F(RideAlong, AStillLookFindsAPlaceItStoodAtBeforeEmptyAndAMovingOneTellsNothing)
{
    map_.pickUp({ .id    = left_id_,
                  .words = "mug",
                  .hand  = "hand",
                  .robot = "robot",
                  .at    = { 0.75, 1.25, 0.8 },
                  .stamp = 5.0 });
    map_.carry("hand", { 7.95, 1.25, 1.0 });
    map_.putDown("hand", 6.0);
    const auto stood = [&] {
        return *std::ranges::find(object(left_id_).expected, Why::kStoodHere, &ExpectedPlace::why);
    };
    fuse(
        map_,
        render(camera_, here_, { table_, right_ }, { table_, right_ }, 7.0),
        FrameMotion::kMoving);
    EXPECT_LT(stood().last_empty, 0.0);
    see(here_, { table_, right_ }, { table_, right_ }, 8.0);
    EXPECT_DOUBLE_EQ(stood().last_empty, 8.0);
    // Something in front of it: the look tells nothing of the place.
    const Box screen{ "screen", { 0.2, 0.0, 0.0 }, { 1.8, 0.05, 1.5 } };
    see(here_, { table_, right_, screen }, { screen }, 20.0);
    EXPECT_DOUBLE_EQ(stood().last_empty, 8.0);
}

TEST_F(RideAlong, APlaceOnATableMovesWithTheTable)
{
    map_.pickUp({ .id    = left_id_,
                  .words = "mug",
                  .hand  = "hand",
                  .robot = "robot",
                  .at    = { 0.75, 1.25, 0.8 },
                  .stamp = 5.0 });
    const Box table = shifted(table_, moved_);
    const Box right = shifted(right_, moved_);
    for (const double stamp : { 60.0, 61.0 })
    {
        see(there_, { table, right }, { table, right }, stamp);
    }
    findOldPlaceEmpty({ table, right }, 70.0);
    ASSERT_EQ(idAt(table), table_id_);
    ASSERT_EQ(map_.held().size(), 1U);
    const auto& places = map_.held()[0].object.expected;
    ASSERT_EQ(places.size(), 1U);
    EXPECT_NEAR(places[0].box.centre.x(), 3.75, 0.1);
}

}  // namespace
}  // namespace canopy
