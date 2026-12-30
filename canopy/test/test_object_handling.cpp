/**
 * @file test_object_handling.cpp
 * @brief Objects in robots' hands: off the map while held, and the same objects where they are put
 *        down.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <numbers>
#include <string>
#include <vector>

#include "object_scene.hpp"

namespace canopy
{
namespace
{

using Kind = ObjectEvent::Kind;

const std::string kHand = "palm";

/// Two tables 2 m apart, each in a room of its own, and the mug that moves between them.
const Box kHere{ "table", { 0.2, 1.0, 0.0 }, { 1.0, 1.6, 0.75 } };
const Box kThere{ "table", { 2.2, 1.0, 0.0 }, { 3.0, 1.6, 0.75 } };

/// A mug of @p label whose bottom centre stands at (x, y, z).
Box mugAt(double x, double y, double z = 0.75, const std::string& label = "mug")
{
    return { label, { x - 0.05, y - 0.05, z }, { x + 0.05, y + 0.05, z + 0.12 } };
}

/// A camera that has both tables in one frame, from 2.5 m.
struct View
{
    Camera            camera;
    Eigen::Isometry3d pose;

    View()
    {
        camera.pitch = 0.3;
        pose         = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    }

    /// What @p map makes of @p detected before a wall at @p stamp.
    void show(ObjectMap& map, const std::vector<Box>& detected, double stamp) const
    {
        std::vector<Box> scene = detected;
        scene.push_back(kWall);
        fuse(map, render(camera, pose, scene, detected, stamp));
    }
};

std::vector<Kind> kindsOf(const ObjectMap& map, int id)
{
    std::vector<Kind> kinds;
    for (const ObjectEvent& event : map.events())
    {
        if (event.id == id)
        {
            kinds.push_back(event.kind);
        }
    }
    return kinds;
}

int countOf(const ObjectMap& map, const std::string& label)
{
    return static_cast<int>(std::ranges::count_if(map.objects(), [&](const MappedObject& object) {
        return object.label() == label && object.state != ObjectState::kRemoved;
    }));
}

/// A map that knows both tables and the mug on the first, the tables in rooms 1 and 2.
class Handling : public ::testing::Test
{
protected:
    Handling()
    {
        map_.setRoomLookup([](const Eigen::Vector2d& at) {
            return at.x() < 1.6 ? RoomAt{ "R1", 1 } : RoomAt{ "R2", 2 };
        });
        for (const double stamp : { 1.0, 2.0 })
        {
            view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2) }, stamp);
        }
        const MappedObject* known = byLabel(map_, "mug");
        EXPECT_NE(known, nullptr);
        mug_ = known != nullptr ? known->id : 0;
    }

    int pick(double stamp, int id, const std::string& words = "red mug")
    {
        return map_.pickUp({ .id    = id,
                             .words = words,
                             .hand  = kHand,
                             .robot = "robot",
                             .at    = { 0.6, 1.2, 0.95 },
                             .stamp = stamp });
    }

    View      view_;
    ObjectMap map_;
    int       mug_ = 0;
};

TEST_F(Handling, AnObjectCarriedToAnotherRoomIsTheSameOneThere)
{
    ASSERT_EQ(pick(3.0, mug_), mug_);
    EXPECT_EQ(byLabel(map_, "mug"), nullptr);
    ASSERT_EQ(map_.held().size(), 1U);
    EXPECT_EQ(map_.held().front().object.held_by, "robot");
    EXPECT_TRUE(map_.knows(mug_));
    // The table it left shows nothing there: no news of something that is in a hand.
    for (const double stamp : { 4.0, 5.0, 6.0 })
    {
        view_.show(map_, { kHere, kThere }, stamp);
    }

    map_.carry(kHand, { 2.6, 1.3, 1.0 });
    ASSERT_EQ(map_.putDown(kHand, 7.0), mug_);
    EXPECT_TRUE(map_.held().empty());
    const MappedObject* placed = byLabel(map_, "mug");
    ASSERT_NE(placed, nullptr);
    EXPECT_NE(placed->guess(), nullptr);
    EXPECT_NEAR(placed->box_centre.x(), 2.6, 0.04);
    EXPECT_NEAR(placed->z_min, 0.75, 0.05);  // On the table's top, not in the air.
    const MappedObject* table = byLabel(map_, "table");
    ASSERT_NE(table, nullptr);
    EXPECT_NE(placed->support, 0);
    EXPECT_NEAR(placed->existence.probability(7.0), 0.6, 1e-6);

    // The hand was 25 cm off where it stands: the first look gives its exact place.
    view_.show(map_, { kHere, kThere, mugAt(2.4, 1.15) }, 8.0);
    view_.show(map_, { kHere, kThere, mugAt(2.4, 1.15) }, 9.0);
    EXPECT_EQ(countOf(map_, "mug"), 1);
    const MappedObject* seen = byLabel(map_, "mug");
    ASSERT_NE(seen, nullptr);
    EXPECT_EQ(seen->id, mug_);
    EXPECT_EQ(seen->guess(), nullptr);
    EXPECT_NEAR(seen->box_centre.x(), 2.4, 0.05);
    EXPECT_LT(seen->box_size.maxCoeff(), 0.2);  // Its shape, not the guess and the mug together.
    EXPECT_THAT(
        kindsOf(map_, mug_),
        ::testing::ElementsAre(Kind::kAppeared, Kind::kPicked, Kind::kPlaced));
    const ObjectEvent& event = map_.events().back();
    EXPECT_EQ(event.detail, "robot");
    ASSERT_TRUE(event.from.has_value());
    EXPECT_NEAR(event.from->x(), 0.6, 0.1);
}

TEST_F(Handling, OneFirstTakenForSomethingElseThereIsFoundOnceTheDetectorSettles)
{
    pick(3.0, mug_, "");
    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    map_.putDown(kHand, 4.0);
    for (int stamp = 5; stamp < 12; ++stamp)
    {
        view_.show(map_, { kHere, kThere, mugAt(2.4, 1.15, 0.75, stamp < 8 ? "cup" : "mug") }, stamp);
    }
    EXPECT_EQ(countOf(map_, "cup"), 0);
    EXPECT_EQ(countOf(map_, "mug"), 1);
    EXPECT_EQ(byLabel(map_, "mug")->id, mug_);
}

TEST_F(Handling, WhatIsSeenInTheHandIsNotANewObject)
{
    pick(3.0, mug_);
    map_.carry(kHand, { 1.6, 1.0, 1.0 });
    for (const double stamp : { 4.0, 5.0, 6.0 })
    {
        // In the air at the hand, once under another name.
        view_.show(
            map_,
            { kHere, kThere, mugAt(1.6, 1.05, 0.94, stamp < 5.5 ? "mug" : "cup") },
            stamp);
    }
    EXPECT_EQ(countOf(map_, "mug"), 0);
    EXPECT_EQ(countOf(map_, "cup"), 0);
    EXPECT_GE(map_.held().front().object.last_seen, 5.0);
    // Another mug, away from the hand, is one.
    for (const double stamp : { 7.0, 8.0 })
    {
        view_.show(map_, { kHere, kThere, mugAt(2.6, 1.3) }, stamp);
    }
    EXPECT_EQ(countOf(map_, "mug"), 1);
}

TEST_F(Handling, ATasksWordsFindItAgainWhateverAnOperatorCallsIt)
{
    map_.find(mug_)->operator_label = "figurine";
    pick(3.0, mug_, "toy robot");
    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    map_.putDown(kHand, 4.0);
    for (const double stamp : { 5.0, 6.0 })
    {
        view_.show(map_, { kHere, kThere, mugAt(2.4, 1.15, 0.75, "toy robot") }, stamp);
    }
    EXPECT_EQ(countOf(map_, "toy robot"), 0);
    const MappedObject* found = byLabel(map_, "figurine");
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->id, mug_);
    EXPECT_NEAR(found->box_centre.x(), 2.4, 0.05);
}

TEST_F(Handling, AFrameFromBeforeAPickOrAPlaceChangesNothing)
{
    // A slow detector answers for the table as it was.
    pick(3.0, mug_);
    map_.carry(kHand, { 1.6, 0.4, 1.0 });
    view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2) }, 2.5);
    view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2) }, 2.9);
    EXPECT_EQ(countOf(map_, "mug"), 0);

    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    map_.putDown(kHand, 5.0);
    // And for the hand on its way down, and the table before it came.
    const double belief = byLabel(map_, "mug")->existence.probability(5.0);
    view_.show(map_, { kHere, kThere, mugAt(2.5, 1.2, 0.95) }, 4.5);
    view_.show(map_, { kHere, kThere }, 4.7);
    const MappedObject* placed = byLabel(map_, "mug");
    ASSERT_NE(placed, nullptr);
    EXPECT_NE(placed->guess(), nullptr);
    EXPECT_DOUBLE_EQ(placed->existence.probability(5.0), belief);
    EXPECT_EQ(countOf(map_, "mug"), 1);
}

TEST_F(Handling, AnObjectNobodyMappedJoinsTheWorldWhereItIsPutDown)
{
    const int robot_toy = pick(3.0, 0, "toy robot");
    EXPECT_NE(robot_toy, 0);
    EXPECT_NE(robot_toy, mug_);
    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    EXPECT_EQ(map_.putDown(kHand, 4.0), robot_toy);
    const MappedObject* placed = byLabel(map_, "toy robot");
    ASSERT_NE(placed, nullptr);
    EXPECT_TRUE(map_.confirmed(*placed));
    EXPECT_EQ(placed->words, "toy robot");
    EXPECT_NEAR(placed->z_min, 0.75, 0.05);

    const Box standing = mugAt(2.5, 1.2, 0.75, "toy robot");
    view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2), standing }, 5.0);
    const MappedObject* seen = byLabel(map_, "toy robot");
    ASSERT_NE(seen, nullptr);
    EXPECT_EQ(seen->id, robot_toy);
    EXPECT_EQ(seen->guess(), nullptr);
    EXPECT_TRUE(seen->words.empty());
    EXPECT_NEAR(seen->box_centre.x(), 2.5, 0.05);
}

TEST_F(Handling, FingersLevelWithALowObjectStandItOnTheTable)
{
    pick(3.0, mug_);
    // 5 mm above the table, whose top is mapped a little higher.
    const MappedObject* table = byLabel(map_, "table");
    ASSERT_NE(table, nullptr);
    ASSERT_GT(table->top, 0.755);
    map_.carry(kHand, { 2.6, 1.3, 0.755 });
    map_.putDown(kHand, 4.0);
    const MappedObject* placed = std::as_const(map_).find(mug_);
    ASSERT_NE(placed, nullptr);
    EXPECT_NEAR(placed->z_min, 0.75, 0.06);
    EXPECT_NE(placed->support, 0);
    // And under a table it still goes to the floor.
    pick(5.0, mug_);
    map_.carry(kHand, { 2.6, 1.3, 0.4 });
    map_.putDown(kHand, 6.0);
    EXPECT_NEAR(std::as_const(map_).find(mug_)->z_min, 0.0, 0.06);
}

TEST_F(Handling, APalmBesideTheEdgeStandsItOnTheTable)
{
    // The table's front edge is at y = 1.0: the palm is behind the mug it stands on it.
    pick(3.0, mug_);
    map_.carry(kHand, { 2.6, 0.9, 0.85 });
    map_.putDown(kHand, 4.0);
    const MappedObject* placed = std::as_const(map_).find(mug_);
    ASSERT_NE(placed, nullptr);
    EXPECT_NEAR(placed->z_min, 0.75, 0.06);
    EXPECT_NE(placed->support, 0);
    EXPECT_GT(placed->box_centre.y(), 0.95);
}

TEST_F(Handling, OnSomethingNobodyMappedItStaysAtTheHandsHeight)
{
    const double half = 0.5 * std::as_const(map_).find(mug_)->height();
    pick(3.0, mug_);
    map_.carry(kHand, { 1.6, 0.0, 1.1 });
    map_.putDown(kHand, 4.0);
    EXPECT_NEAR(std::as_const(map_).find(mug_)->z_min, 1.1 - half, 0.04);  // A voxel, m.
    // Lost there, it fell.
    pick(5.0, mug_);
    map_.carry(kHand, { 1.6, 0.0, 1.1 });
    map_.lose(kHand, 6.0);
    EXPECT_NEAR(std::as_const(map_).find(mug_)->z_min, 0.0, 0.06);
}

TEST_F(Handling, APlaceTheCameraFindsEmptyIsLookedIntoLikeAnyOther)
{
    pick(3.0, mug_);
    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    map_.putDown(kHand, 4.0);
    // One stop is one look at a place nobody has seen it at.
    for (int stop = 1; stop < 8; ++stop)
    {
        view_.show(map_, { kHere, kThere }, 5.0 * stop);
    }
    EXPECT_EQ(countOf(map_, "mug"), 0);
    const auto kinds = kindsOf(map_, mug_);
    EXPECT_THAT(kinds, ::testing::Contains(Kind::kMissing));
    EXPECT_EQ(kinds.back(), Kind::kRemoved);
}

TEST_F(Handling, OnlyAStillCameraJudgesWhereAHandPutSomething)
{
    pick(3.0, mug_);
    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    map_.putDown(kHand, 4.0);
    // A LiDAR, and a camera passing by, see through the spot the hand gave.
    const std::vector<Box>       scene{ kHere, kThere, kWall };
    std::vector<Eigen::Vector3f> points;
    const Eigen::Vector3d        lidar(1.6, -0.5, 1.2);
    for (int column = 0; column < 120; ++column)
    {
        for (int row = 0; row < 200; ++row)
        {
            const Eigen::Vector3d towards(2.0 + (0.01 * column), 1.3, 0.01 * row);
            const Eigen::Vector3d ray   = (towards - lidar).normalized();
            const double          range = castRay(lidar, ray, scene);
            if (std::isfinite(range))
            {
                points.emplace_back((lidar + (range * ray)).cast<float>());
            }
        }
    }
    ObservationBatch batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
    batch.add(SourceView{
        ScanView{ .source = 0, .stamp = 5.0, .points = points, .origin = lidar.cast<float>() } });
    EXPECT_TRUE(map_.integrate(batch, 5.0).missed.empty());
    fuse(map_, render(view_.camera, view_.pose, scene, { kHere, kThere }, 6.0), FrameMotion::kMoving);
    EXPECT_FALSE(std::as_const(map_).find(mug_)->existence.missedSinceDetected());
    view_.show(map_, { kHere, kThere }, 7.0);
    EXPECT_TRUE(std::as_const(map_).find(mug_)->existence.missedSinceDetected());
}

TEST_F(Handling, OneCameraThatLooksPastWhereAHandPutItTakesNothingAway)
{
    pick(3.0, mug_);
    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    map_.putDown(kHand, 4.0);
    // It came to rest beside the spot the hand gave: one camera sees past that spot and has no mask
    // of it, the next finds it.
    const Box beside = mugAt(2.45, 1.3);
    fuse(
        map_,
        render(view_.camera, view_.pose, { kHere, kThere, beside, kWall }, { kHere, kThere }, 5.0),
        FrameMotion::kStill);
    const MappedObject* mug = std::as_const(map_).find(mug_);
    ASSERT_NE(mug, nullptr);
    EXPECT_TRUE(mug->existence.missedSinceDetected());
    EXPECT_EQ(mug->state, ObjectState::kActive);
    view_.show(map_, { kHere, kThere, beside }, 5.2);
    EXPECT_THAT(
        kindsOf(map_, mug_),
        ::testing::ElementsAre(Kind::kAppeared, Kind::kPicked, Kind::kPlaced));
    EXPECT_NEAR(std::as_const(map_).find(mug_)->box_centre.x(), 2.45, 0.05);
    EXPECT_EQ(countOf(map_, "mug"), 1);
}

TEST_F(Handling, ALostObjectIsStaleUntilItIsFound)
{
    pick(3.0, mug_);
    map_.carry(kHand, { 2.9, 0.6, 0.95 });
    ASSERT_EQ(map_.lose(kHand, 4.0), mug_);
    const MappedObject* lost = std::as_const(map_).find(mug_);
    ASSERT_NE(lost, nullptr);
    EXPECT_EQ(lost->state, ObjectState::kStale);
    EXPECT_TRUE(lost->held_by.empty());
    EXPECT_NEAR(lost->z_min, 0.0, 0.05);  // Beside the table: it fell to the floor.
    for (const double stamp : { 5.0, 6.0 })
    {
        view_.show(map_, { kHere, kThere, mugAt(2.4, 1.2) }, stamp);
    }
    const MappedObject* found = byLabel(map_, "mug");
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->id, mug_);
    EXPECT_EQ(found->state, ObjectState::kActive);
}

TEST_F(Handling, WhatWasInAHandIsNotTakenForAnotherThatWentMissing)
{
    // Somebody takes the mug away. Then a robot brings one that no camera has shown yet.
    for (int stamp = 3; stamp < 13; ++stamp)
    {
        view_.show(map_, { kHere, kThere }, stamp);
    }
    ASSERT_NE(std::as_const(map_).find(mug_)->state, ObjectState::kActive);
    const int brought = pick(30.0, 0, "mug");
    map_.carry(kHand, { 0.8, 1.2, 0.9 });
    map_.putDown(kHand, 40.0);
    for (const double stamp : { 45.0, 50.0, 55.0 })
    {
        view_.show(map_, { kHere, kThere, mugAt(0.8, 1.2) }, stamp);
    }
    const MappedObject* there = std::as_const(map_).find(brought);
    ASSERT_NE(there, nullptr);
    EXPECT_NEAR(there->box_centre.x(), 0.8, 0.05);  // m
    EXPECT_NE(std::as_const(map_).find(mug_)->state, ObjectState::kActive);
}

TEST_F(Handling, AHandHoldsOneObjectAndHandsItOverWhole)
{
    pick(3.0, mug_);
    EXPECT_EQ(map_.putDown("other palm", 3.5), 0);
    // Handed to the other hand: still the one object.
    EXPECT_EQ(
        map_.pickUp({ .id    = mug_,
                      .words = "",
                      .hand  = "other palm",
                      .robot = "robot",
                      .at    = { 1.0, 1.0, 1.0 },
                      .stamp = 4.0 }),
        mug_);
    ASSERT_EQ(map_.held().size(), 1U);
    EXPECT_EQ(map_.held().front().hand, "other palm");
    // A hand reported to take something else has let go of what it had.
    const int second = map_.pickUp({ .id    = 0,
                                     .words = "tea tin",
                                     .hand  = "other palm",
                                     .robot = "robot",
                                     .at    = { 1.0, 1.0, 1.0 },
                                     .stamp = 5.0 });
    ASSERT_EQ(map_.held().size(), 1U);
    EXPECT_EQ(map_.held().front().object.id, second);
    EXPECT_EQ(std::as_const(map_).find(mug_)->state, ObjectState::kStale);
    // The same for a full hand that is handed something, here another robot's.
    const int third = pick(6.0, 0, "cup");
    map_.pickUp({ .id    = third,
                  .words = "",
                  .hand  = "other palm",
                  .robot = "helper",
                  .at    = { 1.0, 1.0, 1.0 },
                  .stamp = 7.0 });
    ASSERT_EQ(map_.held().size(), 1U);
    EXPECT_EQ(map_.held().front().object.id, third);
    EXPECT_EQ(map_.held().front().object.held_by, "helper");
    EXPECT_EQ(std::as_const(map_).find(second)->state, ObjectState::kStale);
}

TEST_F(Handling, ABoxAnOperatorDrewIsNotCarriedAlong)
{
    map_.find(mug_)->box_pinned = true;
    pick(3.0, mug_);
    map_.carry(kHand, { 2.6, 1.3, 0.95 });
    ASSERT_EQ(map_.putDown(kHand, 4.0), mug_);
    const MappedObject* placed = std::as_const(map_).find(mug_);
    ASSERT_NE(placed, nullptr);
    EXPECT_FALSE(placed->box_pinned);
    // All of it stands under the hand, not its box alone.
    const Eigen::Vector2d hand(2.6, 1.3);
    EXPECT_LT((placed->centroid.head<2>() - hand).norm(), 0.05);
    EXPECT_LT((placed->box_centre - hand).norm(), 0.05);
}

TEST_F(Handling, AnotherOfItsKindWhereItIsPutDownStaysAnother)
{
    for (const double stamp : { 2.2, 2.4 })
    {
        view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2), mugAt(2.75, 1.4) }, stamp);
    }
    ASSERT_EQ(countOf(map_, "mug"), 2);
    pick(3.0, mug_);
    map_.carry(kHand, { 2.45, 1.15, 0.95 });
    map_.putDown(kHand, 4.0);
    for (const double stamp : { 5.0, 6.0 })
    {
        view_.show(map_, { kHere, kThere, mugAt(2.4, 1.1), mugAt(2.75, 1.4) }, stamp);
    }
    EXPECT_EQ(countOf(map_, "mug"), 2);
    const MappedObject* carried = std::as_const(map_).find(mug_);
    ASSERT_NE(carried, nullptr);
    EXPECT_NEAR(carried->box_centre.x(), 2.4, 0.06);
}

TEST_F(Handling, ANeighbourTheLookMissesTakesNothingFromTheOnePutDown)
{
    const Box neighbour = mugAt(2.67, 1.2);
    for (const double stamp : { 2.2, 2.4 })
    {
        view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2), neighbour }, stamp);
    }
    ASSERT_EQ(countOf(map_, "mug"), 2);
    pick(3.0, mug_);
    map_.carry(kHand, { 2.45, 1.2, 0.95 });
    map_.putDown(kHand, 4.0);
    // Both stand there; the detector finds the one that has just been put down.
    const Box              stands = mugAt(2.4, 1.2);
    const std::vector<Box> scene{ kHere, kThere, stands, neighbour, kWall };
    for (const double stamp : { 5.0, 6.0 })
    {
        fuse(
            map_,
            render(view_.camera, view_.pose, scene, { kHere, kThere, stands }, stamp),
            FrameMotion::kStill);
    }
    EXPECT_EQ(countOf(map_, "mug"), 2);
    const MappedObject* carried = std::as_const(map_).find(mug_);
    ASSERT_NE(carried, nullptr);
    EXPECT_EQ(carried->guess(), nullptr);
    EXPECT_NEAR(carried->box_centre.x(), 2.4, 0.05);
}

TEST_F(Handling, OnePutDownRightBesideAnotherThatTheLookMissesStaysAnother)
{
    // 4 cm between the two: nearer than two sides of one object may be.
    const Box neighbour = mugAt(2.54, 1.2);
    for (const double stamp : { 2.2, 2.4 })
    {
        view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2), neighbour }, stamp);
    }
    ASSERT_EQ(countOf(map_, "mug"), 2);
    pick(3.0, mug_);
    map_.carry(kHand, { 2.42, 1.2, 0.95 });
    map_.putDown(kHand, 4.0);
    const Box              stands = mugAt(2.4, 1.2);
    const std::vector<Box> scene{ kHere, kThere, stands, neighbour, kWall };
    for (const double stamp : { 5.0, 6.0 })
    {
        fuse(
            map_,
            render(view_.camera, view_.pose, scene, { kHere, kThere, stands }, stamp),
            FrameMotion::kStill);
        map_.mergeDuplicates();
    }
    EXPECT_EQ(countOf(map_, "mug"), 2);
    EXPECT_NEAR(std::as_const(map_).find(mug_)->box_centre.x(), 2.4, 0.06);
}

TEST_F(Handling, WhatStandsWhereItWasPutDownIsItWhateverItIsCalled)
{
    // The map has the thing under a task's words alone, and no detector knows those.
    const int gadget = pick(3.0, 0, "gadget");
    map_.carry(kHand, { 2.5, 1.25, 0.95 });
    map_.putDown(kHand, 4.0);
    for (const double stamp : { 5.0, 6.0 })
    {
        view_.show(map_, { kHere, kThere, mugAt(2.45, 1.2, 0.75, "stapler") }, stamp);
    }
    const MappedObject* seen = std::as_const(map_).find(gadget);
    ASSERT_NE(seen, nullptr);
    EXPECT_EQ(seen->guess(), nullptr);
    EXPECT_NEAR(seen->box_centre.x(), 2.45, 0.05);
    EXPECT_EQ(
        std::ranges::count_if(
            map_.objects(),
            [](const MappedObject& object) { return object.votes.contains("stapler"); }),
        1);
}

TEST_F(Handling, AGuessedPlaceOverANeighbourMakesThemNotOne)
{
    // Another kind by its label, yet so alike that a shared place would make them one.
    const std::vector<float> look{ 1.0F, 0.0F };
    for (const double stamp : { 2.2, 2.4 })
    {
        view_.show(map_, { kHere, kThere, mugAt(0.6, 1.2), mugAt(2.6, 1.2, 0.75, "cup") }, stamp);
    }
    const int cup = byLabel(map_, "cup")->id;
    for (const int id : { mug_, cup })
    {
        map_.find(id)->embedding.assign(look.begin(), look.end());
    }
    pick(3.0, mug_);
    // The hand is 8 cm off where it lets go, over the neighbour.
    map_.carry(kHand, { 2.57, 1.2, 0.95 });
    map_.putDown(kHand, 4.0);
    map_.mergeDuplicates();
    EXPECT_NE(std::as_const(map_).find(mug_), nullptr);
    EXPECT_NE(std::as_const(map_).find(cup), nullptr);
}

/// Cubes of 6 cm, 3 cm apart in a row: nearer each other than two sides of one object may be.
std::vector<Box> cubeRow()
{
    std::vector<Box> row{ kHere };
    for (int cube = 0; cube < 3; ++cube)
    {
        const double x = 0.45 + (0.09 * cube);
        row.push_back({ "cube", { x, 1.1, 0.75 }, { x + 0.06, 1.16, 0.81 } });
    }
    return row;
}

TEST(Neighbours, ARowOfCubesStaysARow)
{
    Camera camera;
    camera.pitch    = 0.6;
    const auto pose = camera.pose(0.6, 0.0, std::numbers::pi / 2.0);
    ObjectMap  map;
    // Past several passes that merge duplicates.
    for (int stamp = 1; stamp < 22; stamp += 3)
    {
        const auto scene = cubeRow();
        fuse(map, render(camera, pose, scene, scene, stamp));
    }
    EXPECT_EQ(countOf(map, "cube"), 3);

    // Each takes its own mask, also where the robot's pose is off by most of the gap between them.
    std::vector<Box> shifted = cubeRow();
    for (Box& box : shifted)
    {
        box.low.x() += 0.05;
        box.high.x() += 0.05;
    }
    for (const double stamp : { 23.0, 24.0 })
    {
        fuse(map, render(camera, pose, shifted, shifted, stamp));
    }
    EXPECT_EQ(countOf(map, "cube"), 3);
    for (const MappedObject& object : map.objects())
    {
        if (object.label() == "cube")
        {
            EXPECT_LE(object.box_size.maxCoeff(), 0.17);  // Its 6 cm and the shift, in voxels.
        }
    }

    // Also once the world is loaded again, before anything has been seen of it.
    ObjectMap loaded;
    loaded.restore(map.objects(), map.nextId());
    loaded.mergeDuplicates();
    EXPECT_EQ(countOf(loaded, "cube"), 3);
}

TEST(Neighbours, ANewOneBesideAKnownOneIsLookedAtAgain)
{
    Camera camera;
    camera.pitch                = 0.6;
    const auto             pose = camera.pose(0.6, 0.0, std::numbers::pi / 2.0);
    const std::vector<Box> row  = cubeRow();
    const std::vector<Box> known(row.begin(), row.begin() + 2);
    ObjectMap              map;
    for (const double stamp : { 1.0, 3.0, 5.0 })
    {
        fuse(map, render(camera, pose, known, known, stamp));
    }
    ASSERT_EQ(countOf(map, "cube"), 1);
    EXPECT_EQ(fuse(map, render(camera, pose, known, known, 7.0)).in_doubt, 0);
    // The other two stand beside it now, the nearest 3 cm away: no pieces of it, as one frame shows
    // them side by side, but glimpses that one more frame can settle.
    EXPECT_EQ(fuse(map, render(camera, pose, row, row, 9.0)).in_doubt, 2);
    EXPECT_EQ(fuse(map, render(camera, pose, row, row, 11.0)).in_doubt, 0);
    EXPECT_EQ(countOf(map, "cube"), 3);
}

TEST(Neighbours, OneMovedIntoARowStaysApartFromIt)
{
    Camera camera;
    camera.pitch                 = 0.6;
    const auto             here  = camera.pose(0.6, 0.0, std::numbers::pi / 2.0);
    const auto             there = camera.pose(2.6, 0.0, std::numbers::pi / 2.0);
    const std::vector<Box> row   = cubeRow();
    const std::vector<Box> known(row.begin(), row.begin() + 2);
    const Box              elsewhere{ "cube", { 2.55, 1.1, 0.75 }, { 2.61, 1.16, 0.81 } };
    ObjectMap              map;
    double                 stamp = 1.0;
    const auto             show  = [&](const auto& pose, const std::vector<Box>& scene) {
        fuse(map, render(camera, pose, scene, scene, stamp));
        stamp += 1.5;
    };
    for (int look = 0; look < 3; ++look)
    {
        show(here, known);
        show(there, { kThere, elsewhere });
    }
    ASSERT_EQ(countOf(map, "cube"), 2);
    const int moved = std::ranges::find_if(map.objects(), [](const MappedObject& object) {
                          return object.label() == "cube" && object.box_centre.x() > 2.0;
                      })->id;
    // It leaves its table for the row.
    for (int look = 0; look < 4; ++look)
    {
        show(there, { kThere });
    }
    const std::vector<Box> joined(row.begin(), row.begin() + 3);
    for (int look = 0; look < 2; ++look)
    {
        show(here, joined);
    }
    // The robot turns away: no more frames, but the passes that merge duplicates go on.
    map.mergeDuplicates();
    EXPECT_EQ(countOf(map, "cube"), 2);
    EXPECT_LT(std::as_const(map).find(moved)->box_centre.x(), 1.5);
}

TEST(Neighbours, TwoPiecesOneMaskCoversAreOneObject)
{
    Camera camera;
    camera.pitch    = 0.6;
    const auto pose = camera.pose(0.6, 0.0, std::numbers::pi / 2.0);
    const Box  left{ "crate", { 0.30, 1.1, 0.0 }, { 0.58, 1.4, 0.4 } };
    const Box  right{ "crate", { 0.62, 1.1, 0.0 }, { 0.90, 1.4, 0.4 } };
    const Box  whole{ "crate", { 0.30, 1.1, 0.0 }, { 0.90, 1.4, 0.4 } };
    ObjectMap  map;
    // Something stands before its middle: the detector gives its two ends.
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { left, right }, { left, right }, stamp));
    }
    EXPECT_EQ(countOf(map, "crate"), 2);
    for (int stamp = 3; stamp < 16; stamp += 2)
    {
        fuse(map, render(camera, pose, { whole }, { whole }, stamp));
    }
    EXPECT_EQ(countOf(map, "crate"), 1);
}

TEST(OwnBody, IsFoundInTheBoxOfADetection)
{
    const std::vector<Eigen::Vector3f> arm{ { 0.3F, 0.2F, 0.9F }, { 0.5F, 0.3F, 1.1F } };
    const std::vector<Eigen::Vector3f> wrist{ { 0.4F, 0.25F, 1.0F } };
    const std::vector<Eigen::Vector3f> near{ { 0.52F, 0.25F, 1.0F } };
    const std::vector<Eigen::Vector3f> away{ { 0.8F, 0.25F, 1.0F } };
    EXPECT_TRUE(holdsAny(arm, wrist, 0.0F));
    EXPECT_TRUE(holdsAny(arm, near, 0.03F));
    EXPECT_FALSE(holdsAny(arm, near, 0.01F));
    EXPECT_FALSE(holdsAny(arm, away, 0.03F));
    EXPECT_FALSE(holdsAny(arm, {}, 0.03F));
    EXPECT_FALSE(holdsAny({}, wrist, 0.03F));
}

}  // namespace
}  // namespace canopy
