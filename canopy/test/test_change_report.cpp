/**
 * @file test_change_report.cpp
 * @brief What is told of a building that changed while nobody looked: moved, gone, swapped, new, or
 *        out of sight, and what a person's word makes of it.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <numbers>
#include <utility>
#include <vector>

#include "canopy/query/change_report.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

using Kind   = Change::Kind;
using Unseen = Change::Unseen;

/// A table with a mug, a crate and a basket of one size, seen three times by second 3.
class Changes : public ::testing::Test
{
protected:
    void SetUp() override
    {
        camera_.pitch = 0.45;
        for (const double stamp : { 1.0, 2.0, 3.0 })
        {
            see(all_, all_, stamp);
        }
        mug_id_    = idAt(mug_);
        crate_id_  = idAt(crate_);
        basket_id_ = idAt(basket_);
        EXPECT_NE(mug_id_, 0);
        EXPECT_NE(crate_id_, 0);
        EXPECT_NE(basket_id_, 0);
    }

    /// One still frame, with a wall behind it all so that every ray has depth.
    void see(std::vector<Box> scene, const std::vector<Box>& detected, double stamp)
    {
        scene.push_back(kWall);
        fuse(map_, render(camera_, pose_, scene, detected, stamp));
    }

    /// The same, @p looks times from @p stamp on.
    void
    look(const std::vector<Box>& scene, const std::vector<Box>& detected, double stamp, int looks)
    {
        for (int n = 0; n < looks; ++n)
        {
            see(scene, detected, stamp + (1.1 * n));
        }
    }

    [[nodiscard]] int idAt(const Box& box) const
    {
        const Eigen::Vector2d centre = 0.5 * (box.low + box.high).head<2>();
        const auto found = std::ranges::find_if(map_.objects(), [&](const MappedObject& object) {
            return object.label() == box.label && object.state == ObjectState::kActive &&
                   (object.box_centre - centre).norm() < 0.15;
        });
        return found == map_.objects().end() ? 0 : found->id;
    }

    [[nodiscard]] const MappedObject& object(int id) const { return *map_.find(id); }

    /// The changes since second 5, as of @p now.
    std::vector<Change> since5(double now)
    {
        static const GridGeometry geometry;
        static const cv::Mat      none;
        static const CoverageMap  coverage;
        static const RoomModel    rooms;
        static const auto         fitted  = std::make_shared<const FittedBoxes>();
        static const auto         passers = std::make_shared<const std::vector<Passer>>();
        world_                            = builder_.build({ .geometry = &geometry,
                                                             .cells    = &none,
                                                             .plan     = &none,
                                                             .coverage = &coverage,
                                                             .rooms    = &rooms,
                                                             .fitted   = &fitted,
                                                             .objects  = &map_,
                                                             .passers  = &passers });
        return changesSince(*world_, 5.0, now);
    }

    /// The only change since second 5 among those of object @p id; none is a failure.
    Change changeOf(int id, double now)
    {
        const std::vector<Change> changes = since5(now);
        const auto                found = std::ranges::find_if(changes, [&](const Change& change) {
            return change.object->id == id;
        });
        EXPECT_NE(found, changes.end()) << "no change of O" << id;
        return found == changes.end() ? Change{} : *found;
    }

    Camera            camera_;
    Eigen::Isometry3d pose_   = Camera{ .pitch = 0.45 }.pose(2.4, -1.5, std::numbers::pi / 2.0);
    Box               mug_    = kMug;
    Box               crate_  = { "crate", { 0.6, 1.2, 0.0 }, { 1.0, 1.6, 0.4 }, 1 };
    Box               basket_ = { "basket", { 3.8, 1.2, 0.0 }, { 4.2, 1.6, 0.4 }, 7 };
    std::vector<Box>  all_    = { kTable, mug_, crate_, basket_ };
    ObjectMap         map_;
    int               mug_id_    = 0;
    int               crate_id_  = 0;
    int               basket_id_ = 0;
    SnapshotBuilder   builder_;
    std::shared_ptr<const WorldSnapshot> world_;
};

TEST_F(Changes, NothingHasWhereAllIsSeenAgain)
{
    look(all_, all_, 10.0, 2);
    EXPECT_THAT(since5(12.0), ::testing::IsEmpty());
}

TEST_F(Changes, OneSeenElsewhereHasMoved)
{
    const Box there = shifted(crate_, { 0.3, -1.2, 0.0 });
    look({ kTable, mug_, basket_, there }, { kTable, mug_, basket_, there }, 10.0, 4);
    ASSERT_EQ(idAt(there), crate_id_);
    const std::vector<Change> changes = since5(14.0);
    ASSERT_EQ(changes.size(), 1U);
    EXPECT_EQ(changes[0].kind, Kind::kMoved);
    EXPECT_EQ(changes[0].object->id, crate_id_);
    EXPECT_NEAR(changes[0].before.box.centre.x(), 0.8, 0.1);
    EXPECT_NEAR(changes[0].after.box.centre.x(), 1.1, 0.1);
    EXPECT_NEAR(changes[0].seen_before, 3.0, 1e-6);
    // Brought back, it is where it was.
    look(all_, all_, 20.0, 4);
    ASSERT_EQ(idAt(crate_), crate_id_);
    EXPECT_THAT(since5(24.0), ::testing::IsEmpty());
}

TEST_F(Changes, AFewLooksPastWhatWasJustSeenAreTooLittleToCallItGone)
{
    const std::vector<Box> rest{ kTable, mug_, basket_ };
    look(rest, rest, 10.0, 2);
    const Change doubt = changeOf(crate_id_, 12.0);
    EXPECT_EQ(doubt.kind, Kind::kUnseen);
    EXPECT_EQ(doubt.why, Unseen::kUnsure);
    look(rest, rest, 12.2, 4);
    const Change gone = changeOf(crate_id_, 17.0);
    EXPECT_EQ(gone.kind, Kind::kMissing);
    EXPECT_GT(gone.belief, 0.5);
    EXPECT_NEAR(gone.stamp, 10.0, 1e-6);
}

TEST_F(Changes, OneLookSettlesItForWhatNobodyHasSeenForDays)
{
    constexpr double       kDays = 10.0 * 86400.0;
    const std::vector<Box> rest{ kTable, mug_, basket_ };
    look(rest, rest, kDays, 2);
    EXPECT_EQ(changeOf(crate_id_, kDays + 2.0).kind, Kind::kMissing);
}

TEST_F(Changes, TwoOfOneSizeSwappedKeepTheirIds)
{
    Box crate    = basket_;
    crate.label  = "crate";
    crate.hue    = crate_.hue;
    Box basket   = crate_;
    basket.label = "basket";
    basket.hue   = basket_.hue;
    const std::vector<Box> swapped{ kTable, mug_, crate, basket };
    look(swapped, swapped, 10.0, 5);
    EXPECT_EQ(idAt(crate), crate_id_);
    EXPECT_EQ(idAt(basket), basket_id_);
    const std::vector<Change> changes = since5(15.0);
    ASSERT_EQ(changes.size(), 2U);
    EXPECT_EQ(changes[0].kind, Kind::kMoved);
    EXPECT_EQ(changes[1].kind, Kind::kMoved);
}

TEST_F(Changes, AnotherThingOfItsSizeInItsPlaceReplacesIt)
{
    const Box              speaker{ "speaker", crate_.low, crate_.high, 4 };
    const std::vector<Box> scene{ kTable, mug_, basket_, speaker };
    look(scene, scene, 10.0, 6);
    ASSERT_NE(idAt(speaker), 0);
    EXPECT_NE(idAt(speaker), crate_id_);
    const Change change = changeOf(crate_id_, 15.0);
    EXPECT_EQ(change.kind, Kind::kReplaced);
    EXPECT_EQ(change.other, idAt(speaker));
    EXPECT_EQ(changeOf(idAt(speaker), 15.0).kind, Kind::kNew);
}

TEST_F(Changes, AnotherNameAloneIsNoOtherThing)
{
    Box renamed   = crate_;
    renamed.label = "chest";
    const std::vector<Box> scene{ kTable, mug_, basket_, renamed };
    look(scene, scene, 10.0, 3);
    EXPECT_EQ(object(crate_id_).state, ObjectState::kActive);
    EXPECT_THAT(since5(13.0), ::testing::IsEmpty());
}

TEST_F(Changes, ABiggerThingInItsPlaceCrowdsItOut)
{
    const Box              fridge{ "fridge", { 0.4, 1.0, 0.0 }, { 1.2, 1.8, 1.5 }, 4 };
    const std::vector<Box> scene{ kTable, mug_, basket_, fridge };
    look(scene, scene, 10.0, 4);
    const Change change = changeOf(crate_id_, 15.0);
    EXPECT_EQ(change.kind, Kind::kReplaced);
    EXPECT_EQ(change.other, idAt(fridge));
}

TEST_F(Changes, WhatIsHiddenIsNotGone)
{
    // Between the camera and the crate, whether or not that is still there.
    const Box              screen{ "screen", { 0.6, 0.3, 0.0 }, { 1.7, 0.35, 1.5 } };
    const std::vector<Box> scene{ kTable, mug_, basket_, screen };
    look(scene, scene, 10.0, 4);
    EXPECT_EQ(object(crate_id_).state, ObjectState::kActive);
    EXPECT_GT(object(crate_id_).look.hidden, 0.5F);
    const Change change = changeOf(crate_id_, 15.0);
    EXPECT_EQ(change.kind, Kind::kUnseen);
    EXPECT_EQ(change.why, Unseen::kHidden);
    EXPECT_EQ(change.other, idAt(screen));
    EXPECT_GT(change.belief, 0.9);
    // Found again, what the looks before showed no longer counts.
    look(all_, all_, 20.0, 1);
    EXPECT_EQ(object(crate_id_).look, PlaceLook{});
}

TEST_F(Changes, WhatNoDetectorNamesIsSaidToBeSomething)
{
    look(all_, { kTable, mug_, basket_ }, 10.0, 2);
    const Change change = changeOf(crate_id_, 12.0);
    EXPECT_EQ(change.kind, Kind::kUnseen);
    EXPECT_EQ(change.why, Unseen::kNotRecognised);
    EXPECT_EQ(change.other, 0);
}

TEST_F(Changes, WhereNobodyLookedNobodyKnows)
{
    // The camera faces the other way.
    pose_ = camera_.pose(2.4, -1.5, -std::numbers::pi / 2.0);
    look(all_, {}, 10.0, 2);
    const std::vector<Change> changes = since5(12.0);
    ASSERT_EQ(changes.size(), 4U);
    for (const Change& change : changes)
    {
        EXPECT_EQ(change.kind, Kind::kUnseen);
        EXPECT_EQ(change.why, Unseen::kNotLookedAt);
        EXPECT_EQ(change.stamp, 0.0);
    }
}

TEST_F(Changes, APersonSettlesWhatIsOutOfSight)
{
    ASSERT_TRUE(map_.confirm(crate_id_, false, "Ana", 10.0));
    EXPECT_NE(object(crate_id_).state, ObjectState::kActive);
    EXPECT_EQ(map_.events().back().kind, ObjectEvent::Kind::kMissing);
    EXPECT_EQ(map_.events().back().detail, "Ana");
    EXPECT_EQ(changeOf(crate_id_, 11.0).kind, Kind::kMissing);
    // It is found elsewhere like any other missing thing.
    const Box there = shifted(crate_, { 0.3, -1.2, 0.0 });
    look({ kTable, mug_, basket_, there }, { kTable, mug_, basket_, there }, 20.0, 3);
    EXPECT_EQ(idAt(there), crate_id_);

    ASSERT_TRUE(map_.confirm(basket_id_, false, "Ana", 30.0));
    ASSERT_TRUE(map_.confirm(basket_id_, true, "Bo", 31.0));
    EXPECT_EQ(object(basket_id_).state, ObjectState::kActive);
    EXPECT_GE(object(basket_id_).existence.probability(31.0), map_.params().expectation.belief);
    EXPECT_FALSE(map_.confirm(999, true, "Bo", 31.0));
}

TEST_F(Changes, AWordSaysThereIsNoSuchThing)
{
    look(all_, all_, 9.0, 1);
    ASSERT_TRUE(map_.dismiss(crate_id_, "Ana", 10.0));
    EXPECT_EQ(object(crate_id_).state, ObjectState::kRemoved);
    EXPECT_EQ(object(crate_id_).removed_by, "told: no such thing, by Ana");
    // It never was there: no change, and nothing found later is it.
    EXPECT_THAT(since5(11.0), ::testing::IsEmpty());
    const Box there = shifted(crate_, { 0.3, -1.2, 0.0 });
    look({ kTable, mug_, basket_, there }, { kTable, mug_, basket_, there }, 20.0, 4);
    EXPECT_NE(idAt(there), crate_id_);
}

TEST_F(Changes, AMoveThatWasNoneLeavesTwoThings)
{
    const Box              there = shifted(crate_, { 0.3, -1.2, 0.0 });
    const std::vector<Box> scene{ kTable, mug_, basket_, there };
    EXPECT_EQ(map_.partMove(crate_id_, "Ana", 9.0), 0);  // Never moved.
    look(scene, scene, 10.0, 4);
    ASSERT_EQ(idAt(there), crate_id_);
    const int other = map_.partMove(crate_id_, "Ana", 15.0);
    ASSERT_NE(other, 0);
    EXPECT_EQ(idAt(there), other);
    EXPECT_NE(object(crate_id_).state, ObjectState::kActive);
    EXPECT_NEAR(object(crate_id_).box_centre.x(), 0.8, 0.1);
    EXPECT_NEAR(object(crate_id_).last_seen, 3.0, 1e-6);
    EXPECT_EQ(changeOf(crate_id_, 16.0).kind, Kind::kMissing);
    EXPECT_EQ(changeOf(other, 16.0).kind, Kind::kNew);
    // Seen there again and again, it is still not the crate.
    look(scene, scene, 20.0, 4);
    EXPECT_EQ(idAt(there), other);
    // Unless a person takes that back.
    ASSERT_TRUE(map_.joinMove(other, crate_id_, "Ana", 25.0));
    look(scene, scene, 26.0, 2);
    EXPECT_EQ(idAt(there), crate_id_);
}

TEST_F(Changes, AWordMakesANewThingTheOldOneMoved)
{
    // Called by another name, what stands elsewhere is not taken for the crate.
    Box there   = shifted(crate_, { 0.3, -1.2, 0.0 });
    there.label = "trunk";
    const std::vector<Box> scene{ kTable, mug_, basket_, there };
    look(scene, scene, 10.0, 6);
    const int found = idAt(there);
    ASSERT_NE(found, 0);
    ASSERT_NE(found, crate_id_);
    EXPECT_FALSE(map_.joinMove(found, found, "Ana", 17.0));
    EXPECT_FALSE(map_.joinMove(found, 999, "Ana", 17.0));

    ASSERT_TRUE(map_.joinMove(found, crate_id_, "Ana", 17.0));
    EXPECT_EQ(std::as_const(map_).find(found), nullptr);
    EXPECT_EQ(object(crate_id_).state, ObjectState::kActive);
    EXPECT_NEAR(object(crate_id_).box_centre.x(), 1.1, 0.1);
    EXPECT_EQ(map_.events().back().detail, "Ana");
    const Change change = changeOf(crate_id_, 18.0);
    EXPECT_EQ(change.kind, Kind::kMoved);
    EXPECT_NEAR(change.before.box.centre.x(), 0.8, 0.1);
}

}  // namespace
}  // namespace canopy
