#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include "object_scene.hpp"

namespace canopy
{
namespace
{

/// A camera pitched for a long view: two places 2 m apart, 3 m ahead, in one frame.
Camera longView()
{
    Camera camera;
    camera.pitch = 0.3;
    return camera;
}

const Box kHere{ "table", { 0.2, 1.0, 0.0 }, { 1.0, 1.6, 0.75 } };
const Box kThere{ "table", { 2.2, 1.0, 0.0 }, { 3.0, 1.6, 0.75 } };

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

TEST(ObjectMoves, ATableMoved2mKeepsItsIdAndTakesItsNewPlace)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    const MappedObject* table = byLabel(map, "table");
    ASSERT_NE(table, nullptr);
    ASSERT_TRUE(map.confirmed(*table));
    const int id = table->id;

    // Moved: its old place is seen through, and it is found 2 m away.
    for (const double stamp : { 3.0, 4.0, 5.0 })
    {
        fuse(map, render(camera, pose, { kThere }, { kThere }, stamp));
    }
    ASSERT_EQ(countActive(map), 1);
    const MappedObject* moved = byLabel(map, "table");
    ASSERT_NE(moved, nullptr);
    EXPECT_EQ(moved->id, id);
    EXPECT_NEAR(moved->box_centre.x(), 2.6, 0.15);
    using K = ObjectEvent::Kind;
    EXPECT_THAT(kindsOf(map, id), ::testing::ElementsAre(K::kAppeared, K::kMoved));
    const auto move = std::ranges::find_if(map.events(), [](const ObjectEvent& event) {
        return event.kind == ObjectEvent::Kind::kMoved;
    });
    ASSERT_NE(move, map.events().end());
    ASSERT_TRUE(move->from.has_value());
    EXPECT_NEAR(move->from->x(), 0.6, 0.15);
}

TEST(ObjectMoves, OfTwoNewOnesTheNearerIsTheOneThatMoved)
{
    const Camera    camera = longView();
    const auto      pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    const Box       near{ "crate", { 1.5, 1.0, 0.0 }, { 2.0, 1.6, 0.75 } };
    const Box       far{ "crate", { 2.8, 1.0, 0.0 }, { 3.3, 1.6, 0.75 } };
    const Box       start{ "crate", { 0.0, 1.0, 0.0 }, { 0.5, 1.6, 0.75 } };
    ObjectMapParams params;
    params.move_margin_m = 1.0;
    ObjectMap map(params);
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { start }, { start }, stamp));
    }
    ASSERT_NE(byLabel(map, "crate"), nullptr);
    const int id                         = byLabel(map, "crate")->id;
    map.find(id)->box_pinned             = true;
    const Eigen::Vector2d where_it_stood = std::as_const(map).find(id)->box_centre;
    // The farther one is mapped first, while something hides where the first stood.
    const Box screen{ "screen", { -0.6, 0.0, 0.0 }, { 1.2, 0.05, 1.5 } };
    for (const double stamp : { 3.0, 4.0 })
    {
        fuse(map, render(camera, pose, { screen, far }, { far }, stamp));
    }
    for (const double stamp : { 5.0, 6.0, 7.0, 8.0 })
    {
        fuse(map, render(camera, pose, { near, far }, { near, far }, stamp));
    }
    EXPECT_EQ(countActive(map), 2);
    const MappedObject* moved = std::as_const(map).find(id);
    ASSERT_NE(moved, nullptr);
    EXPECT_NEAR(moved->box_centre.x(), 1.75, 0.1);
    EXPECT_GT((moved->box_centre - where_it_stood).norm(), 1.0);
    EXPECT_FALSE(moved->box_pinned);
}

TEST(ObjectMoves, OneFoundAgainOnItsOldSpotHasNotMoved)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    ASSERT_NE(byLabel(map, "table"), nullptr);
    const int id = byLabel(map, "table")->id;
    // Taken away until it is struck off, then put back.
    for (int stamp = 3; stamp < 15; ++stamp)
    {
        fuse(map, render(camera, pose, { kThere }, {}, stamp));
    }
    ASSERT_EQ(std::as_const(map).find(id)->state, ObjectState::kRemoved);
    for (const double stamp : { 15.0, 16.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    ASSERT_NE(byLabel(map, "table"), nullptr);
    EXPECT_EQ(byLabel(map, "table")->id, id);
    const auto kinds = kindsOf(map, id);
    EXPECT_EQ(kinds.back(), ObjectEvent::Kind::kSeenAgain);
    EXPECT_THAT(kinds, ::testing::Not(::testing::Contains(ObjectEvent::Kind::kMoved)));
}

TEST(ObjectMoves, AMoveIsReportedWhenTheHistoryIsFull)
{
    const Camera    camera = longView();
    const auto      pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMapParams params;
    params.max_events = 1;  // Full from the first event on: each new one drops an old one.
    ObjectMap map(params);
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    ASSERT_EQ(map.events().size(), 1U);

    std::vector<ObjectEvent::Kind> reported;
    for (const double stamp : { 3.0, 4.0, 5.0 })
    {
        for (const ObjectEvent& event :
             fuse(map, render(camera, pose, { kThere }, { kThere }, stamp)).events)
        {
            reported.push_back(event.kind);
        }
    }
    EXPECT_THAT(reported, ::testing::Contains(ObjectEvent::Kind::kMoved));
}

TEST(ObjectMoves, ATableSeenAtItsNewPlaceFirstKeepsItsIdOnceTheOldIsSeenEmpty)
{
    const Camera camera = longView();
    // Two cameras: one sees only the old place, one only the new.
    const auto here  = camera.pose(-0.4, -1.5, std::numbers::pi / 2.0);
    const auto there = camera.pose(3.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap  map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, here, { kHere }, { kHere }, stamp));
    }
    const int id = byLabel(map, "table")->id;
    // Found at its new place before the old place is looked at again: two tables until then.
    for (const double stamp : { 3.0, 4.0 })
    {
        fuse(map, render(camera, there, { kThere }, { kThere }, stamp));
    }
    ASSERT_EQ(countActive(map), 2);
    for (const double stamp : { 5.0, 6.0, 7.0 })
    {
        fuse(map, render(camera, here, { kThere }, {}, stamp));
    }
    EXPECT_EQ(countActive(map), 1);
    const MappedObject* table = std::as_const(map).find(id);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->state, ObjectState::kActive);
    EXPECT_NEAR(table->box_centre.x(), 2.6, 0.15);
    using K = ObjectEvent::Kind;
    EXPECT_THAT(kindsOf(map, id), ::testing::Contains(K::kMoved));
}

TEST(ObjectMoves, WhatWasSeenToStandBesideItStaysAnotherOnceItHasItsIdBack)
{
    // As above, but its new place is 0.6 m beside another table, which has stood there all along.
    const Camera camera = longView();
    const auto   here   = camera.pose(-0.4, -1.5, std::numbers::pi / 2.0);
    const auto   there  = camera.pose(3.3, -1.5, std::numbers::pi / 2.0);
    const Box    beside = shifted(kThere, { 1.4, 0.0, 0.0 });
    const Box    back{ "wall", { -3.0, 3.5, 0.0 }, { 7.0, 3.7, 2.5 } };
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, here, { kHere, back }, { kHere }, stamp));
        fuse(map, render(camera, there, { beside, back }, { beside }, stamp + 0.5));
    }
    const int id = byLabel(map, "table")->id;
    for (const double stamp : { 10.0, 11.0 })
    {
        fuse(map, render(camera, there, { kThere, beside, back }, { kThere, beside }, stamp));
    }
    for (const double stamp : { 12.0, 13.0, 14.0, 20.0, 26.0 })
    {
        fuse(map, render(camera, here, { kThere, beside, back }, {}, stamp));
    }
    ASSERT_NE(std::as_const(map).find(id), nullptr);
    EXPECT_NEAR(std::as_const(map).find(id)->box_centre.x(), 2.6, 0.15);
    EXPECT_EQ(countActive(map), 2);
    ASSERT_EQ(map.openBetween().size(), 1U);
    EXPECT_EQ(map.openBetween().begin()->first, id);
}

TEST(ObjectMoves, OneFoundMomentsLaterAndLongKnownIsAnother)
{
    const Camera camera = longView();
    const auto   here   = camera.pose(-0.4, -1.5, std::numbers::pi / 2.0);
    const auto   there  = camera.pose(3.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    // One look around finds both tables, one after the other.
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, here, { kHere }, { kHere }, stamp));
    }
    const int first = byLabel(map, "table")->id;
    for (const double stamp : { 5.0, 6.0 })
    {
        fuse(map, render(camera, there, { kThere }, { kThere }, stamp));
    }
    ASSERT_EQ(countActive(map), 2);
    // Ten minutes later the first is gone. Nobody had carried it over in those three seconds.
    for (const double stamp : { 600.0, 602.0, 604.0, 606.0 })
    {
        fuse(map, render(camera, here, { kThere }, {}, stamp));
    }
    ASSERT_EQ(countActive(map), 1);
    const auto second =
        std::ranges::find(map.objects(), ObjectState::kActive, &MappedObject::state);
    EXPECT_NEAR(second->box_centre.x(), 2.6, 0.15);
    EXPECT_NE(second->id, first);
}

TEST(ObjectMoves, OneMovedBetweenTwoLooksKeepsItsIdWhenItsPlaceIsFoundEmptyMuchLater)
{
    const Camera camera = longView();
    const auto   here   = camera.pose(-0.4, -1.5, std::numbers::pi / 2.0);
    const auto   there  = camera.pose(3.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, here, { kHere }, { kHere }, stamp));
    }
    const int id = byLabel(map, "table")->id;
    // Somebody moves it while the robot works elsewhere; a patrol finds it a minute later, and
    // passes its old place ten minutes after that.
    for (const double stamp : { 60.0, 61.0 })
    {
        fuse(map, render(camera, there, { kThere }, { kThere }, stamp));
    }
    for (const double stamp : { 600.0, 602.0, 604.0, 606.0 })
    {
        fuse(map, render(camera, here, { kThere }, {}, stamp));
    }
    ASSERT_EQ(countActive(map), 1);
    const MappedObject* table = std::as_const(map).find(id);
    ASSERT_NE(table, nullptr);
    EXPECT_NEAR(table->box_centre.x(), 2.6, 0.15);
}

TEST(ObjectMoves, OneLookThroughItsPlaceLinksNothingButASecondDoes)
{
    const Camera camera = longView();
    // Two cameras: one sees only the old place, one only the new.
    const auto here  = camera.pose(-0.4, -1.5, std::numbers::pi / 2.0);
    const auto there = camera.pose(3.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap  map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, here, { kHere }, { kHere }, stamp));
    }
    const int id = byLabel(map, "table")->id;
    // One look sees past its place, as a far view can past a small object's top.
    fuse(map, render(camera, here, {}, {}, 3.0));
    for (const double stamp : { 4.0, 5.0 })
    {
        fuse(map, render(camera, there, { kThere }, { kThere }, stamp));
    }
    EXPECT_EQ(countActive(map), 2);
    EXPECT_NEAR(std::as_const(map).find(id)->box_centre.x(), 0.6, 0.15);

    fuse(map, render(camera, here, {}, {}, 6.0));
    EXPECT_EQ(countActive(map), 1);
    EXPECT_NEAR(std::as_const(map).find(id)->box_centre.x(), 2.6, 0.15);
}

TEST(ObjectMoves, OfTwoTablesGoneTheNearerTakesTheNewOne)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    const auto   right  = camera.pose(5.4, -1.5, std::numbers::pi / 2.0);
    // Past support_merge_gap from the second table's box, which fusion would otherwise merge it into.
    const Box       beyond{ "table", { 4.2, 1.0, 0.0 }, { 5.0, 1.6, 0.75 } };
    ObjectMapParams params;
    params.move_margin_m = 1.0;
    ObjectMap map(params);
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere, kThere }, { kHere, kThere }, stamp));
    }
    const auto id_at = [&map](double x) {
        const auto table = std::ranges::find_if(map.objects(), [x](const MappedObject& object) {
            return std::abs(object.box_centre.x() - x) < 0.3;
        });
        return table == map.objects().end() ? 0 : table->id;
    };
    const int far_id  = id_at(0.6);
    const int near_id = id_at(2.6);
    ASSERT_NE(far_id, 0);
    ASSERT_NE(near_id, 0);
    // Both gone; then a table 2.0 m from the second's place and 4.0 m from the first's.
    for (const double stamp : { 3.0, 4.0 })
    {
        fuse(map, render(camera, pose, {}, {}, stamp));
    }
    for (const double stamp : { 20.0, 21.0 })
    {
        fuse(map, render(camera, right, { beyond }, { beyond }, stamp));
    }
    const MappedObject* moved = std::as_const(map).find(near_id);
    ASSERT_NE(moved, nullptr);
    EXPECT_EQ(moved->state, ObjectState::kActive);
    EXPECT_NEAR(moved->box_centre.x(), 4.6, 0.15);
    EXPECT_NEAR(std::as_const(map).find(far_id)->box_centre.x(), 0.6, 0.15);  // Not linked.
}

/// Two like chairs 2 m apart, watched in one frame, and where they stand after somebody has moved
/// both back 1.6 m and closer together.
class Twins : public ::testing::Test
{
protected:
    void SetUp() override
    {
        for (const double stamp : { 1.0, 2.0 })
        {
            see({ left_, right_ }, { left_, right_ }, stamp);
        }
        left_id_  = idNear(left_);
        right_id_ = idNear(right_);
        EXPECT_NE(left_id_, 0);
        EXPECT_NE(right_id_, 0);
    }

    void see(const std::vector<Box>& scene, const std::vector<Box>& detected, double stamp)
    {
        std::vector<Box> all = scene;
        all.push_back(kWall);
        fuse(map_, render(camera_, pose_, all, detected, stamp));
    }

    [[nodiscard]] int idNear(const Box& box) const
    {
        const Eigen::Vector2d at = 0.5 * (box.low + box.high).head<2>();
        for (const MappedObject& object : map_.objects())
        {
            if (object.label() == box.label && object.state == ObjectState::kActive &&
                (object.box_centre - at).norm() < 0.35)
            {
                return object.id;
            }
        }
        return 0;
    }

    [[nodiscard]] static Box chairAt(double x, double y = 1.25)
    {
        return { "chair", { x - 0.25, y - 0.25, 0.0 }, { x + 0.25, y + 0.25, 0.9 } };
    }

    Camera            camera_ = longView();
    Eigen::Isometry3d pose_   = camera_.pose(1.25, -1.2, std::numbers::pi / 2.0);
    Box               left_   = chairAt(0.25);
    Box               right_  = chairAt(2.25);
    Box               first_  = chairAt(0.85, 2.85);
    Box               second_ = chairAt(1.65, 2.85);
    ObjectMap         map_;
    int               left_id_  = 0;
    int               right_id_ = 0;
};

TEST_F(Twins, ThatNothingTellsApartAreEachOneOfTwo)
{
    for (const double stamp : { 30.0, 31.1, 32.2, 33.3 })
    {
        see({ first_, second_ }, { first_, second_ }, stamp);
    }
    const MappedObject* first  = std::as_const(map_).find(idNear(first_));
    const MappedObject* second = std::as_const(map_).find(idNear(second_));
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_THAT(first->may_be, ::testing::UnorderedElementsAre(left_id_, right_id_));
    EXPECT_THAT(second->may_be, ::testing::UnorderedElementsAre(left_id_, right_id_));
}

TEST_F(Twins, OfTwoColoursAreToldApart)
{
    ColourSignature red{};
    red[0] = 1.0F;
    ColourSignature blue{};
    blue[8]                      = 1.0F;
    map_.find(left_id_)->colour  = red;
    map_.find(right_id_)->colour = blue;
    see({ first_, second_ }, { first_, second_ }, 30.0);
    // The colours of what is seen come with its best view, before it is confirmed.
    map_.find(idNear(first_))->colour  = red;
    map_.find(idNear(second_))->colour = blue;
    for (const double stamp : { 31.1, 32.2, 33.3 })
    {
        see({ first_, second_ }, { first_, second_ }, stamp);
    }
    EXPECT_EQ(idNear(first_), left_id_);
    EXPECT_EQ(idNear(second_), right_id_);
}

TEST_F(Twins, TheVerdictWaitsForALookAtTheOtherOne)
{
    // Something hides the left one's place; the right one is gone, and one stands behind there.
    const Box screen{ "screen", { 0.4, 0.0, 0.0 }, { 1.05, 0.05, 1.6 } };
    for (const double stamp : { 30.0, 31.1, 32.2, 33.3 })
    {
        see({ screen, second_ }, { screen, second_ }, stamp);
    }
    const MappedObject* second = std::as_const(map_).find(idNear(second_));
    ASSERT_NE(second, nullptr);
    EXPECT_NE(second->id, right_id_);
    EXPECT_THAT(second->may_be, ::testing::ElementsAre(right_id_));
    // The left one is still there: then it is the right one that moved.
    see({ left_, second_ }, { left_, second_ }, 40.0);
    EXPECT_EQ(idNear(left_), left_id_);
    EXPECT_EQ(idNear(second_), right_id_);
    EXPECT_THAT(std::as_const(map_).find(right_id_)->may_be, ::testing::IsEmpty());
}

TEST_F(Twins, ButNotForLongerThanItMay)
{
    const Box    screen{ "screen", { 0.4, 0.0, 0.0 }, { 1.05, 0.05, 1.6 } };
    const double later = 30.0 + map_.params().move_settle_s;
    for (const double stamp : { 30.0, 31.1, 32.2, 33.3, later + 1.0 })
    {
        see({ screen, second_ }, { screen, second_ }, stamp);
    }
    EXPECT_EQ(idNear(second_), right_id_);
}

TEST_F(Twins, TwoMovesThatShareAThingAreNotBothMade)
{
    // One turns up while something hides the left one's place, and a person says it has gone on.
    const Box before_left{ "screen", { 0.4, 0.0, 0.0 }, { 1.05, 0.05, 1.6 } };
    const Box newer = chairAt(1.25);
    for (const double stamp : { 30.0, 31.1 })
    {
        see({ before_left, newer, right_ }, { before_left, newer, right_ }, stamp);
    }
    const int newer_id = idNear(newer);
    ASSERT_NE(newer_id, 0);
    ASSERT_NE(newer_id, left_id_);
    const Box     last = chairAt(-0.6, 2.85);
    ExpectedPlace told;
    told.why   = ExpectedPlace::Why::kTold;
    told.box   = { { -0.6, 2.85 }, { 0.5, 0.5 }, 0.0 };
    told.z_max = 0.9;
    told.since = 35.0;
    ASSERT_TRUE(map_.tell(newer_id, told));
    // One stands there, the left one's place is empty, and something hides where the newer stood:
    // the left one may have become the newer, and that the last.
    const Box    before_newer{ "screen", { 1.05, 0.0, 0.0 }, { 1.45, 0.05, 1.6 } };
    const double later = 40.0 + map_.params().move_settle_s;
    for (const double stamp : { later, later + 1.1, later + 2.2 })
    {
        see({ before_newer, last, right_ }, { before_newer, last, right_ }, stamp);
    }
    EXPECT_EQ(std::as_const(map_).find(newer_id), nullptr);
    EXPECT_NE(std::as_const(map_).find(left_id_), nullptr);
    EXPECT_NE(idNear(last), 0);
    EXPECT_EQ(idNear(right_), right_id_);
}

/// One thing seen at x = 0.6 m in room R1, gone, and one like it found at 2.4 m, in room R2 past x
/// = 1.6 m, with others of @p labels standing by. The first's id goes to @p id.
ObjectMap carriedOver(const std::vector<std::string>& labels, int space_of_second, int& id)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    map.setRoomLookup([=](const Eigen::Vector2d& at) {
        return at.x() < 1.6 ? RoomAt{ "R1", 1 } : RoomAt{ "R2", space_of_second };
    });
    std::vector<Box> stay;
    for (std::size_t n = 1; n < labels.size(); ++n)
    {
        const double x = 3.05 + (0.8 * static_cast<double>(n - 1));
        stay.push_back({ labels[n], { x, 1.0, 0.0 }, { x + 0.4, 1.4, 0.6 } });
    }
    const auto with = [&](Box one) {
        std::vector<Box> all = stay;
        all.push_back(std::move(one));
        return all;
    };
    const Box here{ labels[0], { 0.4, 1.0, 0.0 }, { 0.8, 1.4, 0.6 } };
    const Box there{ labels[0], { 2.2, 1.0, 0.0 }, { 2.6, 1.4, 0.6 } };
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, with(here), with(here), stamp));
    }
    for (const MappedObject& object : map.objects())
    {
        id = object.box_centre.x() < 1.0 ? object.id : id;
    }
    for (const double stamp : { 30.0, 31.1, 32.2 })
    {
        fuse(map, render(camera, pose, with(there), with(there), stamp));
    }
    return map;
}

TEST(ObjectMoves, TheOnlyOneOfItsKindKeepsItsIdInAnotherRoomAndOneOfManyDoesNot)
{
    int             id   = 0;
    const ObjectMap lone = carriedOver({ "crate" }, 2, id);
    EXPECT_EQ(countActive(lone), 1);
    EXPECT_EQ(byLabel(lone, "crate")->id, id);
    const ObjectMap many  = carriedOver({ "crate", "crate" }, 2, id);
    const auto      found = std::ranges::find_if(many.objects(), [](const MappedObject& object) {
        return object.state == ObjectState::kActive && object.box_centre.x() > 2.0 &&
               object.box_centre.x() < 2.8;
    });
    ASSERT_NE(found, many.objects().end());
    EXPECT_NE(found->id, id);
    EXPECT_THAT(found->may_be, ::testing::ElementsAre(id));
}

TEST(ObjectMoves, TheOnlyOneOfItsKindKeepsItsIdAcrossAHall)
{
    const Camera camera = longView();
    const Box    here{ "crate", { 0.4, 1.0, 0.0 }, { 0.8, 1.4, 0.6 } };
    const Box    there = shifted(here, { 9.0, 0.0, 0.0 });
    const auto   near  = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    const auto   far   = camera.pose(10.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, near, { here }, { here }, stamp));
    }
    const int id = byLabel(map, "crate")->id;
    for (const double stamp : { 30.0, 31.1 })
    {
        fuse(map, render(camera, near, {}, {}, stamp));
    }
    for (const double stamp : { 60.0, 61.1, 62.2 })
    {
        fuse(map, render(camera, far, { there }, { there }, stamp));
    }
    ASSERT_EQ(countActive(map), 1);
    EXPECT_EQ(byLabel(map, "crate")->id, id);
    EXPECT_NEAR(byLabel(map, "crate")->box_centre.x(), 9.6, 0.15);
}

TEST(ObjectMoves, AGlimpseOfItsLikeDoesNotMakeAThingOneOfMany)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    map.setRoomLookup([](const Eigen::Vector2d& at) {
        return at.x() < 1.6 ? RoomAt{ "R1", 1 } : RoomAt{ "R2", 2 };
    });
    const Box here{ "crate", { 0.4, 1.0, 0.0 }, { 0.8, 1.4, 0.6 } };
    const Box there{ "crate", { 2.2, 1.0, 0.0 }, { 2.6, 1.4, 0.6 } };
    const Box sliver{ "crate", { 3.2, 1.3, 0.2 }, { 3.35, 1.4, 0.5 } };
    const Box shelf{ "shelf", { 2.6, 0.6, 0.0 }, { 3.4, 0.8, 1.6 } };
    // Twice in one look, then the shelf before it hides whatever it was.
    fuse(map, render(camera, pose, { here, sliver }, { here, sliver }, 1.0));
    fuse(map, render(camera, pose, { here, sliver }, { here, sliver }, 1.5));
    for (int stamp = 2; stamp < 10; ++stamp)
    {
        fuse(map, render(camera, pose, { here, shelf }, { here, shelf }, stamp));
    }
    ASSERT_EQ(countActive(map), 3);
    int id = 0;
    for (const MappedObject& object : map.objects())
    {
        id = object.box_centre.x() < 1.0 ? object.id : id;
    }
    // The verdict waits a while for a look at what was glimpsed, then goes without.
    const double later = 40.0 + map.params().move_settle_s;
    for (const double stamp : { 40.0, 41.1, 42.2, later + 1.0 })
    {
        fuse(map, render(camera, pose, { there, shelf }, { there, shelf }, stamp));
    }
    const auto found = std::ranges::find(map.objects(), id, &MappedObject::id);
    ASSERT_NE(found, map.objects().end());
    EXPECT_EQ(found->state, ObjectState::kActive);
    EXPECT_NEAR(found->box_centre.x(), 2.4, 0.15);
}

TEST(ObjectMoves, AcrossRoomsWithNoDoorBetweenAnyOneKeepsItsId)
{
    int             id    = 0;
    const ObjectMap map   = carriedOver({ "crate", "crate" }, 1, id);
    const auto      found = std::ranges::find(map.objects(), id, &MappedObject::id);
    ASSERT_NE(found, map.objects().end());
    EXPECT_EQ(found->state, ObjectState::kActive);
    EXPECT_NEAR(found->box_centre.x(), 2.4, 0.15);
}

TEST(ObjectMoves, ATableMovedWhileTheRobotWasAwayKeepsItsIdHoursLater)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    const int id = byLabel(map, "table")->id;

    // A resumed world, three relink windows later: the old place empty, the table 2 m away.
    const double back = 3.0 * ObjectMapParams{}.relink_s;
    for (const double stamp : { back, back + 1.0, back + 2.0 })
    {
        fuse(map, render(camera, pose, { kThere }, { kThere }, stamp));
    }
    ASSERT_EQ(countActive(map), 1);
    const MappedObject* moved = byLabel(map, "table");
    ASSERT_NE(moved, nullptr);
    EXPECT_EQ(moved->id, id);
    EXPECT_THAT(kindsOf(map, id), ::testing::Contains(ObjectEvent::Kind::kMoved));
}

TEST(ObjectMoves, ATableFoundLongAfterItsKinWentMissingIsAnotherTable)
{
    const Camera camera = longView();
    const auto   here   = camera.pose(-0.4, -1.5, std::numbers::pi / 2.0);
    const auto   there  = camera.pose(3.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, here, { kHere }, { kHere }, stamp));
    }
    const int id = byLabel(map, "table")->id;
    for (const double stamp : { 3.0, 4.0, 5.0 })
    {
        fuse(map, render(camera, here, {}, {}, stamp));
    }

    // Two relink windows after its place was found empty, a table turns up somewhere else.
    const double later = 5.0 + 2.0 * ObjectMapParams{}.relink_s;
    for (const double stamp : { later, later + 1.0, later + 2.0 })
    {
        fuse(map, render(camera, there, { kThere }, { kThere }, stamp));
    }
    const auto found = std::ranges::find_if(map.objects(), [](const MappedObject& object) {
        return object.label() == "table" && object.state == ObjectState::kActive &&
               std::abs(object.box_centre.x() - 2.6) < 0.3;
    });
    ASSERT_NE(found, map.objects().end());
    EXPECT_NE(found->id, id);
    EXPECT_THAT(kindsOf(map, id), ::testing::Not(::testing::Contains(ObjectEvent::Kind::kMoved)));
}

TEST(ObjectMoves, ASecondTableBesideOneStillThereMakesTwo)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    // The first table stays, seen and detected; a second one comes into view.
    for (const double stamp : { 3.0, 4.0, 5.0 })
    {
        fuse(map, render(camera, pose, { kHere, kThere }, { kHere, kThere }, stamp));
    }
    EXPECT_EQ(countActive(map), 2);
}

TEST(ObjectMoves, AnObjectGoneForGoodFallsBelowRemoveBelow)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    const int id = byLabel(map, "table")->id;
    for (int step = 0; step < 12; ++step)
    {
        fuse(map, render(camera, pose, {}, {}, 3.0 + step));
    }
    const MappedObject* gone = std::as_const(map).find(id);
    ASSERT_NE(gone, nullptr);
    EXPECT_EQ(gone->state, ObjectState::kRemoved);
    EXPECT_LT(gone->existence.probability(15.0), map.params().existence.remove_below);
}

TEST(ObjectMoves, AnObjectSeenOnlyWhileMovingStaysACandidate)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0, 3.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp), FrameMotion::kMoving);
    }
    const MappedObject* table = byLabel(map, "table");
    ASSERT_NE(table, nullptr);
    EXPECT_FALSE(map.confirmed(*table));
    EXPECT_EQ(table->best_view_score, 0.0);  // No crop from a blurred frame.
    fuse(map, render(camera, pose, { kHere }, { kHere }, 4.0));
    table = byLabel(map, "table");
    ASSERT_NE(table, nullptr);
    EXPECT_TRUE(map.confirmed(*table));
    EXPECT_GT(table->best_view_score, 0.0);
}

TEST(ObjectMoves, ACandidateSeenOnlyWhileMovingIsDroppedAtConfirmS)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0, 3.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp), FrameMotion::kMoving);
    }
    const double window = ObjectMapParams{}.confirm_s;
    EXPECT_EQ(map.pruneUnconfirmed(window - 10.0), 0);  // A still look may yet confirm it.
    EXPECT_EQ(map.pruneUnconfirmed(window + 10.0), 1);
    EXPECT_EQ(byLabel(map, "table"), nullptr);
}

TEST(ObjectMoves, AGlimpseSeenOnceWhileMovingWaitsForASecondSighting)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    fuse(map, render(camera, pose, { kHere }, { kHere }, 1.0), FrameMotion::kMoving);
    ASSERT_NE(byLabel(map, "table"), nullptr);
    EXPECT_TRUE(map.glimpses().empty());
    // A second sighting agrees: now it is worth a look.
    fuse(map, render(camera, pose, { kHere }, { kHere }, 2.0), FrameMotion::kMoving);
    ASSERT_EQ(map.glimpses().size(), 1U);
    EXPECT_EQ(map.glimpses().front()->label(), "table");
}

TEST(ObjectMoves, AMovingViewShowsAbsenceButKeepsTheVoxels)
{
    const Camera camera = longView();
    const auto   pose   = camera.pose(1.6, -1.5, std::numbers::pi / 2.0);
    ObjectMap    map;
    for (const double stamp : { 1.0, 2.0 })
    {
        fuse(map, render(camera, pose, { kHere }, { kHere }, stamp));
    }
    const MappedObject* table = byLabel(map, "table");
    ASSERT_NE(table, nullptr);
    const int         id     = table->id;
    const std::size_t voxels = table->voxels.size();
    const double      before = table->existence.probability(3.0);
    // A confirmed object is not reshaped by a moving frame either.
    fuse(map, render(camera, pose, { kThere }, { kThere }, 3.0), FrameMotion::kMoving);
    const MappedObject* after = std::as_const(map).find(id);
    ASSERT_NE(after, nullptr);
    EXPECT_LT(after->existence.probability(3.0), before);
    EXPECT_EQ(after->voxels.size(), voxels);
    EXPECT_NEAR(after->box_centre.x(), 0.6, 0.15);
}

}  // namespace
}  // namespace canopy
