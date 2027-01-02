/**
 * @file test_room_model.cpp
 * @brief Rooms keep their identity across re-segmentation, and are found by place, label or name.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

#include "canopy/objects/object_map.hpp"
#include "canopy/rooms/room_model.hpp"

namespace canopy
{
namespace
{

cv::Mat apartment()
{
    const cv::Mat image =
        cv::imread(std::string(CANOPY_TEST_MAPS) + "/apartment.pgm", cv::IMREAD_GRAYSCALE);
    cv::Mat cells(image.size(), CV_8UC1, cv::Scalar(kUnknown));
    cells.setTo(kFree, image >= 250);
    cells.setTo(kOccupied, image <= 50);
    cv::flip(cells, cells, 0);
    return cells;
}

class RoomModelTest : public testing::Test
{
protected:
    void SetUp() override
    {
        cells_    = apartment();
        geometry_ = { 0.05, 0.0, 0.0, cells_.cols, cells_.rows };
        model_.resegment(cells_, geometry_, {});
        ASSERT_GE(model_.rooms().size(), 3U);
    }

    cv::Mat      cells_;
    GridGeometry geometry_;
    RoomModel    model_;
};

TEST_F(RoomModelTest, KeepsEachRoomsIdAcrossResegmentation)
{
    const std::vector<Room> before = model_.rooms();
    const int               next   = model_.nextRoom();
    model_.resegment(cells_, geometry_, {});
    ASSERT_EQ(model_.rooms().size(), before.size());
    for (std::size_t i = 0; i < before.size(); ++i)
    {
        EXPECT_EQ(model_.rooms()[i].id, before[i].id);
        EXPECT_EQ(model_.rooms()[i].name, before[i].name);
    }
    EXPECT_EQ(model_.nextRoom(), next);
    EXPECT_EQ(model_.rooms().front().id, "R1");
    EXPECT_EQ(model_.rooms().front().name, "room A");
}

TEST_F(RoomModelTest, FindsARoomByPlaceLabelAndName)
{
    for (const Room& room : model_.rooms())
    {
        const Eigen::Vector2d inside = model_.pointIn(room);
        EXPECT_EQ(model_.labelAt(inside.x(), inside.y()), room.region.label) << room.id;
        EXPECT_EQ(model_.byLabel(room.region.label), &room);
    }
    const Room& first = model_.rooms().front();
    EXPECT_EQ(model_.byText("r1"), &first);
    EXPECT_EQ(model_.byText("ROOM A"), &first);
    EXPECT_EQ(model_.byText("no such room"), nullptr);
    EXPECT_EQ(model_.byLabel(0), nullptr);
}

TEST_F(RoomModelTest, TakesADescribersTypeUnlessAnOperatorTypedTheRoom)
{
    EXPECT_TRUE(model_.takeDescription("R1", "kitchen", 0.9));
    EXPECT_EQ(model_.rooms().front().type, "kitchen");
    EXPECT_EQ(model_.rooms().front().type_source, TypeSource::kDescriber);
    EXPECT_FALSE(model_.takeDescription("R1", "other", 0.9));
    EXPECT_FALSE(model_.takeDescription("R1", "", 0.9));

    std::vector<RoomRecord> records = model_.records();
    records.front().type            = "office";
    records.front().type_source     = TypeSource::kOperator;
    model_.applyRecords(records);
    EXPECT_FALSE(model_.takeDescription("R1", "kitchen", 0.9));
    EXPECT_EQ(model_.rooms().front().type, "office");
}

TEST_F(RoomModelTest, ASavedWorldsNamesAndTypesComeBack)
{
    EXPECT_TRUE(model_.takeDescription("R2", "bedroom", 0.7));
    std::vector<RoomRecord> saved = model_.records();
    saved.front().name            = "the den";
    const int next                = model_.nextRoom();

    RoomModel restored;
    restored.reserveIds(next);
    restored.resegment(cells_, geometry_, {});
    restored.applyRecords(saved);
    ASSERT_EQ(restored.rooms().size(), model_.rooms().size());
    EXPECT_EQ(restored.rooms().front().name, "the den");
    EXPECT_EQ(restored.byText("R2")->type, "bedroom");
    EXPECT_GE(restored.nextRoom(), next);
}

/// Two rooms of 6 x 4 m, the wall between them 0.1 m thick with a door of 1 m at its far end, a
/// closet of 1 x 1 m in the lower one's corner whose door of 0.8 m faces that room, and a partition
/// of 2 m that stands free in the upper one.
RoomModel roomsWithACloset()
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 124, 166 };
    cv::Mat            cells(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kOccupied));
    const auto         fill = [&](double x0, double y0, double x1, double y1, std::uint8_t value) {
        const CellIndex low  = geometry.toCell(x0 + 1e-6, y0 + 1e-6);
        const CellIndex high = geometry.toCell(x1 - 1e-6, y1 - 1e-6);
        cv::rectangle(
            cells,
            cv::Point(low.x, low.y),
            cv::Point(high.x, high.y),
            cv::Scalar(value),
            cv::FILLED);
    };
    fill(0.1, 0.1, 6.1, 4.1, kFree);
    fill(0.1, 4.2, 6.1, 8.2, kFree);
    fill(5.0, 4.1, 6.0, 4.2, kFree);
    fill(0.1, 1.1, 1.2, 1.2, kOccupied);
    fill(1.1, 0.1, 1.2, 0.2, kOccupied);
    fill(1.1, 1.0, 1.2, 1.2, kOccupied);
    fill(2.0, 6.2, 4.0, 6.3, kOccupied);
    RoomModel rooms;
    rooms.resegment(cells, geometry, {});
    return rooms;
}

TEST(FacedThings, OneAtAWallIsFacedFromItsOwnRoom)
{
    const RoomModel rooms = roomsWithACloset();
    const Footprint extinguisher{ { 2.0, 4.05 }, { 0.2, 0.1 }, 0.0 };
    EXPECT_TRUE(rooms.faces({ 2.0, 3.0 }, extinguisher, extinguisher.centre));
    EXPECT_TRUE(rooms.faces({ 3.0, 3.2 }, extinguisher, extinguisher.centre));
    EXPECT_FALSE(rooms.faces({ 2.0, 5.0 }, extinguisher, extinguisher.centre))
        << "from behind the wall it hangs on";
}

TEST(FacedThings, OneMappedInTheWallHangsOnTheSideItWasSeenFrom)
{
    const RoomModel rooms = roomsWithACloset();
    // The wall is from y = 4.1 to 4.2 m.
    const Footprint       mirror{ { 2.0, 4.15 }, { 0.6, 0.1 }, 0.0 };
    const Eigen::Vector2d below(2.0, 2.9);
    const Eigen::Vector2d above(2.0, 5.4);
    EXPECT_TRUE(rooms.faces(below, mirror, below));
    EXPECT_FALSE(rooms.faces(above, mirror, below));
    EXPECT_TRUE(rooms.faces(above, mirror, above));
    EXPECT_FALSE(rooms.faces(below, mirror, above));
}

TEST(FacedThings, OneInAClosetIsFacedThroughItsDoor)
{
    const RoomModel rooms = roomsWithACloset();
    const Footprint broom{ { 0.4, 0.6 }, { 0.2, 0.2 }, 0.0 };
    EXPECT_TRUE(rooms.faces({ 2.0, 0.6 }, broom, broom.centre));
    EXPECT_FALSE(rooms.faces({ 0.5, 2.0 }, broom, broom.centre)) << "through the closet's side";
}

TEST(FacedThings, APartitionHidesWhatStandsBehindItInTheSameRoom)
{
    const RoomModel rooms = roomsWithACloset();
    const Footprint table{ { 3.0, 7.2 }, { 0.8, 0.6 }, 0.0 };
    EXPECT_TRUE(rooms.faces({ 3.0, 7.9 }, table, table.centre));
    ASSERT_EQ(rooms.openSpaceAt(3.0, 5.4), rooms.openSpaceAt(3.0, 7.2));
    EXPECT_FALSE(rooms.faces({ 3.0, 5.4 }, table, table.centre));
}

TEST_F(RoomModelTest, AnEmptyTableTypesNothing)
{
    const ObjectMap objects;
    EXPECT_FALSE(model_.typeFromObjects(objects, RoomTypeTable{}, 0.8));
}

/// An open room, 10 x 6 m, with what stands in it and a table of room types.
class OpenRoomTest : public testing::Test
{
protected:
    OpenRoomTest()
      : cells_(140, 220, CV_8UC1, cv::Scalar(kUnknown))
      , geometry_{ 0.05, -0.5, -0.5, 220, 140 }
      , table_(RoomTypeTable::fromYaml(std::string(CANOPY_CONFIG_DIR) + "/room_types.yaml"))
    {
        cells_(cv::Rect(9, 9, 202, 122)).setTo(kOccupied);
        cells_(cv::Rect(10, 10, 200, 120)).setTo(kFree);
        model_.resegment(cells_, geometry_, {});
    }

    static Furnishing thing(const std::string& label, double x, double y)
    {
        return { .label = label, .box = { { x, y }, { 0.6, 0.6 }, 0.0 } };
    }

    bool part(const std::vector<Furnishing>& things)
    {
        return model_.partByUse(cells_, geometry_, {}, things, 0.0, table_, {});
    }

    [[nodiscard]] std::string idAt(double x, double y) const
    {
        const Room* room = model_.byLabel(model_.labelAt(x, y));
        return room != nullptr ? room->id : "";
    }

    cv::Mat                 cells_;
    GridGeometry            geometry_;
    RoomTypeTable           table_;
    RoomModel               model_;
    std::vector<Furnishing> kitchen_{ thing("fridge", 0.5, 5.5),
                                      thing("counter", 1.5, 5.5),
                                      thing("stove", 2.5, 5.5),
                                      thing("dining table", 2.0, 3.0),
                                      thing("chair", 2.0, 2.0) };
    std::vector<Furnishing> living_{ thing("sofa", 7.0, 3.0),
                                     thing("coffee table", 7.0, 2.0),
                                     thing("television", 7.0, 0.5),
                                     thing("bookshelf", 9.5, 3.0) };
};

TEST_F(OpenRoomTest, AKitchenThatOpensOntoTheLivingRoomIsARoom)
{
    ASSERT_EQ(model_.rooms().size(), 1U);
    std::vector<Furnishing> things = kitchen_;
    things.insert(things.end(), living_.begin(), living_.end());
    ASSERT_TRUE(part(things));
    ASSERT_EQ(model_.rooms().size(), 2U);
    ASSERT_EQ(model_.cuts().size(), 1U);
    // Midway between the dining table and the sofa, and one open space all the same.
    EXPECT_NEAR(model_.cuts()[0].at.x(), 0.5 * (2.8 + 6.7), 0.1);
    EXPECT_NE(idAt(2.0, 4.0), idAt(8.0, 4.0));
    EXPECT_EQ(model_.openSpaceAt(2.0, 4.0), model_.openSpaceAt(8.0, 4.0));
    const std::string living = idAt(8.0, 4.0);

    // The same on the next map, and when a chair has moved a little.
    model_.resegment(cells_, geometry_, {});
    EXPECT_EQ(model_.rooms().size(), 2U);
    EXPECT_EQ(idAt(8.0, 4.0), living);
    things[4] = thing("chair", 2.7, 2.0);
    EXPECT_FALSE(part(things));

    // Saved and taken up again.
    RoomModel resumed;
    resumed.restoreShapes(model_.cuts(), model_.records());
    resumed.resegment(cells_, geometry_, {});
    EXPECT_EQ(resumed.rooms().size(), 2U);

    // With the living room's things gone, it is one room again.
    EXPECT_TRUE(part(kitchen_));
    EXPECT_EQ(model_.rooms().size(), 1U);
}

TEST_F(OpenRoomTest, ADeskInABedroomMakesNoOffice)
{
    EXPECT_FALSE(part({ thing("bed", 2.0, 4.0),
                        thing("nightstand", 0.5, 4.0),
                        thing("wardrobe", 2.0, 0.5),
                        thing("desk", 9.0, 4.0),
                        thing("chair", 8.5, 4.0),
                        thing("laptop", 9.0, 4.2),
                        thing("monitor", 9.0, 3.8) }));
    // Nor does one stray thing part a kitchen.
    std::vector<Furnishing> things = kitchen_;
    things.push_back(thing("sofa", 9.0, 1.0));
    EXPECT_FALSE(part(things));
}

TEST_F(OpenRoomTest, ARoomAPersonNamedStaysWhole)
{
    std::vector<RoomRecord> records = model_.records();
    records[0].type                 = "living room";
    records[0].type_source          = TypeSource::kOperator;
    model_.applyRecords(records);
    std::vector<Furnishing> things = kitchen_;
    things.insert(things.end(), living_.begin(), living_.end());
    EXPECT_FALSE(part(things));
    EXPECT_EQ(model_.rooms().size(), 1U);
}

TEST_F(OpenRoomTest, APartAPersonCheckedKeepsTheOtherApart)
{
    std::vector<Furnishing> things = kitchen_;
    things.insert(things.end(), living_.begin(), living_.end());
    ASSERT_TRUE(part(things));
    const std::string       kitchen                              = idAt(2.0, 4.0);
    const std::string       living                               = idAt(8.0, 4.0);
    std::vector<RoomRecord> records                              = model_.records();
    std::ranges::find(records, living, &RoomRecord::id)->checked = true;
    model_.applyRecords(records);
    // Joined to the living room again, the kitchen would lose its id and name.
    EXPECT_FALSE(part(things));
    EXPECT_FALSE(part(living_));
    EXPECT_EQ(idAt(2.0, 4.0), kitchen);
    EXPECT_EQ(idAt(8.0, 4.0), living);
}

TEST_F(OpenRoomTest, ARoomDrawnPastTheMapWaitsForItsFloor)
{
    std::vector<RoomRecord> records = model_.records();
    records.push_back({ .id          = "R7",
                        .name        = "store",
                        .type        = "storage room",
                        .type_source = TypeSource::kOperator,
                        .drawn = { { 12.0, 0.0 }, { 14.0, 0.0 }, { 14.0, 3.0 }, { 12.0, 3.0 } } });
    model_.restoreShapes({}, records);
    for (int map = 0; map < 2; ++map)
    {
        model_.resegment(cells_, geometry_, {});
        EXPECT_EQ(model_.rooms().size(), 1U);
        const std::vector<RoomRecord> saved = model_.records();
        ASSERT_EQ(saved.size(), 2U);
        EXPECT_EQ(saved[1].id, "R7");
        EXPECT_EQ(saved[1].name, "store");
        EXPECT_EQ(saved[1].drawn, records[1].drawn);
    }
    // The robot has been there.
    cv::Mat grown(140, 300, CV_8UC1, cv::Scalar(kUnknown));
    cells_.copyTo(grown(cv::Rect(0, 0, cells_.cols, cells_.rows)));
    grown(cv::Rect(249, 9, 42, 62)).setTo(kOccupied);
    grown(cv::Rect(250, 10, 40, 60)).setTo(kFree);
    model_.resegment(grown, { 0.05, -0.5, -0.5, 300, 140 }, {});
    const Room* store = model_.byText("store");
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->id, "R7");
    EXPECT_EQ(store->type, "storage room");
    EXPECT_NEAR(store->region.area, 6.0, 0.3);
    EXPECT_EQ(model_.records().size(), 2U);
}

TEST_F(OpenRoomTest, WhatAPlanLeavesOfARoomIsStillThatRoom)
{
    // The kitchen of the plan takes the larger part, with the point the room was saved by.
    std::vector<RoomRecord> records = model_.records();
    records[0].name                 = "den";
    records.push_back({ .id    = "R2",
                        .name  = "kitchen",
                        .drawn = { { 0.0, 0.0 }, { 6.5, 0.0 }, { 6.5, 6.0 }, { 0.0, 6.0 } } });
    RoomModel resumed;
    resumed.reserveIds(3);
    resumed.restoreShapes({}, records);
    resumed.resegment(cells_, geometry_, {});
    resumed.applyRecords(records);
    ASSERT_EQ(resumed.rooms().size(), 2U);
    EXPECT_EQ(resumed.byLabel(resumed.labelAt(3.0, 3.0))->id, "R2");
    EXPECT_EQ(resumed.byLabel(resumed.labelAt(8.5, 3.0))->id, records[0].id);
    EXPECT_EQ(resumed.byLabel(resumed.labelAt(8.5, 3.0))->name, "den");
}

TEST_F(OpenRoomTest, ADrawnRoomKeepsItsIdNameAndOutline)
{
    // The building's plan calls the west half the kitchen, though nothing stands in it yet.
    std::vector<RoomRecord> records = model_.records();
    records[0].name                 = "kitchen";
    records[0].drawn                = { { 0.0, 0.0 }, { 4.0, 0.0 }, { 4.0, 6.0 }, { 0.0, 6.0 } };
    RoomModel resumed;
    resumed.reserveIds(model_.nextRoom());
    resumed.restoreShapes({}, records);
    resumed.resegment(cells_, geometry_, {});
    resumed.applyRecords(records);

    const Room* kitchen = resumed.byText("kitchen");
    ASSERT_NE(kitchen, nullptr);
    EXPECT_EQ(kitchen->id, records[0].id);
    EXPECT_NEAR(kitchen->region.area, 24.0, 1.5);
    ASSERT_EQ(resumed.rooms().size(), 2U);
    EXPECT_NE(resumed.byLabel(resumed.labelAt(8.0, 3.0))->id, kitchen->id);
    EXPECT_EQ(resumed.openSpaceAt(8.0, 3.0), resumed.openSpaceAt(2.0, 3.0));

    // What stands in it parts it no further, and it is the same room on the next map.
    std::vector<Furnishing> things = kitchen_;
    things.insert(things.end(), living_.begin(), living_.end());
    EXPECT_FALSE(resumed.partByUse(cells_, geometry_, {}, things, 0.0, table_, {}));
    resumed.resegment(cells_, geometry_, {});
    EXPECT_EQ(resumed.byText("kitchen")->id, records[0].id);
    EXPECT_EQ(resumed.records()[0].drawn, records[0].drawn);
}

}  // namespace
}  // namespace canopy
