/**
 * @file test_room_typing.cpp
 * @brief Room types from the objects in a room, and from its shape.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "canopy/rooms/room_typing.hpp"

namespace canopy
{
namespace
{

RoomTypeTable table()
{
    return RoomTypeTable::fromYaml(std::string(CANOPY_CONFIG_DIR) + "/room_types.yaml");
}

TEST(RoomTyping, NamesDistinctiveRoomsFromTheirObjects)
{
    const RoomTypeTable types = table();
    EXPECT_EQ(classifyRoom(types, { "refrigerator", "counter", "sink" }, 5.0, 4.0).type, "kitchen");
    EXPECT_EQ(classifyRoom(types, { "bed", "nightstand", "lamp" }, 4.0, 4.0).type, "bedroom");
    EXPECT_EQ(
        classifyRoom(types, { "sofa", "coffee table", "television" }, 6.0, 5.0).type,
        "living room");
    EXPECT_EQ(classifyRoom(types, { "desk", "monitor", "office chair" }, 5.0, 4.0).type, "office");
    const RoomTyping storage = classifyRoom(types, { "cardboard box", "crate", "shelf" }, 4.0, 3.0);
    EXPECT_EQ(storage.type, "storage room");
    EXPECT_GT(storage.probability, 0.5);
}

TEST(RoomTyping, ABedroomStaysOneInADetectorsWords)
{
    const RoomTypeTable types = table();
    // SAM 3.1 calls the wardrobe a cabinet and the mug a bowl, both of which kitchens have too.
    const std::vector<std::string> seen   = { "bed",   "nightstand", "cabinet", "bowl",
                                              "chair", "desk",       "clock" };
    const RoomTyping               typing = classifyRoom(types, seen, 4.0, 4.0);
    EXPECT_EQ(typing.type, "bedroom");
    EXPECT_GT(typing.probability, 0.7);
    // A desk and a cabinet without a bed are an office's.
    const RoomTyping office = classifyRoom(types, { "desk", "chair", "cabinet" }, 4.0, 4.0);
    EXPECT_EQ(office.type, "office");
    EXPECT_GT(office.probability, 0.6);
}

TEST(RoomTyping, ReadsOtherWordsAsTheTablesOwn)
{
    const RoomTypeTable types = table();
    EXPECT_EQ(types.canonical("Dustbin"), "trash can");
    EXPECT_EQ(types.canonical("rubbish bin"), "trash can");
    EXPECT_EQ(types.canonical("fridge"), "refrigerator");
    EXPECT_EQ(types.canonical("lamp"), "lamp");
    EXPECT_EQ(classifyRoom(types, { "fridge", "counter", "dustbin" }, 5.0, 4.0).type, "kitchen");
    // Two words for one kind of object are one piece of evidence, so a hallway stays one. At
    // 4.4 times longer than wide the long-strip rule does not decide it; the object count does.
    EXPECT_EQ(classifyRoom(types, { "bookshelf", "shelf", "bookcase" }, 8.0, 1.8).type, "hallway");
    EXPECT_NE(classifyRoom(types, { "bookshelf", "chair", "desk" }, 8.0, 1.8).type, "hallway");
}

TEST(RoomTyping, BringsEveryOtherWordForTheSameThings)
{
    const std::vector<std::string> words = table().withSynonyms({ "counter", "shelf", "desk" });
    // What SAM 3.1 is asked for, and what ground truth and people say.
    for (const char* word : { "kitchen counter", "countertop", "shelving unit", "bookcase", "desk" })
    {
        EXPECT_NE(std::ranges::find(words, word), words.end()) << word;
    }
    EXPECT_EQ(std::ranges::find(words, "crate"), words.end());
}

TEST(RoomTyping, ALongEmptyStripIsAHallway)
{
    EXPECT_EQ(classifyRoom(table(), { "potted plant" }, 12.0, 1.8).type, "hallway");
    EXPECT_EQ(classifyRoom(table(), {}, 4.0, 4.0).type, "");
}

TEST(RoomTyping, AStripSixTimesLongerThanWideIsAHallwayWhateverStandsInIt)
{
    const RoomTypeTable types = table();
    EXPECT_EQ(
        classifyRoom(types, { "chair", "trash can", "book", "window" }, 11.9, 2.0).type,
        "hallway");
    // Only three and a half times longer: its objects decide.
    EXPECT_NE(classifyRoom(types, { "chair", "trash can", "book" }, 7.0, 2.0).type, "hallway");
}

TEST(RoomTyping, ObjectsRetypeADescribersRoomOnceTheyAreSureOfAnother)
{
    const RoomTyping office{ "office", 0.97 };
    EXPECT_TRUE(objectsRetype(office, { "storage room", 0.9 }, TypeSource::kDescriber, 0.8));
    EXPECT_FALSE(
        objectsRetype({ "office", 0.7 }, { "storage room", 0.9 }, TypeSource::kDescriber, 0.8));
    EXPECT_FALSE(objectsRetype(office, { "storage room", 0.99 }, TypeSource::kDescriber, 0.8));
    EXPECT_FALSE(objectsRetype(office, { "office", 0.6 }, TypeSource::kDescriber, 0.8));
    EXPECT_FALSE(objectsRetype(office, { "storage room", 0.5 }, TypeSource::kOperator, 0.8));
}

TEST(RoomTyping, ObjectsKeepTheirOwnConfidenceCurrent)
{
    const RoomTyping office{ "office", 0.97 };
    EXPECT_TRUE(objectsRetype(office, { "office", 0.6 }, TypeSource::kObjects, 0.8));
    EXPECT_TRUE(objectsRetype(office, {}, TypeSource::kNone, 0.8));
    EXPECT_FALSE(objectsRetype(office, office, TypeSource::kObjects, 0.8));
}

TEST(RoomTyping, SavesItsSourceAsTheWordToolsRead)
{
    for (const TypeSource source :
         { TypeSource::kNone, TypeSource::kObjects, TypeSource::kDescriber, TypeSource::kOperator })
    {
        EXPECT_EQ(typeSourceFrom(typeSourceName(source)), source);
    }
    EXPECT_EQ(typeSourceName(TypeSource::kOperator), "operator");
    EXPECT_EQ(typeSourceName(TypeSource::kNone), "");
    EXPECT_EQ(typeSourceFrom("an editor's typo"), TypeSource::kNone);
}

TEST(RoomTyping, CallsARoomByItsTypeUntilItIsNamed)
{
    EXPECT_EQ(canopy::roomWord("room C", "living_room"), "living room");
    EXPECT_EQ(canopy::roomWord("room 27", "office"), "office");
    EXPECT_EQ(canopy::roomWord("", "study"), "study");
    EXPECT_EQ(canopy::roomWord("Anna's room", "bedroom"), "Anna's room");
    EXPECT_EQ(canopy::roomWord("room C", ""), "room C");
}

TEST(RoomTyping, TellsAWarehouseFromAStoreroom)
{
    const RoomTypeTable types = table();
    EXPECT_EQ(
        classifyRoom(types, { "pallet rack", "pallet", "cardboard box", "forklift" }, 18.0, 12.0)
            .type,
        "warehouse");
    EXPECT_EQ(
        classifyRoom(types, { "cardboard box", "crate", "shelf" }, 4.0, 3.0).type,
        "storage room");
    EXPECT_EQ(
        classifyRoom(types, { "reception counter", "chair", "monitor" }, 5.0, 4.0).type,
        "reception");
}

}  // namespace
}  // namespace canopy
