/**
 * @file test_scene_graph.cpp
 * @brief The scene graph of the two rooms and their corridor: its rooms, their doorways both
 *        ways, the objects canopy shows with their rooms and what they rest on, and the whole
 *        checked against the schema canopy installs.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <vector>

#include "canopy/rooms/room_model.hpp"
#include "canopy/store/scene_graph.hpp"
#include "planner_world.hpp"

namespace canopy
{
namespace
{

using Json = nlohmann::json;

/// Problems of @p value against @p schema, for the keywords canopy's schema uses: $ref into
/// $defs, const, enum, type, required, properties, items, minItems, maxItems, minimum, maximum.
// NOLINTNEXTLINE(misc-no-recursion): as deep as the schema, which is four levels.
void check(
    const Json& value, const Json& schema, const Json& root, const std::string& path,
    std::vector<std::string>& problems)
{
    if (schema.contains("$ref"))
    {
        const std::string ref = schema["$ref"];
        check(value, root["$defs"][ref.substr(ref.rfind('/') + 1)], root, path, problems);
        return;
    }
    const auto fail = [&](const std::string& what) {
        problems.push_back(std::format("{}: {}", path, what));
    };
    if (schema.contains("const") && value != schema["const"])
    {
        fail(std::format("is not {}", schema["const"].dump()));
    }
    if (schema.contains("enum") && std::ranges::find(schema["enum"], value) == schema["enum"].end())
    {
        fail(std::format("{} is not one of {}", value.dump(), schema["enum"].dump()));
    }
    if (schema.contains("type"))
    {
        const std::string type = schema["type"];
        const bool        fits = (type == "object" && value.is_object()) ||
                          (type == "array" && value.is_array()) ||
                          (type == "string" && value.is_string()) ||
                          (type == "integer" && value.is_number_integer()) ||
                          (type == "number" && value.is_number());
        if (!fits)
        {
            fail(std::format("is not a {}", type));
            return;
        }
    }
    if (value.is_number())
    {
        if (schema.contains("minimum") && value.get<double>() < schema["minimum"].get<double>())
        {
            fail("is below its minimum");
        }
        if (schema.contains("maximum") && value.get<double>() > schema["maximum"].get<double>())
        {
            fail("is above its maximum");
        }
    }
    if (value.is_object())
    {
        for (const auto& key : schema.value("required", Json::array()))
        {
            if (!value.contains(key.get<std::string>()))
            {
                fail(std::format("lacks {}", key.get<std::string>()));
            }
        }
        // Held: items() refers into it, and a temporary would be gone before the loop ran.
        const Json properties = schema.value("properties", Json::object());
        for (const auto& [key, sub] : properties.items())
        {
            if (value.contains(key))
            {
                check(value[key], sub, root, std::format("{}.{}", path, key), problems);
            }
        }
    }
    if (value.is_array())
    {
        if (schema.contains("minItems") && value.size() < schema["minItems"].get<std::size_t>())
        {
            fail("has too few items");
        }
        if (schema.contains("maxItems") && value.size() > schema["maxItems"].get<std::size_t>())
        {
            fail("has too many items");
        }
        if (schema.contains("items"))
        {
            for (std::size_t i = 0; i < value.size(); ++i)
            {
                check(value[i], schema["items"], root, std::format("{}[{}]", path, i), problems);
            }
        }
    }
}

std::shared_ptr<MappedObject> thing(int id, const std::string& label, double x, double y)
{
    auto object          = std::make_shared<MappedObject>();
    object->id           = id;
    object->votes[label] = 1.0F;
    object->observations = 3;
    object->still_seen   = true;
    object->box_centre   = { x, y };
    object->box_size     = { 0.4, 0.4 };
    object->z_max        = 0.8;
    return object;
}

/// The two rooms and their corridor, with a table, a mug on it and a removed chair.
WorldSnapshot snapshotOf(const World& world)
{
    auto rooms = std::make_shared<RoomModel>();
    rooms->resegment(world.cells, world.geometry, {});
    WorldSnapshot snapshot;
    snapshot.geometry = world.geometry;
    snapshot.cells    = world.cells;
    snapshot.plan     = world.cells;
    snapshot.rooms    = rooms;
    auto mug          = thing(2, "mug", 2.6, 4.4);
    mug->support      = 1;
    auto chair        = thing(3, "chair", 7.5, 4.0);
    chair->state      = ObjectState::kRemoved;
    snapshot.objects  = { thing(1, "table", 2.6, 4.4), mug, chair };
    return snapshot;
}

struct Graph
{
    World         world    = twoRoomsAndACorridor();
    WorldSnapshot snapshot = snapshotOf(world);
    Json          json     = Json::parse(sceneGraphJson(snapshot, 10.0, "map"));

    [[nodiscard]] const Json& object(const std::string& id) const
    {
        for (const Json& entry : json["objects"])
        {
            if (entry["id"] == id)
            {
                return entry;
            }
        }
        static const Json none;
        return none;
    }
};

TEST(SceneGraph, NamesItsSchemaFrameAndEveryRoom)
{
    const Graph graph;
    EXPECT_EQ(graph.json["schema"], "canopy.scene_graph/1");
    EXPECT_EQ(graph.json["frame"], "map");
    EXPECT_EQ(graph.json["rooms"].size(), graph.snapshot.rooms->rooms().size());
    EXPECT_EQ(graph.json["building"]["room_count"], graph.json["rooms"].size());
    std::set<std::string> ids;
    for (const Json& room : graph.json["rooms"])
    {
        ids.insert(room["id"].get<std::string>());
        EXPECT_GT(room["area"].get<double>(), 0.0) << room["id"];
        EXPECT_GE(room["outline"].size(), 4U) << room["id"];
    }
    EXPECT_EQ(ids.size(), graph.json["rooms"].size());  // No two rooms share an id.
}

TEST(SceneGraph, ADoorwayIsAPathBothWays)
{
    const Graph                                   graph;
    std::set<std::pair<std::string, std::string>> links;
    for (const Json& room : graph.json["rooms"])
    {
        for (const Json& door : room["doorways"])
        {
            links.emplace(room["id"].get<std::string>(), door["to"].get<std::string>());
            EXPECT_THAT(room["neighbours"], ::testing::Contains(door["to"]));
        }
    }
    EXPECT_FALSE(links.empty());
    for (const auto& [from, to] : links)
    {
        EXPECT_TRUE(links.contains({ to, from })) << from << " -> " << to << " has no way back";
    }
}

TEST(SceneGraph, ALabelWithBrokenUtf8IsWrittenNotThrownOn)
{
    const World   world    = twoRoomsAndACorridor();
    WorldSnapshot snapshot = snapshotOf(world);
    snapshot.objects       = { thing(1, "mug\xC3", 2.6, 4.4) };  // A character cut short.
    std::string text;
    ASSERT_NO_THROW(text = sceneGraphJson(snapshot, 10.0, "map"));
    EXPECT_EQ(Json::parse(text)["objects"].size(), 1U);
}

TEST(SceneGraph, HoldsTheShownObjectsInTheirRoomsWithWhatTheyRestOn)
{
    const Graph graph;
    EXPECT_EQ(graph.json["objects"].size(), 2U);  // The removed chair is not shown.
    EXPECT_TRUE(graph.object("O3").is_null());
    const Json& mug   = graph.object("O2");
    const Json& table = graph.object("O1");
    ASSERT_FALSE(mug.is_null());
    EXPECT_EQ(mug["label"], "mug");
    EXPECT_EQ(mug["room"], table["room"]);
    EXPECT_FALSE(mug["room"].get<std::string>().empty());
    ASSERT_EQ(mug["relations"].size(), 1U);
    EXPECT_EQ(mug["relations"][0]["relation"], "on");
    EXPECT_EQ(mug["relations"][0]["object"], "O1");
    EXPECT_NEAR(mug["existence"].get<double>(), 1.0, 0.01);  // Certain at its first sighting.
    for (const Json& room : graph.json["rooms"])
    {
        if (room["id"] == mug["room"])
        {
            EXPECT_THAT(room["objects"], ::testing::UnorderedElementsAre("O1", "O2"));
        }
    }
}

TEST(SceneGraph, SaysWhoHoldsAnObject)
{
    const World   world    = twoRoomsAndACorridor();
    WorldSnapshot snapshot = snapshotOf(world);
    auto          mug      = thing(2, "mug", 2.6, 4.4);
    mug->held_by           = "robot";
    snapshot.objects[1]    = mug;
    const Json objects     = Json::parse(sceneGraphJson(snapshot, 10.0, "map"))["objects"];
    ASSERT_EQ(objects.size(), 2U);
    EXPECT_FALSE(objects[0].contains("held_by"));
    EXPECT_EQ(objects[1]["held_by"], "robot");
    EXPECT_TRUE(objects[1]["relations"].empty());
}

TEST(SceneGraph, MeetsTheSchemaCanopyInstalls)
{
    const Graph   graph;
    std::ifstream file(std::string(CANOPY_SCHEMA_DIR) + "/scene_graph.schema.json");
    ASSERT_TRUE(file.good());
    const Json               schema = Json::parse(file);
    std::vector<std::string> problems;
    check(graph.json, schema, schema, "$", problems);
    EXPECT_THAT(problems, ::testing::IsEmpty());
    // And the check would see a break: a room without its id.
    Json broken = graph.json;
    broken["rooms"][0].erase("id");
    problems.clear();
    check(broken, schema, schema, "$", problems);
    EXPECT_THAT(problems, ::testing::Contains(::testing::HasSubstr("lacks id")));
}

}  // namespace
}  // namespace canopy
