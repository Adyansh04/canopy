/**
 * @file scene_graph.cpp
 * @brief The world's rooms and objects written as a scene graph in JSON.
 */

#include "canopy/store/scene_graph.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include "canopy/objects/object_search.hpp"

namespace canopy
{
namespace
{

using Json = nlohmann::ordered_json;

std::string stateName(ObjectState state)
{
    switch (state)
    {
        case ObjectState::kActive:
            return "active";
        case ObjectState::kStale:
            return "stale";
        case ObjectState::kRemoved:
            return "removed";
    }
    return "active";
}

}  // namespace

std::string sceneGraphJson(const WorldSnapshot& world, double now_s, std::string_view frame)
{
    const RoomModel& rooms = *world.rooms;
    std::set<int>    shown;
    for (const auto& object : world.objects)
    {
        if (world.shown(*object))
        {
            shown.insert(object->id);
        }
    }
    // Each shown object under the room its footprint's centre lies in.
    std::map<std::string, std::vector<std::string>> in_room;
    Json                                            objects = Json::array();
    for (const auto& object : world.objects)
    {
        if (!shown.contains(object->id))
        {
            continue;
        }
        const Room* room =
            rooms.byLabel(rooms.labelAt(object->box_centre.x(), object->box_centre.y()));
        const std::string room_id = room != nullptr ? room->id : std::string();
        if (room != nullptr)
        {
            in_room[room_id].push_back(objectId(object->id));
        }
        Json relations = Json::array();
        if (object->support != 0 && shown.contains(object->support))
        {
            relations.push_back({ { "relation", "on" }, { "object", objectId(object->support) } });
        }
        objects.push_back({
            { "id", objectId(object->id) },
            { "label", object->label() },
            { "name", object->name },
            { "room", room_id },
            { "state", stateName(object->state) },
            { "box",
              { { "centre",
                  { object->box_centre.x(),
                    object->box_centre.y(),
                    0.5 * (object->z_min + object->z_max) } },
                { "size",
                  { object->box_size.x(), object->box_size.y(), object->z_max - object->z_min } },
                { "yaw", object->box_yaw } } },
            { "existence", object->existence.probability(now_s) },
            { "observations", object->observations },
            { "last_seen", object->last_seen },
            { "relations", std::move(relations) },
        });
        if (!object->held_by.empty())
        {
            objects.back()["held_by"] = object->held_by;
        }
    }
    Json   room_list  = Json::array();
    double floor_area = 0.0;
    for (const Room& room : rooms.rooms())
    {
        floor_area += room.region.area;
        Json outline = Json::array();
        for (const cv::Point2d& corner : room.region.outline)
        {
            outline.push_back({ corner.x, corner.y });
        }
        Json                  doorways = Json::array();
        std::set<std::string> neighbours;
        for (const RegionContact& contact : room.region.contacts)
        {
            const Room* other = rooms.byLabel(contact.to_label);
            if (other == nullptr)
            {
                continue;
            }
            neighbours.insert(other->id);
            doorways.push_back({ { "to", other->id },
                                 { "at", { contact.x, contact.y } },
                                 { "width", contact.width } });
        }
        const auto here = in_room.find(room.id);
        room_list.push_back({
            { "id", room.id },
            { "name", room.name },
            { "type", room.type },
            { "type_confidence", room.type_confidence },
            { "area", room.region.area },
            { "centroid", { room.region.centroid_x, room.region.centroid_y } },
            { "outline", std::move(outline) },
            { "doorways", std::move(doorways) },
            { "neighbours", std::vector<std::string>(neighbours.begin(), neighbours.end()) },
            { "objects", here != in_room.end() ? here->second : std::vector<std::string>{} },
        });
    }
    const Json graph = {
        { "schema", std::string(kSceneGraphSchema) },
        { "frame", std::string(frame) },
        { "stamp", now_s },
        { "building",
          { { "floor_area", floor_area },
            { "room_count", room_list.size() },
            { "object_count", objects.size() } } },
        { "rooms", std::move(room_list) },
        { "objects", std::move(objects) },
    };
    // Labels and captions come from detectors, describers and editors: invalid UTF-8 in one is
    // replaced rather than thrown on, which would fail every save.
    return graph.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string writeSceneGraph(const std::filesystem::path& directory, std::string_view json)
{
    const std::filesystem::path path = directory / "scene_graph.json";
    const std::filesystem::path part = directory / "scene_graph.json.part";
    {
        std::ofstream file(part, std::ios::binary | std::ios::trunc);
        file.write(json.data(), static_cast<std::streamsize>(json.size()));
        if (!file)
        {
            return "cannot write " + part.string();
        }
    }
    std::error_code error;
    std::filesystem::rename(part, path, error);
    return error ? "cannot write " + path.string() + ": " + error.message() : std::string();
}

}  // namespace canopy
