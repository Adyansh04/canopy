/**
 * @file world_load.cpp
 * @brief Reading a world back, refusing files that are damaged or do not fit.
 */

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "canopy/objects/object_search.hpp"
#include "canopy/store/detail/world_format.hpp"
#include "canopy/store/world_store.hpp"

namespace canopy
{

using detail::kCoverageVersion;
using detail::kMagic;
using detail::kRetiredMagic;
using detail::kVersion;

namespace
{

/// What a world saved in the retired format needs: appended to the file's name.
constexpr const char* kRetiredFormat =
    " is in the retired G1WM format: run canopy's scripts/upgrade_world.py on the world "
    "directory once";

/// More cells than any saved map holds (a 1 km square of 5 cm cells), so a damaged size is refused.
constexpr std::int64_t kMaxCells = 400'000'000;

/// Whether @p bytes more remain in @p in: a count read from a damaged file must not size an
/// allocation.
bool fits(std::istream& in, std::uint64_t bytes)
{
    const std::istream::pos_type here = in.tellg();
    in.seekg(0, std::ios::end);
    const std::istream::pos_type end = in.tellg();
    in.seekg(here);
    return here != std::istream::pos_type(-1) && end >= here &&
           bytes <= static_cast<std::uint64_t>(end - here);
}

template <typename Layer>
void getLayer(std::istream& in, Layer& layer, std::uint32_t cells)
{
    if (!fits(in, std::uint64_t{ cells } * sizeof(typename Layer::value_type)))
    {
        in.setstate(std::ios::failbit);
        return;
    }
    layer.resize(cells);
    in.read(
        reinterpret_cast<char*>(layer.data()),
        static_cast<std::streamsize>(layer.size() * sizeof(typename Layer::value_type)));
}

ObjectState stateOf(const std::string& name)
{
    if (name == "stale")
    {
        return ObjectState::kStale;
    }
    return name == "removed" ? ObjectState::kRemoved : ObjectState::kActive;
}

RoomOutline outlineFrom(const YAML::Node& corners)
{
    RoomOutline outline;
    for (const YAML::Node& corner : corners)
    {
        outline.emplace_back(corner[0].as<double>(), corner[1].as<double>());
    }
    return outline;
}

/// An expected place as saved; nullopt for a reason this build does not know, from a newer one.
std::optional<ExpectedPlace> placeFrom(const YAML::Node& node)
{
    const auto why = whyNamed(node["why"].as<std::string>(""));
    if (!why)
    {
        return std::nullopt;
    }
    ExpectedPlace place;
    place.why        = *why;
    place.room       = node["room"].as<std::string>("");
    place.box.centre = { node["centre"][0].as<double>(), node["centre"][1].as<double>() };
    if (place.room.empty())
    {
        place.box.size = { node["size"][0].as<double>(), node["size"][1].as<double>() };
        place.box.yaw  = node["yaw"].as<double>(0.0);
        place.z_min    = node["z"][0].as<double>();
        place.z_max    = node["z"][1].as<double>();
        place.support  = node["support"].as<int>(0);
        if (const YAML::Node at = node["support_at"])
        {
            place.support_at.emplace(at[0].as<double>(), at[1].as<double>());
        }
    }
    place.since      = node["since"].as<double>(0.0);
    place.times      = node["times"].as<int>(1);
    place.last_empty = node["last_empty"].as<double>(place.last_empty);
    place.detail     = node["detail"].as<std::string>("");
    return place;
}

/// The place of an object that worlds from before expected places mark as `placed`: where a hand
/// put it down, unseen since, is where its box was saved.
ExpectedPlace putDownAt(const YAML::Node& object, double since)
{
    ExpectedPlace place;
    place.why   = ExpectedPlace::Why::kPutDown;
    place.box   = { { object["centre"][0].as<double>(), object["centre"][1].as<double>() },
                    { object["size"][0].as<double>(), object["size"][1].as<double>() },
                    object["yaw"].as<double>(0.0) };
    place.z_max = object["size"][2].as<double>();
    place.since = since;
    return place;
}

template <typename T>
bool get(std::istream& in, T& value)
{
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(in);
}

}  // namespace

bool worldFits(
    const SavedWorld& world, const cv::Mat& cells, const GridGeometry& geometry,
    double min_agreement)
{
    const GridGeometry& saved = world.geometry;
    if (saved.width != geometry.width || saved.height != geometry.height ||
        std::abs(saved.resolution - geometry.resolution) > 1e-6 ||
        std::abs(saved.origin_x - geometry.origin_x) > 0.01 ||
        std::abs(saved.origin_y - geometry.origin_y) > 0.01 ||
        world.cells.size() != geometry.cellCount() || cells.empty())
    {
        return false;
    }
    const cv::Mat now        = surfacesOnly(cells);
    const auto    agree_with = [&](const std::vector<std::uint8_t>& classes) {
        const cv::Mat then = cv::Mat(classes).reshape(1, geometry.height);
        return cv::countNonZero(surfacesOnly(then) == now) >=
               min_agreement * static_cast<double>(classes.size());
    };
    return agree_with(world.cells) ||
           (world.plan.size() == world.cells.size() && agree_with(world.plan));
}

std::optional<SavedWorld> readWorld(const std::string& directory, std::string& error)
{
    const std::filesystem::path root(directory);
    SavedWorld                  world;
    std::map<int, std::size_t>  slot_of;
    try
    {
        const YAML::Node yaml = YAML::LoadFile((root / "world.yaml").string());
        if (yaml["version"].as<std::uint32_t>(0) != kVersion)
        {
            error = "world.yaml has an unknown version";
            return std::nullopt;
        }
        const YAML::Node grid        = yaml["grid"];
        world.geometry               = { grid["resolution"].as<double>(),
                                         grid["origin_x"].as<double>(),
                                         grid["origin_y"].as<double>(),
                                         grid["width"].as<int>(),
                                         grid["height"].as<int>() };
        const GridGeometry& geometry = world.geometry;
        if (const YAML::Node saved = yaml["saved"])
        {
            world.saved_stamp_s = saved["stamp"].as<double>(0.0);
            world.saved_wall_s  = saved["wall"].as<double>(0.0);
        }
        if (!std::isfinite(geometry.resolution) || geometry.resolution <= 0.0 ||
            !std::isfinite(geometry.origin_x) || !std::isfinite(geometry.origin_y) ||
            geometry.width <= 0 || geometry.height <= 0 ||
            std::int64_t{ geometry.width } * geometry.height > kMaxCells)
        {
            error = "world.yaml has an impossible grid";
            return std::nullopt;
        }
        world.next_room   = yaml["next_room"].as<int>(1);
        world.next_object = yaml["next_object"].as<int>(1);
        for (const YAML::Node& word : yaml["words"])
        {
            world.words.push_back(word.as<std::string>(""));
        }
        world.voxel = yaml["voxel"].as<double>(0.0);
        for (const YAML::Node& cut : yaml["room_cuts"])
        {
            world.room_cuts.push_back({ .at     = { cut[0].as<double>(), cut[1].as<double>() },
                                        .across = { cut[2].as<double>(), cut[3].as<double>() } });
        }
        for (const YAML::Node& room : yaml["rooms"])
        {
            RoomRecord record;
            record.id              = room["id"].as<std::string>();
            record.name            = room["name"].as<std::string>("");
            record.type            = room["type"].as<std::string>("");
            record.type_confidence = room["type_confidence"].as<double>(0.0);
            record.type_source     = typeSourceFrom(room["type_source"].as<std::string>(""));
            record.x               = room["x"].as<double>(0.0);
            record.y               = room["y"].as<double>(0.0);
            record.checked         = room["checked"].as<bool>(false);
            record.drawn           = outlineFrom(room["drawn"]);
            record.outline         = outlineFrom(room["outline"]);
            world.rooms.push_back(std::move(record));
        }
        for (const YAML::Node& node : yaml["objects"])
        {
            MappedObject object;
            object.id = node["id"].as<int>();
            for (const auto& vote : node["votes"])
            {
                object.votes[vote.first.as<std::string>()] = vote.second.as<float>();
            }
            object.name    = node["name"].as<std::string>("");
            object.caption = node["caption"].as<std::string>("");
            object.other_names =
                node["other_names"].as<std::vector<std::string>>(std::vector<std::string>{});
            object.observations = node["observations"].as<int>(0);
            object.first_seen   = node["first_seen"].as<double>(0.0);
            object.last_seen    = node["last_seen"].as<double>(0.0);
            object.top_seen     = node["top_seen"].as<bool>(false);
            object.whole        = node["whole"].as<bool>(false);
            // Worlds from before it was saved: its own place, which tells nothing.
            const YAML::Node from = node["seen_from"] ? node["seen_from"] : node["centre"];
            object.seen_from      = { from[0].as<double>(), from[1].as<double>() };
            object.still_seen     = node["still_seen"].as<bool>(true);
            // In a hand when it was saved, and that hand may have let go since: it is looked for
            // again, as one gone from where it was picked.
            const bool held = !node["held_by"].as<std::string>("").empty();
            object.state =
                held ? ObjectState::kStale : stateOf(node["state"].as<std::string>("active"));
            if (const YAML::Node belief = node["existence"]; belief && !held)
            {
                object.existence = ExistenceBelief::restored(
                    {},
                    { .probability   = belief["probability"].as<double>(1.0),
                      .updated       = belief["updated"].as<double>(object.last_seen),
                      .last_detected = belief["last_detected"].as<double>(object.last_seen),
                      .last_absent   = belief["last_absent"].as<double>(object.last_seen - 1.0),
                      .first_absent  = belief["first_absent"].as<double>(-1.0) });
            }
            else
            {
                // No belief to go by: as sure as its state says, as of its last sighting.
                const double probability = object.state == ObjectState::kActive ? 1.0 :
                                           object.state == ObjectState::kStale  ? 0.2 :
                                                                                  0.0;
                object.existence         = ExistenceBelief::restored(
                    {},
                    { .probability   = probability,
                              .updated       = object.last_seen,
                              .last_detected = object.last_seen,
                              .last_absent   = object.state == ObjectState::kActive ?
                                                   object.last_seen - 1.0 :
                                                   object.last_seen + 1e-3 });
            }
            object.best_view_score = node["best_view_score"].as<double>(0.0);
            object.operator_label  = node["operator_label"].as<std::string>("");
            object.operator_named  = node["operator_named"].as<bool>(false);
            object.removed_by      = node["removed_by"].as<std::string>("");
            object.words           = node["words"].as<std::string>("");
            if (const YAML::Node shares = node["colour"];
                shares && shares.size() == std::tuple_size_v<ColourSignature>)
            {
                ColourSignature colour{};
                std::ranges::transform(shares, colour.begin(), [](const YAML::Node& share) {
                    return share.as<float>(0.0F);
                });
                object.colour = colour;
            }
            if (const YAML::Node look = node["look"])
            {
                object.look = { .stamp  = look["t"].as<double>(0.0),
                                .shown  = look["shown"].as<float>(0.0F),
                                .hidden = look["hidden"].as<float>(0.0F),
                                .behind = look["behind"].as<int>(0) };
            }
            object.may_be = node["may_be"].as<std::vector<int>>(std::vector<int>{});
            for (const YAML::Node& place : node["expected"])
            {
                if (auto read = placeFrom(place))
                {
                    object.expected.push_back(std::move(*read));
                }
            }
            if (node["placed"].as<bool>(false))
            {
                object.expected.push_back(putDownAt(node, object.last_seen));
            }
            // Restored, the newest counted sighting is the last seen.
            if (object.observations > 0)
            {
                object.sighting_stamps = { object.last_seen };
            }
            // In a hand, its box was saved where that hand was.
            object.box_pinned = !held && node["box_pinned"].as<bool>(false);
            object.checked    = node["checked"].as<bool>(false);
            if (object.box_pinned)
            {
                // Its saved box is the operator's, and restore() keeps it.
                object.box_centre = { node["centre"][0].as<double>(),
                                      node["centre"][1].as<double>() };
                object.box_size   = { node["size"][0].as<double>(), node["size"][1].as<double>() };
                object.box_yaw    = node["yaw"].as<double>(0.0);
            }
            slot_of[object.id] = world.objects.size();
            world.objects.push_back(std::move(object));
        }
        for (const YAML::Node& node : yaml["told"])
        {
            ToldThing thing{ .words = node["words"].as<std::string>(""), .places = {} };
            for (const YAML::Node& place : node["places"])
            {
                if (auto read = placeFrom(place))
                {
                    thing.places.push_back(std::move(*read));
                }
            }
            world.told.push_back(std::move(thing));
        }
        for (const YAML::Node& pair : yaml["told_apart"])
        {
            world.told_apart.emplace(pair[0].as<int>(), pair[1].as<int>());
        }
        for (const YAML::Node& pair : yaml["open_between"])
        {
            world.open_between.emplace(pair[0].as<int>(), pair[1].as<int>());
        }
        for (const YAML::Node& node : yaml["events"])
        {
            const auto kind = kindNamed(node["kind"].as<std::string>(""));
            if (!kind)
            {
                continue;  // A kind this build does not know, from a newer one.
            }
            world.events.push_back(
                { .stamp  = node["t"].as<double>(0.0),
                  .id     = node["id"].as<int>(0),
                  .kind   = *kind,
                  .label  = node["label"].as<std::string>(""),
                  .at     = { node["at"][0].as<double>(0.0), node["at"][1].as<double>(0.0) },
                  .other  = node["other"].as<int>(0),
                  .detail = node["detail"].as<std::string>(""),
                  .from   = node["from"] ? std::optional(Eigen::Vector2d(
                                             node["from"][0].as<double>(0.0),
                                             node["from"][1].as<double>(0.0))) :
                                           std::nullopt,
                  .source = kNoSource });
        }
    }
    catch (const YAML::Exception& exception)
    {
        error = std::string("world.yaml: ") + exception.what();
        return std::nullopt;
    }

    std::ifstream objects(root / "objects.bin", std::ios::binary);
    std::uint32_t magic   = 0;
    std::uint32_t version = 0;
    std::uint32_t count   = 0;
    if (!get(objects, magic) || !get(objects, version) || !get(objects, count) || magic != kMagic ||
        version != kVersion)
    {
        error = magic == kRetiredMagic ? std::string("objects.bin") + kRetiredFormat :
                                         "objects.bin is missing or not a world file";
        return std::nullopt;
    }
    for (std::uint32_t i = 0; i < count; ++i)
    {
        std::int32_t  id         = 0;
        std::uint32_t voxels     = 0;
        std::uint32_t dimensions = 0;
        std::int32_t  embedded   = 0;
        if (!get(objects, id) || !get(objects, voxels))
        {
            error = "objects.bin is truncated";
            return std::nullopt;
        }
        if (!fits(objects, std::uint64_t{ voxels } * sizeof(std::uint64_t)))
        {
            error = "objects.bin is truncated";
            return std::nullopt;
        }
        std::vector<std::uint64_t> keys(voxels);
        objects.read(
            reinterpret_cast<char*>(keys.data()),
            static_cast<std::streamsize>(voxels * sizeof(std::uint64_t)));
        if (!get(objects, dimensions) || !get(objects, embedded))
        {
            error = "objects.bin is truncated";
            return std::nullopt;
        }
        if (!fits(objects, std::uint64_t{ dimensions } * sizeof(float)))
        {
            error = "objects.bin is truncated";
            return std::nullopt;
        }
        Embedding embedding(dimensions);
        objects.read(
            reinterpret_cast<char*>(embedding.data()),
            static_cast<std::streamsize>(dimensions * sizeof(float)));
        if (!objects)
        {
            error = "objects.bin is truncated";
            return std::nullopt;
        }
        const auto slot = slot_of.find(id);
        if (slot == slot_of.end())
        {
            continue;
        }
        MappedObject& object   = world.objects[slot->second];
        object.voxels          = std::move(keys);
        object.embedding       = std::move(embedding);
        object.embedding_count = embedded;
    }
    // The views after them; none in worlds from before they were kept.
    for (std::int32_t id = 0; get(objects, id);)
    {
        std::uint32_t dimensions = 0;
        if (!get(objects, dimensions) || !fits(objects, std::uint64_t{ dimensions } * sizeof(float)))
        {
            error = "objects.bin is truncated";
            return std::nullopt;
        }
        Embedding view(dimensions);
        objects.read(
            reinterpret_cast<char*>(view.data()),
            static_cast<std::streamsize>(dimensions * sizeof(float)));
        if (const auto slot = slot_of.find(id); slot != slot_of.end())
        {
            world.objects[slot->second].views.push_back(std::move(view));
        }
    }
    // One named in world.yaml with nothing in objects.bin is nowhere, and never missed.
    std::erase_if(world.objects, [](const MappedObject& object) { return object.voxels.empty(); });

    std::ifstream coverage(root / "coverage.bin", std::ios::binary);
    std::uint32_t cells = 0;
    if (!get(coverage, magic) || !get(coverage, version) || !get(coverage, cells) ||
        magic != kMagic || version < 1 || version > kCoverageVersion)
    {
        error = magic == kRetiredMagic ? std::string("coverage.bin") + kRetiredFormat :
                                         "coverage.bin is missing or not a world file";
        return std::nullopt;
    }
    if (version == 1)
    {
        std::vector<std::uint8_t> directions;
        for (auto* layer :
             { &world.cells, &world.quality, &world.surface_quality, &world.flags, &directions })
        {
            getLayer(coverage, *layer, cells);
        }
    }
    else
    {
        for (auto* layer :
             { &world.cells, &world.plan, &world.quality, &world.surface_quality, &world.flags })
        {
            getLayer(coverage, *layer, cells);
        }
        getLayer(coverage, world.structure_hits, cells);
        getLayer(coverage, world.band_clear, cells);
    }
    if (version >= 3)
    {
        get(coverage, world.seen_origin_s);
        getLayer(coverage, world.seen_at, cells);
        getLayer(coverage, world.surface_seen_at, cells);
    }
    if (!coverage)
    {
        error = "coverage.bin is truncated";
        return std::nullopt;
    }
    return world;
}

std::optional<SavedWorld> loadWorld(const std::string& directory, std::string& error)
{
    // Callers run in service callbacks and at start-up: a damaged file comes back as an error.
    try
    {
        return readWorld(directory, error);
    }
    catch (const std::exception& exception)
    {
        error = std::string("the world files: ") + exception.what();
        return std::nullopt;
    }
}

Crops loadCrops(const std::string& directory, const std::vector<int>& ids)
{
    Crops crops;
    for (const int id : ids)
    {
        std::ifstream in(
            std::filesystem::path(directory) / "crops" / (objectId(id) + ".jpg"),
            std::ios::binary);
        if (in)
        {
            crops[id] = std::make_shared<const std::vector<std::uint8_t>>(
                std::istreambuf_iterator<char>(in),
                std::istreambuf_iterator<char>());
        }
    }
    return crops;
}

}  // namespace canopy
