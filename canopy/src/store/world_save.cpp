/**
 * @file world_save.cpp
 * @brief Writing a world: world.yaml, objects.bin, coverage.bin, the floor plan and the crops.
 */

#include <yaml-cpp/yaml.h>

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#include "canopy/objects/object_search.hpp"
#include "canopy/store/detail/world_format.hpp"
#include "canopy/store/world_store.hpp"

namespace canopy
{

using detail::kCoverageVersion;
using detail::kMagic;
using detail::kVersion;

namespace
{

template <typename Layer>
void putLayer(std::ostream& out, const Layer& layer)
{
    out.write(
        reinterpret_cast<const char*>(layer.data()),
        static_cast<std::streamsize>(layer.size() * sizeof(typename Layer::value_type)));
}

const char* stateName(ObjectState state)
{
    switch (state)
    {
        case ObjectState::kStale:
            return "stale";
        case ObjectState::kRemoved:
            return "removed";
        default:
            return "active";
    }
}

template <typename T>
void put(std::ostream& out, const T& value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void putPlace(YAML::Emitter& yaml, const ExpectedPlace& place)
{
    yaml << YAML::Flow << YAML::BeginMap;
    yaml << YAML::Key << "why" << YAML::Value << std::string(whyName(place.why));
    yaml << YAML::Key << "centre" << YAML::Value << YAML::BeginSeq << place.box.centre.x()
         << place.box.centre.y() << YAML::EndSeq;
    if (place.room.empty())
    {
        yaml << YAML::Key << "size" << YAML::Value << YAML::BeginSeq << place.box.size.x()
             << place.box.size.y() << YAML::EndSeq;
        yaml << YAML::Key << "yaw" << YAML::Value << place.box.yaw;
        yaml << YAML::Key << "z" << YAML::Value << YAML::BeginSeq << place.z_min << place.z_max
             << YAML::EndSeq;
        yaml << YAML::Key << "support" << YAML::Value << place.support;
        if (place.support_at)
        {
            yaml << YAML::Key << "support_at" << YAML::Value << YAML::BeginSeq
                 << place.support_at->x() << place.support_at->y() << YAML::EndSeq;
        }
    }
    else
    {
        yaml << YAML::Key << "room" << YAML::Value << YAML::DoubleQuoted << place.room;
    }
    yaml << YAML::Key << "since" << YAML::Value << place.since;
    yaml << YAML::Key << "times" << YAML::Value << place.times;
    if (std::isfinite(place.last_empty))
    {
        yaml << YAML::Key << "last_empty" << YAML::Value << place.last_empty;
    }
    yaml << YAML::Key << "detail" << YAML::Value << YAML::DoubleQuoted << place.detail;
    yaml << YAML::EndMap;
}

/// Writes through a temporary file and renames it over @p path, so a crash leaves the old file.
std::string writeAtomically(
    const std::filesystem::path& path, const std::string& contents, std::ios::openmode mode)
{
    const std::filesystem::path temporary = path.string() + ".tmp";
    {
        std::ofstream out(temporary, mode | std::ios::trunc);
        if (!out)
        {
            return "cannot write " + temporary.string();
        }
        out << contents;
        if (!out)
        {
            return "failed writing " + temporary.string();
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    return error ? "cannot replace " + path.string() + ": " + error.message() : std::string{};
}

}  // namespace

std::string saveWorld(const std::string& directory, const SavedWorld& world)
{
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error)
    {
        return "cannot create " + directory + ": " + error.message();
    }
    const std::filesystem::path root(directory);

    YAML::Emitter yaml;
    yaml << YAML::BeginMap;
    yaml << YAML::Key << "version" << YAML::Value << kVersion;
    yaml << YAML::Key << "grid" << YAML::Value << YAML::Flow << YAML::BeginMap;
    yaml << YAML::Key << "resolution" << YAML::Value << world.geometry.resolution;
    yaml << YAML::Key << "origin_x" << YAML::Value << world.geometry.origin_x;
    yaml << YAML::Key << "origin_y" << YAML::Value << world.geometry.origin_y;
    yaml << YAML::Key << "width" << YAML::Value << world.geometry.width;
    yaml << YAML::Key << "height" << YAML::Value << world.geometry.height;
    yaml << YAML::EndMap;
    yaml << YAML::Key << "next_room" << YAML::Value << world.next_room;
    yaml << YAML::Key << "next_object" << YAML::Value << world.next_object;
    yaml << YAML::Key << "voxel" << YAML::Value << world.voxel;
    yaml << YAML::Key << "words" << YAML::Value << YAML::Flow << YAML::BeginSeq;
    for (const std::string& word : world.words)
    {
        yaml << YAML::DoubleQuoted << word;
    }
    yaml << YAML::EndSeq;
    yaml << YAML::Key << "saved" << YAML::Value << YAML::Flow << YAML::BeginMap;
    yaml << YAML::Key << "stamp" << YAML::Value << world.saved_stamp_s;
    yaml << YAML::Key << "wall" << YAML::Value << world.saved_wall_s;
    yaml << YAML::EndMap;
    yaml << YAML::Key << "rooms" << YAML::Value << YAML::BeginSeq;
    for (const RoomRecord& room : world.rooms)
    {
        yaml << YAML::Flow << YAML::BeginMap;
        yaml << YAML::Key << "id" << YAML::Value << YAML::DoubleQuoted << room.id;
        yaml << YAML::Key << "name" << YAML::Value << YAML::DoubleQuoted << room.name;
        yaml << YAML::Key << "type" << YAML::Value << YAML::DoubleQuoted << room.type;
        yaml << YAML::Key << "type_confidence" << YAML::Value << room.type_confidence;
        yaml << YAML::Key << "type_source" << YAML::Value << YAML::DoubleQuoted
             << std::string(typeSourceName(room.type_source));
        yaml << YAML::Key << "x" << YAML::Value << room.x;
        yaml << YAML::Key << "y" << YAML::Value << room.y;
        yaml << YAML::Key << "checked" << YAML::Value << room.checked;
        yaml << YAML::Key << "outline" << YAML::Value << YAML::BeginSeq;
        for (const Eigen::Vector2d& point : room.outline)
        {
            yaml << YAML::BeginSeq << point.x() << point.y() << YAML::EndSeq;
        }
        yaml << YAML::EndSeq;
        yaml << YAML::EndMap;
    }
    yaml << YAML::EndSeq;
    yaml << YAML::Key << "room_cuts" << YAML::Value << YAML::Flow << YAML::BeginSeq;
    for (const RoomCut& cut : world.room_cuts)
    {
        yaml << YAML::BeginSeq << cut.at.x() << cut.at.y() << cut.across.x() << cut.across.y()
             << YAML::EndSeq;
    }
    yaml << YAML::EndSeq;
    yaml << YAML::Key << "objects" << YAML::Value << YAML::BeginSeq;
    for (const MappedObject& object : world.objects)
    {
        yaml << YAML::BeginMap;
        yaml << YAML::Key << "id" << YAML::Value << object.id;
        yaml << YAML::Key << "label" << YAML::Value << YAML::DoubleQuoted << object.label();
        yaml << YAML::Key << "votes" << YAML::Value << YAML::Flow << YAML::BeginMap;
        for (const auto& [label, weight] : object.votes)
        {
            yaml << YAML::Key << YAML::DoubleQuoted << label << YAML::Value << weight;
        }
        yaml << YAML::EndMap;
        yaml << YAML::Key << "name" << YAML::Value << YAML::DoubleQuoted << object.name;
        yaml << YAML::Key << "caption" << YAML::Value << YAML::DoubleQuoted << object.caption;
        if (!object.other_names.empty())
        {
            yaml << YAML::Key << "other_names" << YAML::Value << YAML::Flow << YAML::DoubleQuoted
                 << object.other_names;
        }
        yaml << YAML::Key << "centre" << YAML::Value << YAML::Flow << YAML::BeginSeq
             << object.box_centre.x() << object.box_centre.y() << YAML::EndSeq;
        yaml << YAML::Key << "size" << YAML::Value << YAML::Flow << YAML::BeginSeq
             << object.box_size.x() << object.box_size.y() << object.height() << YAML::EndSeq;
        yaml << YAML::Key << "yaw" << YAML::Value << object.box_yaw;
        yaml << YAML::Key << "observations" << YAML::Value << object.observations;
        yaml << YAML::Key << "first_seen" << YAML::Value << object.first_seen;
        yaml << YAML::Key << "last_seen" << YAML::Value << object.last_seen;
        const ExistenceBelief::State belief = object.existence.state();
        yaml << YAML::Key << "existence" << YAML::Value << YAML::Flow << YAML::BeginMap << YAML::Key
             << "probability" << YAML::Value << belief.probability << YAML::Key << "updated"
             << YAML::Value << belief.updated << YAML::Key << "last_detected" << YAML::Value
             << belief.last_detected << YAML::Key << "last_absent" << YAML::Value
             << belief.last_absent << YAML::Key << "first_absent" << YAML::Value
             << belief.first_absent << YAML::EndMap;
        yaml << YAML::Key << "top_seen" << YAML::Value << object.top_seen;
        yaml << YAML::Key << "still_seen" << YAML::Value << object.still_seen;
        yaml << YAML::Key << "state" << YAML::Value << stateName(object.state);
        yaml << YAML::Key << "best_view_score" << YAML::Value << object.best_view_score;
        yaml << YAML::Key << "operator_label" << YAML::Value << YAML::DoubleQuoted
             << object.operator_label;
        yaml << YAML::Key << "operator_named" << YAML::Value << object.operator_named;
        yaml << YAML::Key << "removed_by" << YAML::Value << YAML::DoubleQuoted << object.removed_by;
        if (!object.held_by.empty())
        {
            yaml << YAML::Key << "held_by" << YAML::Value << YAML::DoubleQuoted << object.held_by;
        }
        if (!object.expected.empty())
        {
            yaml << YAML::Key << "expected" << YAML::Value << YAML::BeginSeq;
            for (const ExpectedPlace& place : object.expected)
            {
                putPlace(yaml, place);
            }
            yaml << YAML::EndSeq;
        }
        if (!object.may_be.empty())
        {
            yaml << YAML::Key << "may_be" << YAML::Value << YAML::Flow << object.may_be;
        }
        if (object.look.stamp > 0.0)
        {
            yaml << YAML::Key << "look" << YAML::Value << YAML::Flow << YAML::BeginMap;
            yaml << YAML::Key << "t" << YAML::Value << object.look.stamp;
            yaml << YAML::Key << "shown" << YAML::Value << object.look.shown;
            yaml << YAML::Key << "hidden" << YAML::Value << object.look.hidden;
            yaml << YAML::Key << "behind" << YAML::Value << object.look.behind << YAML::EndMap;
        }
        if (!object.words.empty())
        {
            yaml << YAML::Key << "words" << YAML::Value << YAML::DoubleQuoted << object.words;
        }
        if (object.colour)
        {
            yaml << YAML::Key << "colour" << YAML::Value << YAML::Flow << YAML::BeginSeq;
            for (const float share : *object.colour)
            {
                yaml << share;
            }
            yaml << YAML::EndSeq;
        }
        yaml << YAML::Key << "box_pinned" << YAML::Value << object.box_pinned;
        yaml << YAML::Key << "checked" << YAML::Value << object.checked;
        yaml << YAML::EndMap;
    }
    yaml << YAML::EndSeq;
    yaml << YAML::Key << "told" << YAML::Value << YAML::BeginSeq;
    for (const ToldThing& thing : world.told)
    {
        yaml << YAML::BeginMap << YAML::Key << "words" << YAML::Value << YAML::DoubleQuoted
             << thing.words << YAML::Key << "places" << YAML::Value << YAML::BeginSeq;
        for (const ExpectedPlace& place : thing.places)
        {
            putPlace(yaml, place);
        }
        yaml << YAML::EndSeq << YAML::EndMap;
    }
    yaml << YAML::EndSeq;
    yaml << YAML::Key << "told_apart" << YAML::Value << YAML::Flow << YAML::BeginSeq;
    for (const auto& [one, other] : world.told_apart)
    {
        yaml << YAML::BeginSeq << one << other << YAML::EndSeq;
    }
    yaml << YAML::EndSeq;
    yaml << YAML::Key << "events" << YAML::Value << YAML::BeginSeq;
    for (const ObjectEvent& event : world.events)
    {
        yaml << YAML::Flow << YAML::BeginMap;
        yaml << YAML::Key << "t" << YAML::Value << event.stamp;
        yaml << YAML::Key << "id" << YAML::Value << event.id;
        yaml << YAML::Key << "kind" << YAML::Value << std::string(kindName(event.kind));
        yaml << YAML::Key << "label" << YAML::Value << YAML::DoubleQuoted << event.label;
        yaml << YAML::Key << "at" << YAML::Value << YAML::BeginSeq << event.at.x() << event.at.y()
             << YAML::EndSeq;
        if (event.other != 0)
        {
            yaml << YAML::Key << "other" << YAML::Value << event.other;
        }
        if (!event.detail.empty())
        {
            yaml << YAML::Key << "detail" << YAML::Value << YAML::DoubleQuoted << event.detail;
        }
        if (event.from)
        {
            yaml << YAML::Key << "from" << YAML::Value << YAML::BeginSeq << event.from->x()
                 << event.from->y() << YAML::EndSeq;
        }
        yaml << YAML::EndMap;
    }
    yaml << YAML::EndSeq;
    yaml << YAML::EndMap;

    std::ostringstream objects(std::ios::binary);
    put(objects, kMagic);
    put(objects, kVersion);
    put(objects, static_cast<std::uint32_t>(world.objects.size()));
    for (const MappedObject& object : world.objects)
    {
        put(objects, static_cast<std::int32_t>(object.id));
        put(objects, static_cast<std::uint32_t>(object.voxels.size()));
        objects.write(
            reinterpret_cast<const char*>(object.voxels.data()),
            static_cast<std::streamsize>(object.voxels.size() * sizeof(std::uint64_t)));
        put(objects, static_cast<std::uint32_t>(object.embedding.size()));
        put(objects, static_cast<std::int32_t>(object.embedding_count));
        objects.write(
            reinterpret_cast<const char*>(object.embedding.data()),
            static_cast<std::streamsize>(object.embedding.size() * sizeof(float)));
    }
    // After the objects, where a reader that does not know of them stops: each one's views.
    for (const MappedObject& object : world.objects)
    {
        for (const Embedding& view : object.views)
        {
            put(objects, static_cast<std::int32_t>(object.id));
            put(objects, static_cast<std::uint32_t>(view.size()));
            objects.write(
                reinterpret_cast<const char*>(view.data()),
                static_cast<std::streamsize>(view.size() * sizeof(float)));
        }
    }
    std::ostringstream coverage(std::ios::binary);
    put(coverage, kMagic);
    put(coverage, kCoverageVersion);
    put(coverage, static_cast<std::uint32_t>(world.cells.size()));
    for (const auto* layer :
         { &world.cells, &world.plan, &world.quality, &world.surface_quality, &world.flags })
    {
        if (layer->size() != world.cells.size())
        {
            return "coverage layers differ in size";
        }
        putLayer(coverage, *layer);
    }
    for (const auto* layer : { &world.structure_hits, &world.band_clear })
    {
        if (layer->size() != world.cells.size())
        {
            return "coverage layers differ in size";
        }
        putLayer(coverage, *layer);
    }
    put(coverage, world.seen_origin_s);
    const std::vector<float> never(world.cells.size(), -std::numeric_limits<float>::infinity());
    for (const auto* layer : { &world.seen_at, &world.surface_seen_at })
    {
        if (!layer->empty() && layer->size() != world.cells.size())
        {
            return "coverage layers differ in size";
        }
        putLayer(coverage, layer->empty() ? never : *layer);
    }

    // world.yaml last: it names the objects, so a save cut short leaves the old names over new
    // voxels rather than names with none.
    std::string failure =
        writeAtomically(root / "objects.bin", objects.str(), std::ios::out | std::ios::binary);
    if (failure.empty())
    {
        failure =
            writeAtomically(root / "coverage.bin", coverage.str(), std::ios::out | std::ios::binary);
    }
    if (failure.empty())
    {
        failure =
            writeAtomically(root / "world.yaml", std::string(yaml.c_str()) + "\n", std::ios::out);
    }
    return failure;
}

std::string saveOccupancy(
    const std::string& directory, const std::string& name, const cv::Mat& cells,
    const GridGeometry& geometry)
{
    if (cells.type() != CV_8UC1 || cells.rows != geometry.height || cells.cols != geometry.width)
    {
        return "the map's cells do not match its size";
    }
    const std::filesystem::path root(directory);
    std::error_code             error;
    std::filesystem::create_directories(root, error);
    if (error)
    {
        return "cannot create " + directory + ": " + error.message();
    }
    // map_saver's trinary encoding: free white, occupied black, unknown the grey it reads back.
    std::string image =
        "P5\n" + std::to_string(geometry.width) + " " + std::to_string(geometry.height) + "\n255\n";
    const std::size_t header = image.size();
    image.resize(header + geometry.cellCount());
    for (int y = 0; y < geometry.height; ++y)
    {
        // PGM rows run from the top, the map's highest y.
        const std::size_t row =
            header + (static_cast<std::size_t>(geometry.height - 1 - y) * geometry.width);
        const auto* cell = cells.ptr<std::uint8_t>(y);
        for (int x = 0; x < geometry.width; ++x)
        {
            image[row + static_cast<std::size_t>(x)] =
                static_cast<char>(cell[x] == kFree ? 254 : (cell[x] == kOccupied ? 0 : 205));
        }
    }
    std::string failure =
        writeAtomically(root / (name + ".pgm"), image, std::ios::out | std::ios::binary);
    if (!failure.empty())
    {
        return failure;
    }
    std::ostringstream yaml;
    yaml.precision(9);
    yaml
        << "image: " << name << ".pgm\nmode: trinary\nresolution: " << geometry.resolution
        << "\norigin: [" << geometry.origin_x << ", " << geometry.origin_y
        << ", 0]\nnegate: 0\n"
        // 205 reads back as occupancy 0.196; a free threshold above it would serve unknown as free.
        << "occupied_thresh: 0.65\nfree_thresh: 0.196\n";
    return writeAtomically(root / (name + ".yaml"), yaml.str(), std::ios::out);
}

std::string saveCrops(const std::string& directory, const Crops& crops)
{
    const std::filesystem::path folder = std::filesystem::path(directory) / "crops";
    std::error_code             error;
    std::filesystem::create_directories(folder, error);
    if (error)
    {
        return "cannot create " + folder.string() + ": " + error.message();
    }
    // Only objects that still exist: a merged or pruned one's crop would show beside nothing.
    for (const auto& entry : std::filesystem::directory_iterator(folder, error))
    {
        const std::string stem = entry.path().stem().string();
        int               id   = 0;
        if (stem.size() > 1 && stem[0] == 'O' &&
            std::from_chars(stem.data() + 1, stem.data() + stem.size(), id).ec == std::errc{} &&
            !crops.contains(id))
        {
            std::filesystem::remove(entry.path(), error);
        }
    }
    for (const auto& [id, jpeg] : crops)
    {
        std::ofstream out(folder / (objectId(id) + ".jpg"), std::ios::binary | std::ios::trunc);
        out.write(
            reinterpret_cast<const char*>(jpeg->data()),
            static_cast<std::streamsize>(jpeg->size()));
        if (!out)
        {
            return "cannot write the crop of " + objectId(id);
        }
    }
    return {};
}

void forgetCrops(const std::string& directory, const std::vector<int>& ids)
{
    for (const int id : ids)
    {
        std::error_code ignored;
        std::filesystem::remove(
            std::filesystem::path(directory) / "crops" / (objectId(id) + ".jpg"),
            ignored);
    }
}

}  // namespace canopy
