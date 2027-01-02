/**
 * @file test_world_store.cpp
 * @brief Saving and loading a world, refusing damaged files, the stamp and the crops.
 */

#include <gmock/gmock.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

#include "canopy/store/world_store.hpp"

namespace canopy
{
namespace
{

/// A one-object world saved under the temp directory, for a test to damage.
std::filesystem::path savedWorld(const char* name)
{
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(directory);
    SavedWorld snapshot;
    snapshot.geometry        = { 0.05, 0.0, 0.0, 1, 1 };
    snapshot.cells           = { kFree };
    snapshot.plan            = { kFree };
    snapshot.quality         = { 0 };
    snapshot.surface_quality = { 0 };
    snapshot.flags           = { 0 };
    snapshot.structure_hits  = { 0 };
    snapshot.band_clear      = { 0 };
    MappedObject object;
    object.id     = 1;
    object.votes  = { { "cup", 1.0F } };
    object.voxels = { 7 };
    snapshot.objects.push_back(object);
    EXPECT_EQ(saveWorld(directory.string(), snapshot), "");
    return directory;
}

/// Overwrites four bytes of @p file at @p offset.
void patch(const std::filesystem::path& file, std::streamoff offset, std::uint32_t value)
{
    std::fstream stream(file, std::ios::in | std::ios::out | std::ios::binary);
    stream.seekp(offset);
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

TEST(WorldStore, RoundTripsRoomsObjectsAndCoverage)
{
    SavedWorld snapshot;
    snapshot.geometry     = { 0.05, -2.0, 1.5, 3, 1 };
    snapshot.cells        = { kFree, kOccupied, kUnknown };
    snapshot.next_room    = 4;
    snapshot.voxel        = 0.04;
    snapshot.told_apart   = { { 3, 12 } };
    snapshot.open_between = { { 12, 14 }, { 12, 17 } };
    snapshot.rooms.push_back({ "R2", "room B", "office", 0.7, TypeSource::kObjects, 3.5, -1.25 });
    // What a map editor adds: a reviewed room with its outline, an operator's label and box.
    snapshot.rooms.back().checked = true;
    snapshot.rooms.back().outline = { { 0.0, 0.0 }, { 1.0, 0.0 }, { 1.0, 1.5 } };
    snapshot.rooms.back().drawn   = { { -0.1, 0.0 }, { 1.1, 0.0 }, { 1.0, 1.6 } };
    MappedObject object;
    object.id              = 12;
    object.votes           = { { "dustbin", 2.5F }, { "bucket", 0.4F } };
    object.name            = "metal bin";
    object.caption         = "A grey metal dustbin in the corner.";
    object.voxels          = { 5, 9, 1024 };
    object.embedding       = { 0.6F, 0.8F };
    object.embedding_count = 3;
    object.observations    = 7;
    object.state           = ObjectState::kStale;
    object.best_view_score = 900.0;
    object.operator_label  = "trash can";
    object.checked         = true;
    object.box_pinned      = true;
    object.removed_by      = "clean-up: the floor";
    object.may_be          = { 3, 7 };
    object.box_centre      = { 1.0, 2.0 };
    object.box_size        = { 0.3, 0.4 };
    object.box_yaw         = 0.5;
    object.whole           = true;
    object.seen_from       = { -1.5, 0.25 };
    snapshot.objects.push_back(object);
    // One world.yaml names with nothing in objects.bin, as a save cut short leaves it.
    MappedObject torn;
    torn.id    = 13;
    torn.votes = { { "sofa", 1.0F } };
    snapshot.objects.push_back(torn);
    snapshot.plan            = { kFree, kOccupied, kOccupied };
    snapshot.quality         = { 0, 128, 255 };
    snapshot.surface_quality = { 1, 2, 3 };
    snapshot.flags           = { 0, 1, 0 };
    snapshot.structure_hits  = { 0, 900, 3 };
    snapshot.band_clear      = { 7, 0, 65535 };
    snapshot.events          = {
        { .stamp  = 10.5,
                   .id     = 12,
                   .kind   = ObjectEvent::Kind::kAppeared,
                   .label  = "dustbin",
                   .at     = { 1.0, 2.0 },
                   .other  = 9,
                   .detail = {},
                   .from   = std::nullopt,
                   .source = kNoSource },
        { .stamp  = 99.0,
                   .id     = 12,
                   .kind   = ObjectEvent::Kind::kRemoved,
                   .label  = "trash can",
                   .at     = { 1.1, 2.0 },
                   .other  = 0,
                   .detail = "clean-up: the floor",
                   .from   = std::nullopt,
                   .source = kNoSource },
    };

    const std::string directory =
        (std::filesystem::temp_directory_path() / "canopy_world_store_test").string();
    std::filesystem::remove_all(directory);
    ASSERT_EQ(saveWorld(directory, snapshot), "");

    std::string error;
    const auto  loaded = loadWorld(directory, error);
    ASSERT_TRUE(loaded.has_value()) << error;
    EXPECT_EQ(loaded->geometry, snapshot.geometry);
    EXPECT_EQ(loaded->cells, snapshot.cells);
    const cv::Mat same  = (cv::Mat_<std::uint8_t>(1, 3) << kFree, kOccupied, kUnknown);
    const cv::Mat other = (cv::Mat_<std::uint8_t>(1, 3) << kOccupied, kOccupied, kFree);
    EXPECT_TRUE(worldFits(*loaded, same, snapshot.geometry));
    EXPECT_FALSE(worldFits(*loaded, other, snapshot.geometry));
    // Its floor plan, which worlds from before floor_plan.pgm have in map.pgm, fits as well.
    const cv::Mat served = (cv::Mat_<std::uint8_t>(1, 3) << kFree, kOccupied, kOccupied);
    EXPECT_TRUE(worldFits(*loaded, served, snapshot.geometry));
    EXPECT_EQ(loaded->next_room, 4);
    EXPECT_DOUBLE_EQ(loaded->voxel, 0.04);
    EXPECT_EQ(loaded->told_apart, snapshot.told_apart);
    EXPECT_EQ(loaded->open_between, snapshot.open_between);
    ASSERT_EQ(loaded->rooms.size(), 1U);
    EXPECT_EQ(loaded->rooms[0].name, "room B");
    EXPECT_EQ(loaded->rooms[0].type_source, TypeSource::kObjects);
    EXPECT_DOUBLE_EQ(loaded->rooms[0].y, -1.25);
    EXPECT_TRUE(loaded->rooms[0].checked);
    ASSERT_EQ(loaded->rooms[0].outline.size(), 3U);
    EXPECT_DOUBLE_EQ(loaded->rooms[0].outline[2].y(), 1.5);
    EXPECT_EQ(loaded->rooms[0].drawn, snapshot.rooms.back().drawn);
    ASSERT_EQ(loaded->objects.size(), 1U);  // Not the torn one.
    const MappedObject& back = loaded->objects[0];
    EXPECT_EQ(back.id, 12);
    EXPECT_EQ(back.label(), "trash can");
    EXPECT_FLOAT_EQ(back.votes.at("dustbin"), 2.5F);
    EXPECT_TRUE(back.checked);
    EXPECT_TRUE(back.box_pinned);
    EXPECT_EQ(back.removed_by, object.removed_by);
    EXPECT_EQ(back.may_be, object.may_be);
    EXPECT_TRUE(back.whole);
    EXPECT_EQ(back.seen_from, object.seen_from);
    EXPECT_DOUBLE_EQ(back.box_centre.y(), 2.0);
    EXPECT_DOUBLE_EQ(back.box_size.y(), 0.4);
    EXPECT_DOUBLE_EQ(back.box_yaw, 0.5);
    EXPECT_EQ(back.caption, object.caption);
    EXPECT_EQ(back.voxels, object.voxels);
    EXPECT_EQ(back.embedding, object.embedding);
    EXPECT_EQ(back.embedding_count, 3);
    EXPECT_EQ(back.state, ObjectState::kStale);
    EXPECT_DOUBLE_EQ(back.best_view_score, 900.0);
    EXPECT_EQ(loaded->structure_hits, snapshot.structure_hits);
    EXPECT_EQ(loaded->band_clear, snapshot.band_clear);
    ASSERT_EQ(loaded->events.size(), 2U);
    EXPECT_EQ(loaded->events[0].kind, ObjectEvent::Kind::kAppeared);
    EXPECT_EQ(loaded->events[0].other, 9);
    EXPECT_DOUBLE_EQ(loaded->events[0].at.y(), 2.0);
    EXPECT_EQ(loaded->events[1].detail, "clean-up: the floor");
    EXPECT_DOUBLE_EQ(loaded->events[1].stamp, 99.0);

    // Set aside rather than saved over: the directory is empty of it, the copy loads.
    std::string aside;
    ASSERT_EQ(setAsideWorld(directory, aside), "");
    EXPECT_FALSE(loadWorld(directory, error).has_value());
    const auto kept = loadWorld(aside, error);
    ASSERT_TRUE(kept.has_value()) << error;
    EXPECT_EQ(kept->objects.size(), 1U);
    std::filesystem::remove_all(directory);
}

TEST(WorldStore, LoadsAHeldObjectAsStaleAndAPlacedOneAsExpected)
{
    SavedWorld world;
    world.geometry        = { 0.05, 0.0, 0.0, 1, 1 };
    world.cells           = { kFree };
    world.plan            = { kFree };
    world.quality         = { 0 };
    world.surface_quality = { 0 };
    world.flags           = { 0 };
    world.structure_hits  = { 0 };
    world.band_clear      = { 0 };
    MappedObject held;
    held.id             = 1;
    held.votes          = { { "mug", 2.0F } };
    held.voxels         = { 5, 9 };
    held.observations   = 4;
    held.last_seen      = 50.0;
    held.held_by        = "robot";
    MappedObject placed = held;
    placed.id           = 2;
    placed.held_by.clear();
    placed.words       = "red mug";
    placed.other_names = { "cup", "beaker" };
    placed.expected    = {
        { .why        = ExpectedPlace::Why::kRodeAlong,
             .support    = 9,
             .box        = { { 1.0, 2.0 }, { 0.1, 0.2 }, 0.3 },
             .z_min      = 0.7,
             .z_max      = 0.8,
             .support_at = Eigen::Vector2d(1.1, 2.2),
             .room       = {},
             .since      = 50.0,
             .last_empty = 60.0,
             .detail     = "robot" },
        { .why = ExpectedPlace::Why::kTold, .times = 2, .room = "R2", .since = 55.0, .detail = {} },
    };
    world.told = { { .words = "keys", .places = { placed.expected[1] } } };
    // An operator drew its box, which was saved where the hand was.
    held.box_pinned = true;
    world.objects   = { held, placed };

    const std::string directory =
        (std::filesystem::temp_directory_path() / "canopy_handling_store_test").string();
    std::filesystem::remove_all(directory);
    ASSERT_EQ(saveWorld(directory, world), "");
    std::string error;
    const auto  loaded = loadWorld(directory, error);
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(loaded.has_value()) << error;
    ASSERT_EQ(loaded->objects.size(), 2U);
    // Nobody knows what the hand did since the save: looked at, and not where it stood.
    EXPECT_TRUE(loaded->objects[0].held_by.empty());
    EXPECT_EQ(loaded->objects[0].state, ObjectState::kStale);
    EXPECT_TRUE(loaded->objects[0].existence.missedSinceDetected());
    EXPECT_FALSE(loaded->objects[0].box_pinned);
    EXPECT_EQ(loaded->objects[1].expected, placed.expected);
    EXPECT_EQ(loaded->objects[1].other_names, placed.other_names);
    EXPECT_EQ(loaded->told, world.told);
    EXPECT_EQ(loaded->objects[1].words, "red mug");
    EXPECT_EQ(loaded->objects[1].state, ObjectState::kActive);
}

TEST(WorldStore, CarriesSavedStampsIntoTheLoadingClock)
{
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "canopy_world_times";
    std::filesystem::remove_all(directory);
    SavedWorld snapshot;
    snapshot.geometry        = { 0.05, 0.0, 0.0, 1, 1 };
    snapshot.cells           = { kFree };
    snapshot.plan            = { kFree };
    snapshot.quality         = { 0 };
    snapshot.surface_quality = { 0 };
    snapshot.flags           = { 0 };
    snapshot.structure_hits  = { 0 };
    snapshot.band_clear      = { 0 };
    snapshot.saved_stamp_s   = 2000.0;           // Simulated time at the save.
    snapshot.saved_wall_s    = 1'800'000'000.0;  // Wall clock then.
    MappedObject object;
    object.id         = 1;
    object.votes      = { { "table", 1.0F } };
    object.voxels     = { 7 };
    object.first_seen = 100.0;
    object.last_seen  = 1990.0;
    object.existence  = ExistenceBelief({}, 100.0);
    object.existence.observe(1990.0, true, SensorReliability{});
    snapshot.objects.push_back(object);
    snapshot.events.push_back({ .stamp  = 150.0,
                                .id     = 1,
                                .kind   = ObjectEvent::Kind::kAppeared,
                                .label  = "table",
                                .at     = { 0.0, 0.0 },
                                .other  = 0,
                                .detail = {},
                                .from   = std::nullopt,
                                .source = kNoSource });
    ASSERT_EQ(saveWorld(directory.string(), snapshot), "");
    std::string error;
    auto        loaded = loadWorld(directory.string(), error);
    ASSERT_TRUE(loaded) << error;
    EXPECT_DOUBLE_EQ(loaded->saved_stamp_s, 2000.0);
    EXPECT_DOUBLE_EQ(loaded->saved_wall_s, 1'800'000'000.0);
    // A new simulated run, 5 s in, half an hour of wall clock after the save.
    const double shift = sessionShift(*loaded, 5.0, 1'800'001'800.0);
    EXPECT_DOUBLE_EQ(shift, 5.0 - 1800.0 - 2000.0);
    shiftTimes(*loaded, shift);
    ASSERT_EQ(loaded->objects.size(), 1U);
    const MappedObject& table = loaded->objects.front();
    EXPECT_DOUBLE_EQ(table.last_seen, 5.0 - 1800.0 - 10.0);  // Seen 10 s before the save.
    EXPECT_DOUBLE_EQ(table.first_seen, 100.0 + shift);
    EXPECT_DOUBLE_EQ(table.existence.lastDetected(), 1990.0 + shift);
    EXPECT_DOUBLE_EQ(loaded->events.front().stamp, 150.0 + shift);
    // A wall clock, or a save without its times, moves nothing.
    SavedWorld on_wall_clock;
    on_wall_clock.saved_stamp_s = 1'800'000'000.0;
    on_wall_clock.saved_wall_s  = 1'800'000'000.0;
    EXPECT_EQ(sessionShift(on_wall_clock, 1'800'000'600.0, 1'800'000'600.0 + 1e-4), 0.0);
    snapshot.saved_wall_s = 0.0;
    EXPECT_EQ(sessionShift(snapshot, 5.0, 1'800'001'800.0), 0.0);
    std::filesystem::remove_all(directory);
}

TEST(WorldStore, StampsTheWorldsLastWrite)
{
    const std::string directory =
        (std::filesystem::temp_directory_path() / "canopy_world_stamp_test").string();
    std::filesystem::remove_all(directory);
    EXPECT_FALSE(worldStamp(directory).has_value());
    SavedWorld snapshot;
    snapshot.geometry        = { 0.05, 0.0, 0.0, 1, 1 };
    snapshot.cells           = { kFree };
    snapshot.plan            = { kFree };
    snapshot.quality         = { 0 };
    snapshot.surface_quality = { 0 };
    snapshot.flags           = { 0 };
    snapshot.structure_hits  = { 0 };
    snapshot.band_clear      = { 0 };
    ASSERT_EQ(saveWorld(directory, snapshot), "");
    const auto written = worldStamp(directory);
    ASSERT_TRUE(written.has_value());
    EXPECT_EQ(worldStamp(directory), written);
    // A map editor's save moves it on, which is how the node knows not to save over it; so does
    // one landing in the same clock tick, since every save renames a new file into place.
    const std::filesystem::path yaml = std::filesystem::path(directory) / "world.yaml";
    std::filesystem::last_write_time(
        yaml,
        std::filesystem::last_write_time(yaml) + std::chrono::seconds(5));
    EXPECT_NE(worldStamp(directory), written);
    const auto touched = worldStamp(directory);
    ASSERT_EQ(saveWorld(directory, snapshot), "");
    std::filesystem::last_write_time(yaml, std::filesystem::last_write_time(yaml));
    EXPECT_NE(worldStamp(directory)->inode, touched->inode);
}

TEST(WorldStore, ReportsAMissingWorld)
{
    std::string error;
    EXPECT_FALSE(loadWorld("/nonexistent/canopy_world", error).has_value());
    EXPECT_FALSE(error.empty());
}

TEST(WorldStore, RefusesAnImpossibleGrid)
{
    const std::filesystem::path directory = savedWorld("canopy_world_grid_test");
    const std::filesystem::path yaml      = directory / "world.yaml";
    std::ifstream               in(yaml);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const std::size_t width = text.find("width: 1");
    ASSERT_NE(width, std::string::npos);
    text.replace(width, 8, "width: -1");
    std::ofstream(yaml) << text;

    std::string error;
    EXPECT_FALSE(loadWorld(directory.string(), error).has_value());
    EXPECT_THAT(error, testing::HasSubstr("impossible grid"));
    std::filesystem::remove_all(directory);
}

TEST(WorldStore, RefusesACountLargerThanTheFile)
{
    const std::filesystem::path directory = savedWorld("canopy_world_count_test");
    // The first object's voxel count follows the magic, the version, the count and its id.
    patch(directory / "objects.bin", 16, 0xFFFFFFFFU);

    std::string error;
    EXPECT_FALSE(loadWorld(directory.string(), error).has_value());
    EXPECT_THAT(error, testing::HasSubstr("objects.bin is truncated"));
    std::filesystem::remove_all(directory);
}

TEST(WorldStore, RefusesTheRetiredFormatAndNamesTheUpgrade)
{
    const std::filesystem::path directory = savedWorld("canopy_world_retired_test");
    patch(directory / "objects.bin", 0, 0x4D573147U);  // "G1WM"

    std::string error;
    EXPECT_FALSE(loadWorld(directory.string(), error).has_value());
    EXPECT_THAT(error, testing::HasSubstr("upgrade_world.py"));
    std::filesystem::remove_all(directory);
}

TEST(WorldStore, RefusesACoverageCountLargerThanTheFile)
{
    const std::filesystem::path directory = savedWorld("canopy_world_cells_test");
    // The cell count follows the magic and the version.
    patch(directory / "coverage.bin", 8, 0xFFFFFFFFU);

    std::string error;
    EXPECT_FALSE(loadWorld(directory.string(), error).has_value());
    EXPECT_FALSE(error.empty());
    std::filesystem::remove_all(directory);
}

TEST(WorldStore, SavesTheMapAsMapServerReadsIt)
{
    // 3 x 2: free, occupied, unknown on the bottom row; unknown, free, occupied on the top.
    const GridGeometry geometry{ 0.05, -1.0, 2.0, 3, 2 };
    const cv::Mat      cells =
        (cv::Mat_<std::uint8_t>(2, 3) << kFree, kOccupied, kUnknown, kUnknown, kFree, kOccupied);
    const std::string directory =
        (std::filesystem::temp_directory_path() / "canopy_map_save").string();
    ASSERT_EQ(saveOccupancy(directory, "floor_plan", cells, geometry), "");

    std::ifstream pgm(directory + "/floor_plan.pgm", std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(pgm)), std::istreambuf_iterator<char>());
    // Closed before the directory goes: on NFS an open file cannot be removed.
    pgm.close();
    const std::string header = "P5\n3 2\n255\n";
    ASSERT_EQ(bytes.size(), header.size() + 6);
    EXPECT_EQ(bytes.substr(0, header.size()), header);
    // The file's first row is the map's top one.
    EXPECT_EQ(static_cast<unsigned char>(bytes[header.size() + 0]), 205);
    EXPECT_EQ(static_cast<unsigned char>(bytes[header.size() + 1]), 254);
    EXPECT_EQ(static_cast<unsigned char>(bytes[header.size() + 2]), 0);
    EXPECT_EQ(static_cast<unsigned char>(bytes[header.size() + 3]), 254);
    EXPECT_EQ(static_cast<unsigned char>(bytes[header.size() + 4]), 0);
    EXPECT_EQ(static_cast<unsigned char>(bytes[header.size() + 5]), 205);

    std::ifstream     yaml_file(directory + "/floor_plan.yaml");
    const std::string yaml(
        (std::istreambuf_iterator<char>(yaml_file)),
        std::istreambuf_iterator<char>());
    yaml_file.close();
    EXPECT_THAT(yaml, ::testing::HasSubstr("image: floor_plan.pgm"));
    EXPECT_THAT(yaml, ::testing::HasSubstr("origin: [-1, 2, 0]"));
    EXPECT_THAT(yaml, ::testing::HasSubstr("free_thresh: 0.196"));
    std::filesystem::remove_all(directory);
}

TEST(WorldStore, FitsAMapThatIsFilledInBehindTheSameSurfaces)
{
    // A 20 x 20 floor with an 8 x 8 cupboard, drawn solid when the world was built.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 20, 20 };
    cv::Mat            solid(20, 20, CV_8UC1, cv::Scalar(kFree));
    solid(cv::Rect(6, 6, 8, 8)).setTo(kOccupied);
    SavedWorld world;
    world.geometry = geometry;
    world.cells.assign(solid.datastart, solid.dataend);
    EXPECT_TRUE(worldFits(world, surfacesOnly(solid), geometry));
    // Moved by three cells it is another map.
    cv::Mat moved(20, 20, CV_8UC1, cv::Scalar(kFree));
    moved(cv::Rect(9, 9, 8, 8)).setTo(kOccupied);
    EXPECT_FALSE(worldFits(world, moved, geometry));
}

TEST(WorldStore, KeepsOneCropFilePerObjectThatHasACrop)
{
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "canopy_test_crops";
    std::filesystem::remove_all(directory);
    const auto jpeg = [](std::vector<std::uint8_t> bytes) {
        return std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
    };
    EXPECT_EQ(
        saveCrops(directory.string(), { { 3, jpeg({ 1, 2, 3 }) }, { 12, jpeg({ 4, 5 }) } }),
        "");
    // Files that name no object, or no crop, are not the store's to remove.
    std::ofstream(directory / "crops" / "notes.txt") << "kept";
    EXPECT_EQ(saveCrops(directory.string(), { { 12, jpeg({ 6 }) } }), "");
    EXPECT_FALSE(std::filesystem::exists(directory / "crops" / "O3.jpg"));
    EXPECT_TRUE(std::filesystem::exists(directory / "crops" / "notes.txt"));

    const Crops loaded = loadCrops(directory.string(), { 3, 12 });
    ASSERT_EQ(loaded.size(), 1U);
    EXPECT_EQ(*loaded.at(12), std::vector<std::uint8_t>{ 6 });
    EXPECT_TRUE(loadCrops((directory / "missing").string(), { 12 }).empty());
    std::filesystem::remove_all(directory);
}

}  // namespace
}  // namespace canopy
