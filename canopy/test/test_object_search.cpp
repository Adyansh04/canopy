/**
 * @file test_object_search.cpp
 * @brief Finding mapped objects by name, label, caption, votes and embedding.
 */

#include <gmock/gmock.h>

#include <string>
#include <utility>
#include <vector>

#include "canopy/objects/object_search.hpp"
#include "canopy/observations/voxel_keys.hpp"

namespace canopy
{
namespace
{

MappedObject object(int id, const std::string& label)
{
    MappedObject out;
    out.id    = id;
    out.votes = { { label, 1.0F } };
    return out;
}

RoomTypeTable tableWithBins()
{
    RoomTypeTable table;
    table.synonyms = { { "dustbin", "trash can" }, { "bin", "trash can" } };
    return table;
}

std::vector<const MappedObject*> pointers(const std::vector<MappedObject>& objects)
{
    std::vector<const MappedObject*> out;
    out.reserve(objects.size());
    for (const MappedObject& item : objects)
    {
        out.push_back(&item);
    }
    return out;
}

TEST(ObjectSearch, ComparesAndFindsTextWhateverItsCase)
{
    EXPECT_TRUE(equalsIgnoringCase("Kitchen", "kITCHEN"));
    EXPECT_FALSE(equalsIgnoringCase("kitchen", "kitchens"));
    EXPECT_TRUE(containsWord("Red Mug", "mug"));
    EXPECT_FALSE(containsWord("red mug", ""));
    EXPECT_EQ(objectId(12), "O12");
}

TEST(ObjectSearch, FindsWordsNotLetters)
{
    for (const auto& [text, words] :
         std::vector<std::pair<std::string, std::string>>{ { "two mugs", "mug" },
                                                           { "mug", "Mugs" },
                                                           { "cardboard boxes on a pallet", "box" },
                                                           { "armchairs", "chair" },
                                                           { "armchair", "chairs" },
                                                           { "Mülleimer", "eimer" },
                                                           { "a cabinet and a bin", "bin" },
                                                           { "blue trash-cans", "trash can" } })
    {
        EXPECT_TRUE(containsWord(text, words)) << text << ", " << words;
    }
    for (const auto& [text, words] :
         std::vector<std::pair<std::string, std::string>>{ { "cabinet", "bin" },
                                                           { "cupboard", "cup" },
                                                           { "candle", "can" },
                                                           { "bar stool", "tool" },
                                                           { "toolbox", "tool" },
                                                           { "trash in a can", "trash can" },
                                                           { "a kid", "kid's" } })
    {
        EXPECT_FALSE(containsWord(text, words)) << text << ", " << words;
    }
}

TEST(ObjectSearch, KnowsWhatANameIsTheNameOf)
{
    for (const std::string name :
         { "mug", "Red mugs", "mug with a white handle", "mug 2", "mug on the table", "beermug" })
    {
        EXPECT_TRUE(namesA(name, "mug")) << name;
    }
    for (const std::string name : { "mug rack", "a box of mugs", "smug", "" })
    {
        EXPECT_FALSE(namesA(name, "mug")) << name;
    }
    EXPECT_TRUE(namesA("station A", "station"));
    EXPECT_TRUE(namesA("a pair of scissors", "scissors"));
    EXPECT_TRUE(namesA("check-in desk", "desk"));
    EXPECT_TRUE(namesA("plastic in-tray", "tray"));
    EXPECT_FALSE(namesA("lamp (on the table)", "table"));
    EXPECT_FALSE(namesA("cup of coffee", "coffee"));
    EXPECT_FALSE(namesA("mug", ""));
}

TEST(ObjectSearch, KnowsTheOtherNamesTheDescriberGave)
{
    std::vector<MappedObject> objects{ object(1, "cabinet"), object(2, "ottoman") };
    objects[0].other_names = { "sideboard", "rubbish bin" };
    objects[1].caption     = "A low sideboard for the feet.";
    const auto matches     = searchObjects(pointers(objects), "sideboard", {}, tableWithBins(), {});
    ASSERT_EQ(matches.size(), 2U);
    EXPECT_EQ(matches[0].object->id, 1);
    EXPECT_DOUBLE_EQ(matches[0].score, 0.7);
    EXPECT_DOUBLE_EQ(matches[1].score, 0.6);
    EXPECT_THAT(
        searchObjects(pointers(objects), "bookshelf", {}, tableWithBins(), {}),
        ::testing::IsEmpty());
}

TEST(ObjectSearch, AQueryOfOnlyEverythingWordsNamesNothing)
{
    const std::vector<std::string> words{ "all", "the", "objects" };
    EXPECT_TRUE(namesNothing("", words));
    EXPECT_TRUE(namesNothing("All the objects!", words));
    EXPECT_FALSE(namesNothing("all the mugs", words));
}

TEST(ObjectSearch, ScoresByWhatTheObjectIsCalled)
{
    std::vector<MappedObject> objects{ object(1, "trash can"),
                                       object(2, "coffee mug"),
                                       object(3, "shelf"),
                                       object(4, "chair") };
    objects[2].caption = "A shelf with a mug on it.";
    objects[3].votes   = { { "chair", 3.0F }, { "mug", 1.0F } };
    const auto matches =
        searchObjects(pointers(objects), "mug", {}, tableWithBins(), SearchParams{});
    ASSERT_EQ(matches.size(), 3U);
    EXPECT_EQ(matches[0].object->id, 2);  // The label holds the word.
    EXPECT_DOUBLE_EQ(matches[0].score, 0.8);
    EXPECT_EQ(matches[1].object->id, 3);  // Only the caption does.
    EXPECT_DOUBLE_EQ(matches[1].score, 0.6);
    EXPECT_EQ(matches[2].object->id, 4);  // A runner-up label with a quarter of the votes.
    EXPECT_DOUBLE_EQ(matches[2].score, 0.125);
}

TEST(ObjectSearch, RanksTheCubeDescribedByTheQuerysOtherWordsFirst)
{
    // Every cube's label holds "cube": the colour in a caption tells them apart.
    std::vector<MappedObject> objects{ object(4, "cube"),
                                       object(2, "cube"),
                                       object(7, "cube"),
                                       object(9, "cube"),
                                       object(5, "box") };
    objects[0].caption = "A small blue cube on the table.";
    objects[1].caption = "A red cube.";
    objects[2].caption = "A green cube.";
    objects[3].caption = "Greenish, a cube.";  // Holds the letters, not the word.
    objects[4].caption = "A green cube in a box.";
    const auto matches =
        searchObjects(pointers(objects), "Green cube", {}, tableWithBins(), SearchParams{});
    ASSERT_EQ(matches.size(), 5U);
    EXPECT_EQ(matches[0].object->id, 7);
    EXPECT_DOUBLE_EQ(matches[0].score, 0.9);
    // Equal scores by id; a caption alone stays below every label match.
    EXPECT_EQ(matches[1].object->id, 2);
    EXPECT_EQ(matches[2].object->id, 4);
    EXPECT_EQ(matches[3].object->id, 9);
    EXPECT_DOUBLE_EQ(matches[3].score, 0.8);
    EXPECT_EQ(matches[4].object->id, 5);
    EXPECT_DOUBLE_EQ(matches[4].score, 0.7);
}

TEST(ObjectSearch, FindsAThingByTheTablesOtherWordsAndByItsId)
{
    const std::vector<MappedObject> objects{ object(7, "trash can"), object(12, "chair") };
    const auto bins = searchObjects(pointers(objects), "Dustbin", {}, tableWithBins(), {});
    ASSERT_EQ(bins.size(), 1U);
    EXPECT_EQ(bins[0].object->id, 7);
    EXPECT_DOUBLE_EQ(bins[0].score, 1.0);
    const auto by_id = searchObjects(pointers(objects), "o12", {}, tableWithBins(), {});
    ASSERT_EQ(by_id.size(), 1U);
    EXPECT_EQ(by_id[0].object->id, 12);
}

TEST(ObjectSearch, NeverFindsWhatIsOnlyNamedWithTheWord)
{
    RoomTypeTable table;
    table.synonyms = { { "screwdriver", "tool" } };
    std::vector<MappedObject> objects{
        object(1, "cabinet"), object(2, "box"),   object(3, "rack"),
        object(4, "part"),    object(5, "table"), object(6, "stool")
    };
    objects[1].name  = "blue toolbox";
    objects[2].name  = "tool holder";
    objects[3].name  = "hand tool with a red grip";
    const auto found = [&](const std::string& query) {
        const SearchParams params;
        std::vector<int>   ids;
        for (const SearchMatch& match : searchObjects(pointers(objects), query, {}, table, params))
        {
            if (match.score >= params.found_score)
            {
                ids.push_back(match.object->id);
            }
        }
        return ids;
    };
    EXPECT_THAT(found("screwdriver"), ::testing::ElementsAre(4));
    EXPECT_THAT(found("bin"), ::testing::IsEmpty());
    EXPECT_THAT(found("table lamp"), ::testing::IsEmpty());
    EXPECT_THAT(found("old table"), ::testing::ElementsAre(5));
    // Among the answers it is, as the nearest thing to what was asked for.
    const auto holders = searchObjects(pointers(objects), "tool", {}, table, {});
    ASSERT_EQ(holders.size(), 2U);
    EXPECT_EQ(holders[0].object->id, 4);
    EXPECT_EQ(holders[1].object->id, 3);
}

TEST(ObjectSearch, ListsEverythingForAQueryThatNamesNothing)
{
    const std::vector<MappedObject> objects{ object(1, "chair"), object(2, "table") };
    SearchParams                    params;
    params.everything_words = { "everything" };
    EXPECT_EQ(searchObjects(pointers(objects), "everything", {}, {}, params).size(), 2U);
    EXPECT_EQ(searchObjects(pointers(objects), "", {}, {}, params).size(), 2U);
}

/// The voxels of the box from @p low to @p high, as GraspReach's default has them.
void fill(MappedObject& thing, const Eigen::Vector3d& low, const Eigen::Vector3d& high)
{
    const double          voxel = GraspReach{}.voxel;
    const VoxelGrid       grid(voxel);
    const Eigen::Vector3i count = ((high - low) / voxel).array().round().cast<int>();
    for (int cell = 0; cell < count.prod(); ++cell)
    {
        const Eigen::Vector3i at(
            cell % count.x(),
            (cell / count.x()) % count.y(),
            cell / (count.x() * count.y()));
        thing.voxels.push_back(
            grid.key(low + (voxel * (at.cast<double>() + Eigen::Vector3d::Constant(0.5)))));
    }
}

/// An object of @p size whose bottom's middle is at (@p x, 0) on a table 0.7 m high, m.
MappedObject standing(int id, const std::string& label, double x, const Eigen::Vector3d& size)
{
    MappedObject thing = object(id, label);
    thing.box_centre   = { x, 0.0 };
    thing.box_size     = size.head<2>();
    thing.z_min        = 0.7;
    thing.z_max        = 0.7 + size.z();
    thing.centroid     = { x, 0.0, 0.7 + (0.5 * size.z()) };
    fill(
        thing,
        { x - (0.5 * size.x()), -0.5 * size.y(), thing.z_min },
        { x + (0.5 * size.x()), 0.5 * size.y(), thing.z_max });
    return thing;
}

TEST(GraspedObject, IsTheOneAtTheHandWhateverItIsCalled)
{
    const Eigen::Vector3d           cube(0.1, 0.1, 0.1);
    const std::vector<MappedObject> things{ standing(1, "red cube", 0.12, cube),
                                            standing(2, "cube", 0.0, cube),
                                            standing(3, "cube", -0.12, cube) };
    const auto                      near = pointers(things);
    const Eigen::Vector3d           hand(0.0, 0.0, 0.76);
    // The words fit the one beside it best, all three alike, none at all.
    for (const std::string words : { "red cube", "cube", "eraser" })
    {
        const auto          named = searchObjects(near, words, {}, {}, {});
        const MappedObject* taken = graspedObject(near, named, hand, {});
        ASSERT_NE(taken, nullptr) << words;
        EXPECT_EQ(taken->id, 2) << words;
    }
}

TEST(GraspedObject, WordsDecideBetweenTwoAboutAsNear)
{
    const Eigen::Vector3d           can(0.07, 0.07, 0.12);
    const std::vector<MappedObject> things{ standing(1, "can", 0.05, can),
                                            standing(2, "bottle", -0.04, can) };
    const auto                      near = pointers(things);
    const Eigen::Vector3d           hand(0.0, 0.0, 0.8);
    const auto                      named = searchObjects(near, "can", {}, {}, {});
    EXPECT_EQ(graspedObject(near, named, hand, {})->id, 1);
    EXPECT_EQ(graspedObject(near, {}, hand, {})->id, 2);
}

TEST(GraspedObject, IsNotTheOneWithAnEmptyCornerThere)
{
    // A drill lies on its side, its handle along y: nothing of it is in the corner of its box.
    MappedObject drill = standing(1, "power drill", 0.0, { 0.28, 0.28, 0.08 });
    drill.voxels.clear();
    fill(drill, { -0.14, -0.14, 0.7 }, { 0.14, -0.06, 0.78 });
    fill(drill, { -0.14, -0.06, 0.7 }, { -0.06, 0.14, 0.78 });
    const std::vector<MappedObject> things{ drill };
    const auto                      near = pointers(things);
    const GraspReach                fingers{ .hand = 0.15, .drift = 0.0 };
    EXPECT_EQ(graspedObject(near, {}, { 0.1, 0.1, 0.74 }, fingers), nullptr);
    EXPECT_NE(graspedObject(near, {}, { -0.1, 0.1, 0.74 }, fingers), nullptr);
}

TEST(GraspedObject, IsNeverWhatItLayIn)
{
    const std::vector<MappedObject> things{ standing(1, "crate", 0.0, { 1.2, 0.8, 0.6 }) };
    const auto                      near = pointers(things);
    EXPECT_EQ(graspedObject(near, {}, { 0.0, 0.0, 1.0 }, {}), nullptr);
}

TEST(GraspedObject, IsNamedByTheWordsOnAMapThatHasDrifted)
{
    const Eigen::Vector3d           cup(0.08, 0.08, 0.1);
    const std::vector<MappedObject> things{ standing(1, "mug", 0.4, cup),
                                            standing(2, "mug", -0.5, cup),
                                            standing(3, "can", 0.3, cup) };
    const auto                      near  = pointers(things);
    const auto                      named = searchObjects(near, "mug", {}, {}, {});
    const Eigen::Vector3d           hand(0.0, 0.0, 0.8);
    ASSERT_NE(graspedObject(near, named, hand, {}), nullptr);
    EXPECT_EQ(graspedObject(near, named, hand, {})->id, 1);
    // Without words that fit it is new, and on a map that drifts less so is anything that far off.
    EXPECT_EQ(graspedObject(near, {}, hand, {}), nullptr);
    EXPECT_EQ(graspedObject(near, named, hand, { .hand = 0.15, .drift = 0.2 }), nullptr);
}

TEST(GraspedObject, IsTheCupInABowlNotTheBowl)
{
    // A bowl 24 cm wide and 8 cm high, its walls and bottom a voxel thick, a cup standing in it.
    MappedObject bowl = standing(1, "bowl", 0.0, { 0.24, 0.24, 0.08 });
    bowl.voxels.clear();
    fill(bowl, { -0.12, -0.12, 0.70 }, { 0.12, 0.12, 0.74 });
    fill(bowl, { -0.12, -0.12, 0.74 }, { -0.08, 0.12, 0.78 });
    fill(bowl, { 0.08, -0.12, 0.74 }, { 0.12, 0.12, 0.78 });
    fill(bowl, { -0.08, -0.12, 0.74 }, { 0.08, -0.08, 0.78 });
    fill(bowl, { -0.08, 0.08, 0.74 }, { 0.08, 0.12, 0.78 });
    MappedObject cup = standing(2, "cup", 0.0, { 0.08, 0.08, 0.12 });
    cup.voxels.clear();
    cup.z_min    = 0.74;
    cup.z_max    = 0.86;
    cup.centroid = { 0.0, 0.0, 0.80 };
    fill(cup, { -0.04, -0.04, 0.74 }, { 0.04, 0.04, 0.86 });
    const std::vector<MappedObject> things{ bowl, cup };
    const auto                      near = pointers(things);
    // A gripper's point between the fingers at the cup's middle, a palm 9 cm beside and above it.
    for (const Eigen::Vector3d& hand :
         { Eigen::Vector3d(0.0, 0.0, 0.80), Eigen::Vector3d(-0.09, 0.0, 0.84) })
    {
        for (const std::string words : { "cup", "" })
        {
            const auto          named = searchObjects(near, words, {}, {}, {});
            const MappedObject* taken = graspedObject(near, named, hand, {});
            ASSERT_NE(taken, nullptr) << words;
            EXPECT_EQ(taken->id, 2) << hand.transpose() << " '" << words << "'";
        }
    }
}

TEST(ObjectSearch, AnEmbeddingScoresByCosineWhetherOrNotTheObjectIsStillThere)
{
    std::vector<MappedObject> objects{ object(1, "chair"), object(2, "chair") };
    objects[0].embedding = { 1.0F, 0.0F };
    objects[1].embedding = { 0.6F, 0.8F };
    objects[1].state     = ObjectState::kStale;
    SearchParams params;
    params.embedding_floor = 0.2;
    params.embedding_span  = 0.8;
    const auto matches     = searchObjects(pointers(objects), "", { 1.0F, 0.0F }, {}, params);
    ASSERT_EQ(matches.size(), 2U);
    EXPECT_EQ(matches[0].object->id, 1);
    EXPECT_DOUBLE_EQ(matches[0].score, 1.0);
    EXPECT_NEAR(matches[1].score, (0.6 - 0.2) / 0.8, 1e-6);  // Cosine 0.6.
}

}  // namespace
}  // namespace canopy
