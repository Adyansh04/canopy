/**
 * @file test_object_search.cpp
 * @brief Finding mapped objects by name, label, caption, votes and embedding.
 */

#include <gmock/gmock.h>

#include <string>
#include <vector>

#include "canopy/objects/object_search.hpp"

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

TEST(ObjectSearch, ListsEverythingForAQueryThatNamesNothing)
{
    const std::vector<MappedObject> objects{ object(1, "chair"), object(2, "table") };
    SearchParams                    params;
    params.everything_words = { "everything" };
    EXPECT_EQ(searchObjects(pointers(objects), "everything", {}, {}, params).size(), 2U);
    EXPECT_EQ(searchObjects(pointers(objects), "", {}, {}, params).size(), 2U);
}

TEST(ObjectSearch, AnEmbeddingScoresByCosineAndAStaleObjectByHalf)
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
    EXPECT_NEAR(matches[1].score, 0.5 * ((0.6 - 0.2) / 0.8), 1e-6);  // Cosine 0.6, stale.
}

}  // namespace
}  // namespace canopy
