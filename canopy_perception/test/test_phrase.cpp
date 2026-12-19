/**
 * @file test_phrase.cpp
 * @brief A detector phrase becomes the id it is published under.
 */

#include <gmock/gmock.h>

#include "canopy_perception/phrase.hpp"

namespace
{

using canopy_perception::isInstanceOf;
using canopy_perception::narrows;
using canopy_perception::slugify;

TEST(Slugify, MakesAPhraseIntoAnObjectId)
{
    EXPECT_EQ(slugify("Red Block"), "red_block");
    EXPECT_EQ(slugify("red  block!"), "red_block");
    EXPECT_EQ(slugify("  "), "");
}

TEST(IsInstanceOf, TakesNumberedBodiesAsTheirClass)
{
    EXPECT_TRUE(isInstanceOf("chair_3", "chair"));
    EXPECT_TRUE(isInstanceOf("coffee_table_1", "coffee_table"));
    EXPECT_TRUE(isInstanceOf("red_block", "red_block"));
    EXPECT_FALSE(isInstanceOf("armchair_1", "chair"));
    EXPECT_FALSE(isInstanceOf("chair_left", "chair"));
    EXPECT_FALSE(isInstanceOf("chair_", "chair"));
    EXPECT_FALSE(isInstanceOf("table_1", "coffee_table"));
}

TEST(Narrows, TakesAPhraseThatOnlySaysMoreAboutAKind)
{
    EXPECT_TRUE(narrows("red mug", "mug"));
    EXPECT_TRUE(narrows("Mug", "mug"));
    EXPECT_FALSE(narrows("mug", "red mug"));
    EXPECT_FALSE(narrows("beermug", "mug"));
    EXPECT_FALSE(narrows("mug rack", "mug"));
    EXPECT_FALSE(narrows("mug", ""));
}

}  // namespace
