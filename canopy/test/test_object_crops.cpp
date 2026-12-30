/**
 * @file test_object_crops.cpp
 * @brief Which crops of an object are kept: the best of each side, a few sides.
 */

#include <gmock/gmock.h>

#include <limits>
#include <memory>
#include <numbers>
#include <vector>

#include "canopy/describe/object_crops.hpp"

namespace canopy
{
namespace
{

using ::testing::ElementsAre;

constexpr int    kPrinter = 7;
constexpr double kDegree  = std::numbers::pi / 180.0;

/// A crop told apart from others by its only byte, seen from @p degrees.
ObjectCrop crop(std::uint8_t mark, double score, double degrees)
{
    return { .jpeg    = std::make_shared<const std::vector<std::uint8_t>>(1, mark),
             .score   = score,
             .bearing = degrees * kDegree };
}

std::vector<int> marks(const ObjectCrops& crops, int id)
{
    std::vector<int> marks;
    for (const ObjectCrop& crop : crops.of(id))
    {
        marks.push_back(crop.jpeg->front());
    }
    return marks;
}

TEST(ObjectCrops, OfOneSideTheBestIsKept)
{
    ObjectCrops crops;
    EXPECT_TRUE(crops.keep(kPrinter, crop(1, 100.0, 10.0)));
    EXPECT_FALSE(crops.keep(kPrinter, crop(2, 50.0, 40.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(1));
    EXPECT_TRUE(crops.keep(kPrinter, crop(3, 200.0, -20.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(3));
}

TEST(ObjectCrops, AnotherSideIsKeptBesideTheBestView)
{
    ObjectCrops crops;
    crops.keep(kPrinter, crop(1, 100.0, 170.0));
    // 20 degrees on, across the turn from +180 to -180.
    EXPECT_FALSE(crops.wants(kPrinter, 100.0, -170.0 * kDegree));
    EXPECT_TRUE(crops.wants(kPrinter, 10.0, 0.0));
    EXPECT_TRUE(crops.keep(kPrinter, crop(2, 10.0, 0.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(1, 2));
    // A better look at the side already shown is kept, and tells the describer nothing new.
    EXPECT_FALSE(crops.keep(kPrinter, crop(3, 20.0, 10.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(1, 3));
}

TEST(ObjectCrops, TheWorstShownSideMakesRoom)
{
    ObjectCrops crops;
    crops.keep(kPrinter, crop(1, 100.0, 0.0));
    crops.keep(kPrinter, crop(2, 10.0, 90.0));
    crops.keep(kPrinter, crop(3, 50.0, 180.0));
    EXPECT_FALSE(crops.wants(kPrinter, 11.0, 270.0 * kDegree));
    EXPECT_FALSE(crops.keep(kPrinter, crop(4, 5.0, 270.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(1, 3, 2));
    EXPECT_TRUE(crops.wants(kPrinter, 60.0, 270.0 * kDegree));
    EXPECT_TRUE(crops.keep(kPrinter, crop(5, 60.0, 270.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(1, 5, 3));
}

TEST(ObjectCrops, OneFromNobodyKnowsWhereStandsForEverySideUntilABetterView)
{
    ObjectCrops crops;
    ObjectCrop  saved = crop(1, 100.0, 0.0);
    saved.bearing     = std::numeric_limits<double>::quiet_NaN();
    crops.keep(kPrinter, saved);
    // Seen again after a restart, it is not to be described again.
    EXPECT_FALSE(crops.wants(kPrinter, 90.0, 90.0 * kDegree));
    EXPECT_FALSE(crops.keep(kPrinter, crop(2, 40.0, 0.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(1));
    EXPECT_TRUE(crops.keep(kPrinter, crop(3, 140.0, 90.0)));
    EXPECT_THAT(marks(crops, kPrinter), ElementsAre(3));
}

TEST(ObjectCrops, GoWithTheirObject)
{
    ObjectCrops crops;
    crops.keep(kPrinter, crop(1, 100.0, 0.0));
    crops.keep(kPrinter, crop(2, 50.0, 180.0));
    crops.move(kPrinter, 9);
    EXPECT_FALSE(crops.contains(kPrinter));
    EXPECT_THAT(marks(crops, 9), ElementsAre(1, 2));
    ASSERT_EQ(crops.best().size(), 1U);
    EXPECT_EQ(crops.best().at(9)->front(), 1);
    crops.prune([](int id) { return id != 9; });
    EXPECT_TRUE(crops.of(9).empty());
}

}  // namespace
}  // namespace canopy
