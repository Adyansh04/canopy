/**
 * @file test_describe_scheduler.cpp
 * @brief The describer is asked about one subject at a time, and not again too soon.
 */

#include <gmock/gmock.h>

#include <vector>

#include "canopy/describe/describe_scheduler.hpp"

namespace canopy
{
namespace
{

ObjectMap mapWith(int observations)
{
    MappedObject object;
    object.id           = 4;
    object.votes        = { { "mug", 1.0F } };
    object.voxels       = { 7 };
    object.observations = observations;
    ObjectMap map;
    map.restore({ object }, 5);
    return map;
}

DescribeChoice
ask(const DescribeScheduler& scheduler, const ObjectMap& objects, bool crop, double now_s)
{
    const RoomModel   rooms;
    const CoverageMap coverage;
    return scheduler.next(
        rooms,
        coverage,
        objects,
        [](std::string_view) { return false; },
        [crop](int) { return crop; },
        now_s);
}

TEST(DescribeScheduler, AsksAboutAnObjectSeenOftenEnoughWithACrop)
{
    const DescribeScheduler scheduler({ .after = 3 });
    EXPECT_EQ(ask(scheduler, mapWith(2), true, 0.0).kind, DescribeChoice::Kind::kNone);
    EXPECT_EQ(ask(scheduler, mapWith(3), false, 0.0).kind, DescribeChoice::Kind::kNone);
    const DescribeChoice choice = ask(scheduler, mapWith(3), true, 0.0);
    EXPECT_EQ(choice.kind, DescribeChoice::Kind::kObject);
    EXPECT_EQ(choice.object_id, 4);
}

TEST(DescribeScheduler, WaitsBeforeAskingAgainAndStopsOnceDescribed)
{
    DescribeScheduler scheduler({ .after = 1, .retry_s = 60.0 });
    const ObjectMap   objects = mapWith(5);
    scheduler.asked("O4", 100.0);
    EXPECT_EQ(ask(scheduler, objects, true, 159.0).kind, DescribeChoice::Kind::kNone);
    EXPECT_EQ(ask(scheduler, objects, true, 161.0).kind, DescribeChoice::Kind::kObject);
    scheduler.described(4);
    EXPECT_EQ(ask(scheduler, objects, true, 500.0).kind, DescribeChoice::Kind::kNone);
    scheduler.redescribe(4);
    EXPECT_EQ(ask(scheduler, objects, true, 500.0).kind, DescribeChoice::Kind::kObject);
    scheduler.clear();
    EXPECT_EQ(ask(scheduler, objects, true, 0.0).kind, DescribeChoice::Kind::kObject);
}

}  // namespace
}  // namespace canopy
