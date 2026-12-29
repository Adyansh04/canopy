#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "canopy/world/world_snapshot.hpp"

namespace canopy
{
namespace
{

MappedObject object(int id, const std::string& label)
{
    MappedObject made;
    made.id           = id;
    made.votes[label] = 1.0F;
    made.observations = 3;
    made.box_centre   = Eigen::Vector2d(0.5 * id, 0.5);
    made.box_size     = Eigen::Vector2d(0.2, 0.2);
    return made;
}

/// The fusing thread's layers, small enough to rebuild in every test.
struct Layers
{
    GridGeometry                               geometry{ 0.1, 0.0, 0.0, 20, 10 };
    cv::Mat                                    cells{ 10, 20, CV_8U, cv::Scalar(kFree) };
    CoverageMap                                coverage;
    RoomModel                                  rooms;
    std::shared_ptr<const FittedBoxes>         fitted = std::make_shared<const FittedBoxes>();
    ObjectMap                                  objects;
    std::shared_ptr<const std::vector<Passer>> passers =
        std::make_shared<const std::vector<Passer>>();

    Layers()
    {
        coverage.setMap(cells, geometry);
        objects.restore({ object(1, "mug"), object(2, "chair") }, 3);
    }

    [[nodiscard]] WorldLayers view() const
    {
        return { .geometry = &geometry,
                 .cells    = &cells,
                 .plan     = &cells,
                 .coverage = &coverage,
                 .rooms    = &rooms,
                 .fitted   = &fitted,
                 .objects  = &objects,
                 .passers  = &passers };
    }
};

TEST(WorldSnapshot, SharesAllElseWhenSomebodyPasses)
{
    Layers          layers;
    SnapshotBuilder builder;
    const auto      first = builder.build(layers.view());
    EXPECT_TRUE(first->passers->empty());
    layers.passers    = std::make_shared<const std::vector<Passer>>(std::vector<Passer>{
        { .id = 1, .label = "person", .robot = 0, .tracker = TargetTracker({}) } });
    const auto second = builder.build(layers.view());
    EXPECT_NE(second, first);
    EXPECT_EQ(second->passers->size(), 1U);
    EXPECT_EQ(second->rooms, first->rooms);
    EXPECT_EQ(second->objects.front(), first->objects.front());
}

TEST(WorldSnapshot, IsTheSameSnapshotWhileNothingChanges)
{
    Layers          layers;
    SnapshotBuilder builder;
    const auto      first = builder.build(layers.view());
    EXPECT_EQ(builder.build(layers.view()), first);
    EXPECT_EQ(first->sequence, 1U);
    ASSERT_EQ(first->objects.size(), 2U);
}

TEST(WorldSnapshot, SharesTheObjectsThatDidNotChange)
{
    Layers          layers;
    SnapshotBuilder builder;
    const auto      first = builder.build(layers.view());

    layers.objects.find(2)->name = "the blue chair";
    const auto second            = builder.build(layers.view());

    ASSERT_NE(second, first);
    EXPECT_EQ(second->sequence, 2U);
    EXPECT_EQ(second->objects[0], first->objects[0]);  // The mug, untouched.
    EXPECT_NE(second->objects[1], first->objects[1]);
    EXPECT_EQ(second->objects[1]->name, "the blue chair");
    // The older snapshot still shows the chair unnamed.
    EXPECT_EQ(first->objects[1]->name, "");
    EXPECT_EQ(second->coverage, first->coverage);
    EXPECT_EQ(second->rooms, first->rooms);
    EXPECT_EQ(second->events, first->events);
}

TEST(WorldSnapshot, CopiesOnlyTheLayerThatChanged)
{
    Layers          layers;
    SnapshotBuilder builder;
    const auto      first = builder.build(layers.view());

    layers.coverage.markUnobservable(5);
    const auto second = builder.build(layers.view());

    EXPECT_NE(second->coverage, first->coverage);
    EXPECT_TRUE(second->coverage->unobservable(5));
    EXPECT_FALSE(first->coverage->unobservable(5));
    EXPECT_EQ(second->objects, first->objects);
    EXPECT_EQ(second->rooms, first->rooms);
}

TEST(WorldSnapshot, FollowsObjectsThatComeAndGo)
{
    Layers          layers;
    SnapshotBuilder builder;
    const auto      first = builder.build(layers.view());

    layers.objects.restore({ object(2, "chair"), object(7, "lamp") }, 8);
    const auto second = builder.build(layers.view());

    ASSERT_EQ(second->objects.size(), 2U);
    EXPECT_EQ(second->objects[0], first->objects[1]);  // The chair, the same object.
    EXPECT_EQ(second->objects[1]->id, 7);
    EXPECT_EQ(first->objects[0]->id, 1);  // The mug, gone from the new one only.
}

TEST(WorldSnapshot, TakesTheMapsBoxOverTheObjectsOwn)
{
    Layers layers;
    layers.fitted = std::make_shared<const FittedBoxes>(FittedBoxes{
        { 1, Footprint{ Eigen::Vector2d(4.0, 2.0), Eigen::Vector2d(1.0, 0.5), 0.3 } } });
    SnapshotBuilder builder;
    const auto      snapshot = builder.build(layers.view());

    EXPECT_NEAR(snapshot->footprintOf(*snapshot->objects[0]).centre.x(), 4.0, 1e-9);
    EXPECT_NEAR(snapshot->footprintOf(*snapshot->objects[1]).centre.x(), 1.0, 1e-9);  // Its own.
}

// A reader on another thread sees each snapshot whole: every object of one snapshot carries the
// same count, which the writer moves for all of them at once. Run under ThreadSanitizer.
TEST(WorldSnapshot, ReadersOnOtherThreadsSeeWholeSnapshots)
{
    Layers                                            layers;
    SnapshotBuilder                                   builder;
    std::atomic<std::shared_ptr<const WorldSnapshot>> latest{ builder.build(layers.view()) };
    std::atomic<bool>                                 done{ false };
    constexpr int                                     kRounds = 300;

    std::thread reader([&] {
        std::uint64_t last_sequence = 0;
        while (!done.load(std::memory_order_acquire))
        {
            const auto snapshot = latest.load(std::memory_order_acquire);
            ASSERT_GE(snapshot->sequence, last_sequence);
            last_sequence    = snapshot->sequence;
            const int counts = snapshot->objects.front()->observations;
            for (const auto& seen : snapshot->objects)
            {
                ASSERT_EQ(seen->observations, counts);
            }
        }
    });
    for (int round = 0; round < kRounds; ++round)
    {
        for (const int id : { 1, 2 })
        {
            layers.objects.find(id)->observations = 10 + round;
        }
        latest.store(builder.build(layers.view()), std::memory_order_release);
    }
    done.store(true, std::memory_order_release);
    reader.join();
    EXPECT_EQ(latest.load()->objects.front()->observations, 10 + kRounds - 1);
}

}  // namespace
}  // namespace canopy
