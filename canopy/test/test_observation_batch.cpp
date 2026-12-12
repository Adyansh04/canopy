#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <memory_resource>
#include <string>
#include <vector>

#include "canopy/observations/camera_lift.hpp"
#include "canopy/observations/observation.hpp"

namespace canopy
{
namespace
{

/// Counts what reaches the heap, so a test sees a batch that stays in its first blocks.
class CountingResource : public std::pmr::memory_resource
{
public:
    [[nodiscard]] int allocations() const { return allocations_; }

private:
    void* do_allocate(std::size_t bytes, std::size_t alignment) override
    {
        ++allocations_;
        return std::pmr::new_delete_resource()->allocate(bytes, alignment);
    }
    void do_deallocate(void* pointer, std::size_t bytes, std::size_t alignment) override
    {
        std::pmr::new_delete_resource()->deallocate(pointer, bytes, alignment);
    }
    [[nodiscard]] bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override
    {
        return this == &other;
    }

    int allocations_ = 0;
};

/// One step of a camera source: a few observations with points and embeddings, and the frame.
void fillAStep(ObservationBatch& batch, int step)
{
    for (int i = 0; i < 8; ++i)
    {
        Observation observation;
        observation.stamp = step;
        observation.label = batch.keepText("chair " + std::to_string(i));
        const auto points = batch.allocatePoints(200);
        for (std::size_t p = 0; p < points.size(); ++p)
        {
            points[p] = Eigen::Vector3f(0.01F * static_cast<float>(p), 0.0F, 0.5F);
        }
        observation.points    = points;
        const auto embedding  = batch.allocateFloats(1152);
        embedding[0]          = 1.0F;
        observation.embedding = embedding;
        batch.add(observation);
    }
    batch.add(SourceView{ DepthView{ .stamp = static_cast<double>(step) } });
}

TEST(ObservationBatch, StaysInItsFirstBlocksOnceWarm)
{
    CountingResource heap;
    ObservationBatch batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 16, &heap);
    for (int step = 0; step < 100; ++step)
    {
        batch.clear();
        fillAStep(batch, step);
        ASSERT_EQ(batch.observations().size(), 8U);
        ASSERT_EQ(batch.views().size(), 1U);
    }
    EXPECT_EQ(heap.allocations(), 0);
}

TEST(ObservationBatch, KeepsWhatItHoldsUntilCleared)
{
    ObservationBatch batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
    std::string      label = "mug";
    Observation      observation;
    observation.label  = batch.keepText(label);
    label              = "plate";  // The batch holds its own copy.
    const auto points  = batch.allocatePoints(3);
    points[2]          = Eigen::Vector3f(1.0F, 2.0F, 3.0F);
    observation.points = points;
    batch.add(observation);

    ASSERT_EQ(batch.observations().size(), 1U);
    EXPECT_EQ(batch.observations()[0].label, "mug");
    EXPECT_FLOAT_EQ(batch.observations()[0].points[2].z(), 3.0F);
    batch.clear();
    EXPECT_TRUE(batch.empty());
}

TEST(ObservationBatch, GrowsPastItsFirstBlockWhenAStepNeedsIt)
{
    CountingResource heap;
    ObservationBatch batch(std::size_t{ 1 } << 12, std::size_t{ 1 } << 12, &heap);
    const auto       points = batch.allocatePoints(10'000);  // 120 kB: past a 4 kB block.
    points.back()           = Eigen::Vector3f::Ones();
    EXPECT_GT(heap.allocations(), 0);
    EXPECT_FLOAT_EQ(points.back().x(), 1.0F);
    batch.clear();
}

TEST(ObservationBatch, LiftingReturnsItsScratchMemory)
{
    CountingResource heap;
    ObservationBatch batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 20, &heap);
    // A 40 x 30 mask over a wall 2 m ahead.
    const int                 width  = 64;
    const int                 height = 48;
    std::vector<float>        depth(static_cast<std::size_t>(width) * height, 2.0F);
    std::vector<std::uint8_t> mask(std::size_t{ 40 } * 30, 255);
    const MaskInput           input{ .label     = "door",
                                     .score     = 0.9F,
                                     .x         = 10,
                                     .y         = 8,
                                     .width     = 40,
                                     .height    = 30,
                                     .mask      = mask.data(),
                                     .embedding = {} };
    FrameInput                frame;
    frame.stamp             = 1.0;
    frame.depth             = DepthImage{ .data       = depth.data(),
                                          .width      = width,
                                          .height     = height,
                                          .row_stride = static_cast<std::size_t>(width) };
    frame.intrinsics.width  = width;
    frame.intrinsics.height = height;
    frame.intrinsics.fx     = 50.0;
    frame.intrinsics.fy     = 50.0;
    frame.intrinsics.cx     = 32.0;
    frame.intrinsics.cy     = 24.0;
    // The camera looks along the map's x axis from 1 m up.
    frame.map_from_camera.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    frame.map_from_camera.translation() = Eigen::Vector3d(0.0, 0.0, 1.0);
    for (int step = 0; step < 20; ++step)
    {
        batch.clear();
        const auto observation = liftMask(input, frame, LiftParams{}, batch);
        ASSERT_TRUE(observation.has_value());
        EXPECT_EQ(observation->label, "door");
        EXPECT_GT(observation->points.size(), 10U);
        // Every point on the wall, 2 m ahead.
        for (const Eigen::Vector3f& point : observation->points)
        {
            ASSERT_NEAR(point.x(), 2.0F, 0.03F);  // Within a voxel of the wall.
        }
    }
    EXPECT_EQ(heap.allocations(), 0);
}

}  // namespace
}  // namespace canopy
