/**
 * @file test_measured_boxes.cpp
 * @brief Objects a 3D detector measures as boxes: moved, side by side, and seen through by others.
 */

#include <gmock/gmock.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

#include "canopy/objects/object_map.hpp"
#include "canopy/observations/box_sampling.hpp"
#include "canopy/observations/observation.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

constexpr SourceId kDetector = 1;  ///< Measures boxes. The camera of fuse() is source 0.

/// Fuses one message of the 3D detector: @p boxes are all it sees.
FusionOutcome measure(ObjectMap& map, double stamp, const std::vector<Box>& boxes)
{
    ObservationBatch batch(std::size_t{ 1 } << 20, std::size_t{ 1 } << 20);
    for (const Box& box : boxes)
    {
        const Eigen::Vector3d low  = box.low;
        const Eigen::Vector3d size = box.high - low;
        Observation           observation;
        observation.source   = kDetector;
        observation.stamp    = stamp;
        observation.label    = batch.keepText(box.label);
        observation.score    = 0.9F;
        observation.box      = OrientedBox{ .centre = (low + (0.5 * size)).cast<float>(),
                                            .size   = size.cast<float>(),
                                            .yaw    = 0.0F };
        observation.points   = sampleBox(*observation.box, map.liftParams().voxel, batch);
        observation.top_seen = true;
        observation.whole    = true;
        batch.add(observation);
    }
    return map.integrate(batch, stamp);
}

/// A table 0.86 x 1.0 m and 0.75 m high as it is measured, its low corner at (@p x, @p y).
Box tableAt(double x, double y) { return { "table", { x, y, 0.0 }, { x + 0.86, y + 1.0, 0.75 } }; }

/// What stands there of it: a top 3 cm thick on four legs, with air between them.
std::vector<Box> builtAs(const Box& table)
{
    constexpr double kLeg = 0.05;
    std::vector<Box> parts{ { "top", { table.low.x(), table.low.y(), 0.72 }, table.high } };
    for (const double x : { table.low.x(), table.high.x() - kLeg })
    {
        for (const double y : { table.low.y(), table.high.y() - kLeg })
        {
            parts.push_back({ "leg", { x, y, 0.0 }, { x + kLeg, y + kLeg, 0.72 } });
        }
    }
    return parts;
}

int tablesOn(const ObjectMap& map)
{
    return static_cast<int>(std::ranges::count_if(map.objects(), [](const MappedObject& object) {
        return object.state == ObjectState::kActive && object.label() == "table";
    }));
}

/// A camera half a metre above the floor that looks straight ahead, as on a low base.
Camera lowCamera()
{
    Camera camera;
    camera.height = 0.5;
    camera.pitch  = 0.0;
    return camera;
}

TEST(MeasuredBoxes, ATablePushedALittleLeavesNothingWhereItStood)
{
    ObjectMap map;
    int       id = 0;
    for (const double stamp : { 1.0, 2.0, 3.0 })
    {
        id = measure(map, stamp, { tableAt(2.0, 1.0) }).outcomes[0].object;
    }
    // Its new place overlaps the old one; and then a scan that is well off for once.
    for (const auto& [stamp, y] :
         { std::pair{ 10.0, 1.5 }, std::pair{ 11.0, 1.9 }, std::pair{ 12.0, 1.5 } })
    {
        EXPECT_EQ(measure(map, stamp, { tableAt(2.0, y) }).outcomes[0].object, id);
    }
    const MappedObject* table = std::as_const(map).find(id);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(tablesOn(map), 1);
    EXPECT_NEAR(table->box_centre.y(), 2.0, 0.05);
    EXPECT_NEAR(table->box_size.maxCoeff(), 1.0, 0.1);
}

TEST(MeasuredBoxes, TwoTablesSideBySideStayTwo)
{
    ObjectMap              map;
    const std::vector<Box> tables{ tableAt(2.0, 1.0), tableAt(2.9, 1.0), tableAt(4.2, 1.0) };
    std::vector<int>       ids;
    // Long enough for several of the map's merging passes.
    for (int step = 0; step < 20; ++step)
    {
        const FusionOutcome fused = measure(map, 1.0 + step, tables);
        std::vector<int>    now;
        std::ranges::transform(fused.outcomes, std::back_inserter(now), &ObservationOutcome::object);
        ids = ids.empty() ? now : ids;
        ASSERT_EQ(now, ids) << "at step " << step;
    }
    EXPECT_EQ(tablesOn(map), 3);
}

TEST(MeasuredBoxes, ATableACameraSeesBesideAMeasuredOneIsAnother)
{
    const Camera camera;
    const Box    other = tableAt(2.0, 2.4);
    const auto   pose  = camera.pose(0.9, 2.9, 0.0);
    ObjectMap    map;
    int          id = 0;
    for (int step = 0; step < 12; ++step)
    {
        measure(map, 1.0 + step, { tableAt(2.0, 1.0) });
        const FusionOutcome seen =
            fuse(map, render(camera, pose, { other }, { other }, 1.5 + step));
        id = step == 0 ? seen.outcomes.at(0).object : id;
        EXPECT_EQ(seen.outcomes.at(0).object, id) << "at step " << step;
    }
    EXPECT_EQ(tablesOn(map), 2);
}

TEST(MeasuredBoxes, ATableTheDetectorMissesForAMomentIsNotTheOneBesideIt)
{
    ObjectMap map;
    const int first = measure(map, 1.0, { tableAt(2.0, 1.0) }).outcomes[0].object;
    measure(map, 2.0, { tableAt(2.0, 1.0) });
    // Its neighbour comes into sight just as something hides it twice.
    const int second = measure(map, 7.0, { tableAt(2.0, 2.3) }).outcomes[0].object;
    measure(map, 8.0, { tableAt(2.0, 2.3) });
    for (int step = 0; step < 12; ++step)
    {
        const FusionOutcome fused =
            measure(map, 9.0 + step, { tableAt(2.0, 1.0), tableAt(2.0, 2.3) });
        EXPECT_EQ(fused.outcomes[0].object, first) << step;
        EXPECT_EQ(fused.outcomes[1].object, second) << step;
    }
    EXPECT_EQ(tablesOn(map), 2);
}

TEST(MeasuredBoxes, ACameraThatSeesUnderATableDoesNotMissIt)
{
    const Box table = tableAt(2.0, 1.0);
    // A detector that measures a workplace takes what stands on the table into its box.
    Box workplace          = table;
    workplace.high.z()     = 0.9;
    std::vector<Box> scene = builtAs(table);
    scene.push_back({ "wall", { 5.0, -5.0, 0.0 }, { 5.2, 8.0, 2.5 } });
    for (const double away : { 1.0, 1.5, 2.0, 2.5, 3.0 })
    {
        SCOPED_TRACE(away);
        const Camera camera = lowCamera();
        const auto   pose   = camera.pose(2.0 - away, 1.5, 0.0);
        ObjectMap    map;
        measure(map, 1.0, { workplace });
        const int         id    = measure(map, 2.0, { workplace }).outcomes[0].object;
        const std::size_t faces = std::as_const(map).find(id)->voxels.size();
        for (int look = 0; look < 6; ++look)
        {
            const FusionOutcome fused = fuse(map, render(camera, pose, scene, {}, 3.0 + look));
            EXPECT_TRUE(fused.missed.empty()) << "look " << look;
        }
        const MappedObject* seen = std::as_const(map).find(id);
        ASSERT_NE(seen, nullptr);
        EXPECT_EQ(seen->state, ObjectState::kActive);
        EXPECT_GT(seen->existence.probability(9.0), 0.9);
        EXPECT_EQ(seen->voxels.size(), faces) << "a view that did not detect it took some away";
    }
}

/// A LiDAR's returns from @p scene, half a degree apart over 60 degrees ahead and 20 up and down.
FusionOutcome
scan(ObjectMap& map, double stamp, const Eigen::Vector3d& lidar, const std::vector<Box>& scene)
{
    constexpr double             kStep = std::numbers::pi / 360.0;
    std::vector<Eigen::Vector3f> points;
    for (int column = -60; column <= 60; ++column)
    {
        for (int row = -20; row <= 20; ++row)
        {
            const double          around = column * kStep;
            const double          up     = row * kStep;
            const Eigen::Vector3d ray(
                std::cos(up) * std::cos(around),
                std::cos(up) * std::sin(around),
                std::sin(up));
            if (const double range = castRay(lidar, ray, scene); std::isfinite(range))
            {
                points.emplace_back((lidar + (range * ray)).cast<float>());
            }
        }
    }
    ObservationBatch batch(std::size_t{ 1 } << 16, std::size_t{ 1 } << 16);
    batch.add(SourceView{
        ScanView{ .source = 0, .stamp = stamp, .points = points, .origin = lidar.cast<float>() } });
    return map.integrate(batch, stamp);
}

TEST(MeasuredBoxes, AScanThatPassesUnderATableDoesNotMissItUntilItIsGone)
{
    const Box        table{ "table", { 2.0, 0.6, 0.0 }, { 2.8, 2.4, 0.75 } };
    const Box        wall{ "wall", { 5.0, -5.0, 0.0 }, { 5.2, 8.0, 2.5 } };
    std::vector<Box> scene = builtAs(table);
    scene.push_back(wall);
    for (const double away : { 1.0, 1.5, 2.0, 2.5, 3.0 })
    {
        SCOPED_TRACE(away);
        const Eigen::Vector3d lidar(2.0 - away, 1.5, 0.3);
        ObjectMap             map;
        measure(map, 1.0, { table });
        measure(map, 2.0, { table });
        for (int look = 1; look <= 6; ++look)
        {
            EXPECT_TRUE(scan(map, 10.0 * look, lidar, scene).missed.empty()) << "look " << look;
        }
        EXPECT_EQ(tablesOn(map), 1);
        for (int look = 7; look <= 13; ++look)
        {
            scan(map, 10.0 * look, lidar, { wall });
        }
        EXPECT_EQ(tablesOn(map), 0);
    }
}

TEST(MeasuredBoxes, ATableMovedHoweverFarKeepsItsIdOnceAScanShowsItsPlaceEmpty)
{
    const Box             wall{ "wall", { 5.0, -5.0, 0.0 }, { 5.2, 8.0, 2.5 } };
    const Eigen::Vector3d lidar(0.6, 1.5, 0.4);
    for (const double by : { 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.8 })
    {
        SCOPED_TRACE(by);
        ObjectMap map;
        int       id = 0;
        for (int step = 0; step < 10; ++step)
        {
            id = measure(map, 1.0 + step, { tableAt(2.0, 1.0) }).outcomes[0].object;
        }
        const Box        moved = tableAt(2.0, 1.0 + by);
        std::vector<Box> scene = builtAs(moved);
        scene.push_back(wall);
        std::vector<ObjectEvent> events;
        for (int step = 0; step < 8; ++step)
        {
            for (const FusionOutcome& fused :
                 { measure(map, 20.0 + step, { moved }), scan(map, 20.5 + step, lidar, scene) })
            {
                std::ranges::copy(fused.events, std::back_inserter(events));
            }
        }
        EXPECT_EQ(tablesOn(map), 1);
        const MappedObject* table = std::as_const(map).find(id);
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->state, ObjectState::kActive);
        EXPECT_NEAR(table->box_centre.y(), 1.5 + by, 0.05);
        EXPECT_NEAR(table->box_size.maxCoeff(), 1.0, 0.1);
        const bool told = std::ranges::any_of(events, [&](const ObjectEvent& event) {
            return event.kind == ObjectEvent::Kind::kMoved && event.id == id;
        });
        EXPECT_EQ(told, by > 1.0) << "a move is told of what stands clear of its old place";
    }
}

TEST(MeasuredBoxes, AScanOfATableRightBesideItsOldPlaceShowsThatEmpty)
{
    // The scanner stands before the new place: it sees the old one beside that, and the table
    // itself within the margin of the old one.
    const Box wall{ "wall", { 5.0, -5.0, 0.0 }, { 5.2, 8.0, 2.5 } };
    for (const double by : { 0.7, 0.9, 1.0, 1.1 })
    {
        for (const double beside : { 0.0, 0.15, 0.3 })
        {
            SCOPED_TRACE(testing::Message() << "moved by " << by << ", seen from " << beside);
            const Eigen::Vector3d lidar(0.0, 1.5 + by + beside, 0.6);
            ObjectMap             map;
            int                   id = 0;
            for (int step = 0; step < 10; ++step)
            {
                id = measure(map, 1.0 + step, { tableAt(2.0, 1.0) }).outcomes[0].object;
            }
            const Box moved = tableAt(2.0, 1.0 + by);
            for (int step = 0; step < 8; ++step)
            {
                measure(map, 20.0 + step, { moved });
                scan(map, 20.5 + step, lidar, { moved, wall });
            }
            EXPECT_EQ(tablesOn(map), 1);
            const MappedObject* table = std::as_const(map).find(id);
            ASSERT_NE(table, nullptr);
            EXPECT_EQ(table->state, ObjectState::kActive);
            EXPECT_NEAR(table->box_centre.y(), 1.5 + by, 0.05);
        }
    }
}

TEST(MeasuredBoxes, ACameraSeesThatATableIsGoneThoughItsChairsStay)
{
    const Camera     camera = lowCamera();
    const auto       pose   = camera.pose(0.6, 1.5, 0.0);
    const Box        table  = tableAt(2.0, 1.0);
    const Box        chair{ "chair", { 2.5, 1.2, 0.0 }, { 2.9, 1.6, 0.45 } };
    const Box        wall{ "wall", { 5.0, -5.0, 0.0 }, { 5.2, 8.0, 2.5 } };
    ObjectMap        map;
    std::vector<Box> scene = builtAs(table);
    scene.insert(scene.end(), { chair, wall });
    for (const double stamp : { 1.0, 2.0 })
    {
        measure(map, stamp, { table });
        fuse(map, render(camera, pose, scene, { chair }, stamp + 0.5));
    }
    ASSERT_EQ(tablesOn(map), 1);
    for (int look = 0; look < 7; ++look)
    {
        fuse(map, render(camera, pose, { chair, wall }, { chair }, 4.0 + look));
    }
    EXPECT_EQ(tablesOn(map), 0);
    EXPECT_NE(byLabel(map, "chair"), nullptr);
}

}  // namespace
}  // namespace canopy
