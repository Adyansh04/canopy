/**
 * @file test_approach_pose.cpp
 * @brief Approach poses: standing clear of a target, square to a side, and reachable.
 */

#include <gmock/gmock.h>

#include <cstdint>
#include <numbers>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "canopy/map/grid.hpp"
#include "canopy/planning/approach_pose.hpp"
#include "canopy/planning/travel_field.hpp"
#include "canopy/planning/viewpoint_planner.hpp"
#include "canopy/rooms/room_model.hpp"

namespace canopy
{
namespace
{

/// A walled room filling @p geometry, with @p blocks (x, y, width, height, m) solid.
cv::Mat roomWith(const GridGeometry& geometry, const std::vector<cv::Rect2d>& blocks)
{
    cv::Mat cells(geometry.height, geometry.width, CV_8UC1, cv::Scalar(kOccupied));
    cv::rectangle(
        cells,
        cv::Point(2, 2),
        cv::Point(geometry.width - 3, geometry.height - 3),
        cv::Scalar(kFree),
        cv::FILLED);
    for (const cv::Rect2d& block : blocks)
    {
        const CellIndex low = geometry.toCell(block.x, block.y);
        // The far corner is drawn too: its cell is the last inside the block.
        const CellIndex high =
            geometry.toCell(block.x + block.width - 1e-6, block.y + block.height - 1e-6);
        cv::rectangle(
            cells,
            cv::Point(low.x, low.y),
            cv::Point(high.x, high.y),
            cv::Scalar(kOccupied),
            cv::FILLED);
    }
    return cells;
}

TEST(ApproachPose, StandsClearOfATableAndFacesIt)
{
    // A 6 x 6 m room with a 1.2 x 0.8 m table in the middle.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    cv::Mat            cells(120, 120, CV_8UC1, cv::Scalar(kOccupied));
    cv::rectangle(cells, cv::Point(2, 2), cv::Point(117, 117), cv::Scalar(kFree), cv::FILLED);
    cv::rectangle(cells, cv::Point(48, 52), cv::Point(71, 67), cv::Scalar(kOccupied), cv::FILLED);

    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 1.0, 1.0);
    const Footprint table{ { 3.0, 3.0 }, { 1.2, 0.8 }, 0.0 };
    const auto      pose = approachPose(cells, field.travel(), geometry, table, 0.0, {});
    ASSERT_TRUE(pose.has_value());
    const double gap = std::hypot(
        std::max(std::abs(pose->x - 3.0) - 0.6, 0.0),
        std::max(std::abs(pose->y - 3.0) - 0.4, 0.0));
    EXPECT_GE(gap, 0.55);
    EXPECT_LE(gap, 0.9);
    // Asked to stand further off than max_standoff, it still finds a spot.
    EXPECT_TRUE(approachPose(cells, field.travel(), geometry, table, 2.0, {}).has_value());
    // The middle of the end nearest the robot, square to it.
    EXPECT_NEAR(pose->x, 1.8, 1e-9);
    EXPECT_NEAR(pose->y, 3.0, 1e-9);
    EXPECT_NEAR(pose->yaw, 0.0, 1e-9);
}

TEST(ApproachPose, StandsAtASideWhenTheMarginReachesTheStandoff)
{
    // 0.72 m from anything, standing 0.72 m off: the table itself must not rule its sides out.
    // The map shows it a cell bigger than its box, as the floor plan does furniture.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    const cv::Mat      cells = roomWith(geometry, { { 2.35, 2.55, 1.3, 0.9 } });
    TravelField        field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 1.0, 1.0);
    ApproachParams params;
    params.standoff = 0.72;
    params.margin   = 0.27;
    const Footprint table{ { 3.0, 3.0 }, { 1.2, 0.8 }, 0.0 };
    const auto      pose = approachPose(cells, field.travel(), geometry, table, 0.0, params);
    ASSERT_TRUE(pose.has_value());
    EXPECT_NEAR(pose->x, 3.0 - 0.6 - 0.72, 1e-9);  // The middle of the near end, not a corner.
    EXPECT_NEAR(pose->y, 3.0, 1e-9);
}

TEST(ApproachPose, TakesTheMiddleOfAFreeSideWhenChairsFillTheNearOne)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    // A 2 x 1.2 m table, a chair at the middle of each long side.
    const cv::Mat cells = roomWith(
        geometry,
        { { 2.0, 2.4, 2.0, 1.2 }, { 2.75, 1.9, 0.5, 0.5 }, { 2.75, 3.6, 0.5, 0.5 } });
    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 3.0, 0.8);
    const Footprint table{ { 3.0, 3.0 }, { 2.0, 1.2 }, 0.0 };
    const auto      pose = approachPose(cells, field.travel(), geometry, table, 0.0, {});
    ASSERT_TRUE(pose.has_value());
    EXPECT_NEAR(std::abs(pose->x - 3.0), 1.6, 1e-9);  // An end's middle...
    EXPECT_NEAR(pose->y, 3.0, 1e-9);
    EXPECT_NEAR(
        std::remainder(pose->yaw - (pose->x > 3.0 ? std::numbers::pi : 0.0), 2.0 * std::numbers::pi),
        0.0,
        1e-9);
}

TEST(ApproachPose, SlidesAlongTheFreeSideWhenItsMiddleIsTaken)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    // A counter against the north wall, cupboards at both ends, a stool at its middle.
    const cv::Mat cells = roomWith(
        geometry,
        { { 2.0, 5.1, 2.0, 0.6 },
          { 1.4, 5.1, 0.6, 0.6 },
          { 4.0, 5.1, 0.6, 0.6 },
          { 2.8, 4.3, 0.4, 0.4 } });
    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 3.0, 1.0);
    const Footprint counter{ { 3.0, 5.4 }, { 2.0, 0.6 }, 0.0 };
    const auto      pose = approachPose(cells, field.travel(), geometry, counter, 0.0, {});
    ASSERT_TRUE(pose.has_value());
    // In front of it, square to it, as near its middle as the stool allows.
    EXPECT_NEAR(pose->y, 4.5, 1e-9);
    EXPECT_GT(std::abs(pose->x - 3.0), 0.7);
    EXPECT_LT(std::abs(pose->x - 3.0), 1.0);
    EXPECT_NEAR(pose->yaw, 0.5 * std::numbers::pi, 1e-9);
}

TEST(ApproachPose, RoundsACornerOnlyWhenEverySideIsBlocked)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    // A table with a rail a metre off each side, and gaps at the corners.
    const cv::Mat cells = roomWith(
        geometry,
        { { 2.4, 2.6, 1.2, 0.8 },
          { 2.4, 4.35, 1.2, 0.1 },
          { 2.4, 1.55, 1.2, 0.1 },
          { 4.55, 2.6, 0.1, 0.8 },
          { 1.35, 2.6, 0.1, 0.8 } });
    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 1.0, 1.0);
    const Footprint table{ { 3.0, 3.0 }, { 1.2, 0.8 }, 0.0 };
    const auto      pose = approachPose(cells, field.travel(), geometry, table, 0.0, {});
    ASSERT_TRUE(pose.has_value());
    EXPECT_GT(std::abs(pose->x - 3.0), 0.6);  // Past both sides' ends: a corner...
    EXPECT_GT(std::abs(pose->y - 3.0), 0.4);
    EXPECT_NEAR(  // ...facing the middle.
        std::remainder(pose->yaw - std::atan2(3.0 - pose->y, 3.0 - pose->x), 2.0 * std::numbers::pi),
        0.0,
        1e-9);
}

TEST(ApproachPose, KeepsItsMarginFromAChairWhenAskedToStandCloser)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    // A chair 0.8 m off the table's near end.
    const cv::Mat cells = roomWith(geometry, { { 2.4, 2.6, 1.2, 0.8 }, { 1.4, 2.8, 0.2, 0.4 } });
    TravelField   field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 1.0, 1.0);
    const Footprint table{ { 3.0, 3.0 }, { 1.2, 0.8 }, 0.0 };
    const auto      pose = approachPose(cells, field.travel(), geometry, table, 0.01, {});
    ASSERT_TRUE(pose.has_value());
    const double to_table = std::hypot(
        std::max(std::abs(pose->x - 3.0) - 0.6, 0.0),
        std::max(std::abs(pose->y - 3.0) - 0.4, 0.0));
    const double to_chair = std::hypot(
        std::max(std::abs(pose->x - 1.5) - 0.1, 0.0),
        std::max(std::abs(pose->y - 3.0) - 0.2, 0.0));
    EXPECT_GE(to_table, 0.55 - 1e-9);  // robot_radius + margin, for the target too...
    EXPECT_GE(to_chair, 0.55);         // ...and everything else.
}

TEST(ApproachPose, TakesASidesMiddleOfARotatedTable)
{
    // Turned 20 degrees, and drawn a cell bigger than its box, as the floor plan draws furniture.
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    cv::Mat            cells = roomWith(geometry, {});
    const Footprint    table{ { 3.0, 3.0 }, { 1.4, 0.8 }, 20.0 * std::numbers::pi / 180.0 };
    cv::Mat            solid(cells.size(), CV_8UC1, cv::Scalar(0));
    fillFootprint(solid, geometry, table, geometry.resolution);
    cells.setTo(kOccupied, solid);
    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 1.0, 3.0);
    ApproachParams params;
    params.standoff = 0.72;
    params.margin   = 0.27;
    const auto pose = approachPose(cells, field.travel(), geometry, table, 0.0, params);
    ASSERT_TRUE(pose.has_value());
    const double dx = pose->x - 3.0;
    const double dy = pose->y - 3.0;
    const double u  = (std::cos(table.yaw) * dx) + (std::sin(table.yaw) * dy);
    const double v  = (-std::sin(table.yaw) * dx) + (std::cos(table.yaw) * dy);
    EXPECT_NEAR(u, -0.7 - 0.72, 1e-9);  // The middle of the end facing the robot.
    EXPECT_NEAR(v, 0.0, 1e-9);
    EXPECT_NEAR(std::remainder(pose->yaw - table.yaw, 2.0 * std::numbers::pi), 0.0, 1e-9);
}

TEST(ApproachPose, TakesANearSpotBesideAStoolOverAFarSidesMiddle)
{
    const GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 120 };
    // A 2 m table set in a wall across the room, whose far side is a walk round the wall's east
    // end; a stool at the middle of its near side.
    const cv::Mat cells = roomWith(
        geometry,
        { { 2.0, 2.6, 2.0, 0.8 },
          { 0.1, 2.95, 1.9, 0.1 },
          { 4.0, 2.95, 1.0, 0.1 },
          { 2.8, 2.1, 0.4, 0.4 } });
    TravelField field;
    field.compute(cells, geometry, PlannerParams{}.walkClearance(), 3.0, 1.0);
    const Footprint table{ { 3.0, 3.0 }, { 2.0, 0.8 }, 0.0 };
    const auto      pose = approachPose(cells, field.travel(), geometry, table, 0.0, {});
    ASSERT_TRUE(pose.has_value());
    EXPECT_NEAR(pose->y, 2.0, 1e-9);  // The near side, beside the stool...
    EXPECT_GT(std::abs(pose->x - 3.0), 0.6);
    EXPECT_NEAR(pose->yaw, 0.5 * std::numbers::pi, 1e-9);  // ...square to it.
}

/// An extinguisher on the lower side of the wall between two rooms of 6 x 4 m, whose door of 1 m is
/// at the wall's far end, and a robot right behind that wall in the upper room.
struct NextDoor
{
    GridGeometry geometry{ 0.05, 0.0, 0.0, 120, 164 };
    cv::Mat      cells = roomWith(geometry, { { 0.0, 4.0, 4.8, 0.1 }, { 5.8, 4.0, 0.2, 0.1 } });
    RoomModel    rooms;
    Footprint    extinguisher{ { 1.5, 3.92 }, { 0.2, 0.15 }, 0.0 };

    NextDoor() { rooms.resegment(cells, geometry, {}); }

    [[nodiscard]] std::optional<Pose2D> pose() const
    {
        TravelField field;
        field.compute(cells, geometry, PlannerParams{}.walkClearance(), 1.5, 5.5);
        return approachPose(
            cells,
            field.travel(),
            geometry,
            extinguisher,
            0.9,
            {},
            [this](const Eigen::Vector2d& spot) {
                return rooms.faces(spot, extinguisher, extinguisher.centre);
            });
    }
};

TEST(ApproachPose, FacesAThingAtAWallFromItsOwnRoom)
{
    const NextDoor world;
    const auto     pose = world.pose();
    ASSERT_TRUE(pose.has_value());
    EXPECT_LT(pose->y, 4.0) << "the least walk ends behind the wall it hangs on";
    EXPECT_NEAR(pose->yaw, 0.5 * std::numbers::pi, 1e-9);
}

TEST(ApproachPose, FacesAThingFromNextDoorWhenNoOtherSpotIsWithinReach)
{
    NextDoor world;
    // The door is shut: the robot stays in the upper room.
    cv::rectangle(
        world.cells,
        cv::Point(0, 80),
        cv::Point(119, 81),
        cv::Scalar(kOccupied),
        cv::FILLED);
    const auto pose = world.pose();
    ASSERT_TRUE(pose.has_value());
    EXPECT_GT(pose->y, 4.1);
}

}  // namespace
}  // namespace canopy
